from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from axiom.io import read_jsonl, write_jsonl
from axiom.retrieval_experiment import (
    as_result_rows,
    concept_recall,
    first_matching_rank,
    keyword_recall,
    markdown_summary,
    reciprocal_rank,
    words,
)
from axiom.retrieve import SearchResult, load_retriever
from axiom.routed_retrieval_experiment import (
    ROUTES,
    evaluate_routed,
    extract_section_exercise,
    rerank_by_explicit_metadata,
    rerank_by_source_role,
    result_row_key,
    section_matches,
)


CONCEPT_ALIASES: dict[str, tuple[str, ...]] = {
    "basis": ("basis", "bases"),
    "diagonalization": ("diagonalization", "diagonalizable"),
    "dimension": ("dimension", "dimensions"),
    "eigenvalue": ("eigenvalue", "eigenvalues"),
    "eigenvector": ("eigenvector", "eigenvectors"),
    "field": ("field", "fields"),
    "gram-schmidt": ("gram-schmidt", "gram schmidt"),
    "inner product": ("inner product", "dot-product", "dot product"),
    "kernel": ("kernel", "null space", "nullspace"),
    "lagrange basis": ("lagrange basis", "lagrange interpolation"),
    "linear combination": ("linear combination", "weighted sums", "weighted sum"),
    "linear independence": ("linear independence", "linearly independent", "linearly dependent"),
    "linear operator": ("linear operator", "linear transformation", "linear map", "transformation"),
    "orthogonal": ("orthogonal", "orthogonality", "perpendicular"),
    "orthonormal": ("orthonormal", "unit-length"),
    "projection": ("projection", "orthogonal projection"),
    "range": ("range", "image", "outputs are reachable"),
    "singular value decomposition": ("singular value decomposition", "svd", "nonnegative stretching factors"),
    "span": ("span", "spanning set", "generate every element"),
    "subspace": ("subspace", "candidate subset"),
    "vector space": ("vector space", "vector-space axioms", "ambient linear structure"),
}


def extract_query_concepts(text: str) -> list[str]:
    normalized = " ".join(text.lower().replace("-", " ").split())
    concepts: list[str] = []
    for concept, aliases in CONCEPT_ALIASES.items():
        for alias in aliases:
            if alias.lower().replace("-", " ") in normalized:
                concepts.append(concept)
                break
    return sorted(set(concepts))


def import_sentence_transformer() -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required for v4 hybrid retrieval. "
            "Install it with `pip install sentence-transformers==3.3.1`."
        ) from exc
    return SentenceTransformer


def embedding_text(chunk: dict[str, Any], max_chars: int) -> str:
    parts = [
        f"Source role: {chunk.get('source_role', '')}",
        f"Structure: {chunk.get('structure', '')}",
    ]
    if chunk.get("section_label"):
        parts.append(f"Section {chunk.get('section_label')}: {chunk.get('section_title', '')}")
    if chunk.get("exercise_label"):
        parts.append(f"Exercise {chunk.get('exercise_label')}")
    if chunk.get("concepts"):
        parts.append("Concepts: " + ", ".join(str(item) for item in chunk.get("concepts", [])))
    parts.append(str(chunk.get("text", ""))[:max_chars])
    return "\n".join(parts)


def minmax_scores(scores: dict[Any, float]) -> dict[Any, float]:
    if not scores:
        return {}
    values = list(scores.values())
    low = min(values)
    high = max(values)
    if high <= low:
        return {key: 1.0 if value > 0 else 0.0 for key, value in scores.items()}
    return {key: (value - low) / (high - low) for key, value in scores.items()}


def chunk_to_result_row(
    *,
    chunk: dict[str, Any],
    rank: int,
    score: float,
    retrieval_signal: str,
) -> dict[str, Any]:
    return {
        "rank": rank,
        "score": score,
        "chunk_id": str(chunk["chunk_id"]),
        "title": str(chunk.get("title", "")),
        "page": int(chunk.get("page", 0)),
        "source_role": chunk.get("source_role"),
        "structure": chunk.get("structure"),
        "section_label": chunk.get("section_label"),
        "section_title": chunk.get("section_title"),
        "exercise_label": chunk.get("exercise_label"),
        "concepts": chunk.get("concepts", []),
        "text_words": len(words(str(chunk.get("text", "")))),
        "retrieval_signal": retrieval_signal,
    }


class DenseIndex:
    def __init__(
        self,
        *,
        chunks: list[dict[str, Any]],
        model: Any,
        batch_size: int,
        max_chars: int,
    ) -> None:
        self.chunks = chunks
        self.model = model
        self.texts = [embedding_text(chunk, max_chars=max_chars) for chunk in chunks]
        self.embeddings = model.encode(
            self.texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def search(self, query: str, *, top_k: int) -> list[tuple[int, float]]:
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        scores = self.embeddings @ query_embedding
        if len(scores) == 0:
            return []
        indices = np.argsort(scores)[::-1][:top_k]
        return [(int(index), float(scores[int(index)])) for index in indices]


class HybridRoutedRetriever:
    def __init__(
        self,
        *,
        processed_root: Path,
        model_name: str,
        device: str | None,
        batch_size: int,
        max_chars: int,
        sparse_weight: float,
        dense_weight: float,
        source_bonus_weight: float,
        concept_bonus_weight: float,
    ) -> None:
        self.processed_root = processed_root
        self.batch_size = batch_size
        self.max_chars = max_chars
        self.sparse_weight = sparse_weight
        self.dense_weight = dense_weight
        self.source_bonus_weight = source_bonus_weight
        self.concept_bonus_weight = concept_bonus_weight

        SentenceTransformer = import_sentence_transformer()
        model_kwargs = {"device": device} if device else {}
        self.model = SentenceTransformer(model_name, **model_kwargs)
        self.model_name = model_name
        self._chunks: dict[str, list[dict[str, Any]]] = {}
        self._chunk_by_id: dict[str, dict[str, dict[str, Any]]] = {}
        self._sparse: dict[str, Any] = {}
        self._dense: dict[str, DenseIndex] = {}

    def load_strategy(self, strategy: str) -> None:
        if strategy in self._chunks:
            return
        chunks_path = self.processed_root / f"linear_algebra_{strategy}_v0" / "chunks.jsonl"
        chunks = read_jsonl(chunks_path)
        self._chunks[strategy] = chunks
        self._chunk_by_id[strategy] = {str(row["chunk_id"]): row for row in chunks}
        self._sparse[strategy] = load_retriever(chunks_path)
        self._dense[strategy] = DenseIndex(
            chunks=chunks,
            model=self.model,
            batch_size=self.batch_size,
            max_chars=self.max_chars,
        )

    def exact_metadata_rows(
        self,
        *,
        strategy: str,
        expected_section: str | None,
        expected_exercise: str | None,
        target_source_role: str | None,
    ) -> list[dict[str, Any]]:
        if not expected_section or not expected_exercise:
            return []
        rows: list[dict[str, Any]] = []
        for chunk in self._chunks[strategy]:
            if target_source_role is not None and chunk.get("source_role") != target_source_role:
                continue
            if not section_matches(chunk.get("section_label"), expected_section):
                continue
            if str(chunk.get("exercise_label")) != expected_exercise:
                continue
            rows.append(chunk_to_result_row(chunk=chunk, rank=len(rows) + 1, score=1.0, retrieval_signal="exact_metadata"))
        return rows

    def search(
        self,
        *,
        question: str,
        intent: str,
        top_k: int,
        candidate_k: int,
        exact_metadata_first: bool,
    ) -> tuple[str, str | None, list[dict[str, Any]]]:
        route = ROUTES.get(intent, ROUTES["broad"])
        strategy = route["strategy"]
        target_source_role = route["target_source_role"]
        self.load_strategy(strategy)

        sparse_results: list[SearchResult] = self._sparse[strategy].search(question, top_k=candidate_k)
        sparse_rows = as_result_rows(sparse_results, self._chunk_by_id[strategy])
        dense_hits = self._dense[strategy].search(question, top_k=candidate_k)

        rows_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
        sparse_scores: dict[tuple[Any, ...], float] = {}
        dense_scores: dict[tuple[Any, ...], float] = {}

        for sparse_row in sparse_rows:
            sparse_row["retrieval_signal"] = "sparse"
            key = result_row_key(sparse_row)
            rows_by_key[key] = sparse_row
            sparse_scores[key] = float(sparse_row["score"])

        for dense_rank, (chunk_index, dense_score) in enumerate(dense_hits, start=1):
            chunk = self._chunks[strategy][chunk_index]
            dense_row = chunk_to_result_row(
                chunk=chunk,
                rank=dense_rank,
                score=dense_score,
                retrieval_signal="dense",
            )
            key = result_row_key(dense_row)
            if key in rows_by_key:
                rows_by_key[key]["retrieval_signal"] = "hybrid"
            else:
                rows_by_key[key] = dense_row
            dense_scores[key] = dense_score

        sparse_norm = minmax_scores(sparse_scores)
        dense_norm = minmax_scores(dense_scores)
        query_concepts = set(extract_query_concepts(question))

        scored_rows: list[dict[str, Any]] = []
        for key, row in rows_by_key.items():
            source_bonus = 1.0 if target_source_role is not None and row.get("source_role") == target_source_role else 0.0
            row_concepts = set(str(item) for item in row.get("concepts", []))
            concept_bonus = len(query_concepts & row_concepts) / len(query_concepts) if query_concepts else 0.0
            hybrid_score = (
                self.sparse_weight * sparse_norm.get(key, 0.0)
                + self.dense_weight * dense_norm.get(key, 0.0)
                + self.source_bonus_weight * source_bonus
                + self.concept_bonus_weight * concept_bonus
            )
            scored = dict(row)
            scored["sparse_score"] = sparse_scores.get(key)
            scored["dense_score"] = dense_scores.get(key)
            scored["source_bonus"] = source_bonus
            scored["concept_bonus"] = concept_bonus
            scored["score"] = hybrid_score
            scored_rows.append(scored)

        scored_rows.sort(key=lambda row: float(row["score"]), reverse=True)
        for rank, row in enumerate(scored_rows, start=1):
            row["rank"] = rank

        expected_section, expected_exercise = extract_section_exercise(question)
        if exact_metadata_first:
            exact_rows = self.exact_metadata_rows(
                strategy=strategy,
                expected_section=expected_section,
                expected_exercise=expected_exercise,
                target_source_role=target_source_role,
            )
            seen = {result_row_key(row) for row in exact_rows}
            scored_rows = exact_rows + [row for row in scored_rows if result_row_key(row) not in seen]

        if expected_section or expected_exercise:
            scored_rows = rerank_by_explicit_metadata(
                scored_rows,
                expected_section=expected_section,
                expected_exercise=expected_exercise,
                target_source_role=target_source_role,
            )
        else:
            scored_rows = rerank_by_source_role(scored_rows, target_source_role)

        return strategy, target_source_role, scored_rows[:top_k]


def evaluate_hybrid(
    *,
    processed_root: Path,
    eval_rows: list[dict[str, Any]],
    top_k: int,
    candidate_k: int,
    exact_metadata_first: bool,
    model_name: str,
    device: str | None,
    batch_size: int,
    max_chars: int,
    sparse_weight: float,
    dense_weight: float,
    source_bonus_weight: float,
    concept_bonus_weight: float,
) -> dict[str, Any]:
    retriever = HybridRoutedRetriever(
        processed_root=processed_root,
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        max_chars=max_chars,
        sparse_weight=sparse_weight,
        dense_weight=dense_weight,
        source_bonus_weight=source_bonus_weight,
        concept_bonus_weight=concept_bonus_weight,
    )
    per_row: list[dict[str, Any]] = []

    for row in eval_rows:
        question = str(row["question"])
        intent = str(row.get("intent") or "broad")
        strategy, target_source_role, result_rows = retriever.search(
            question=question,
            intent=intent,
            top_k=top_k,
            candidate_k=candidate_k,
            exact_metadata_first=exact_metadata_first,
        )
        text_by_key = {
            result_row_key(chunk_to_result_row(chunk=chunk, rank=0, score=0.0, retrieval_signal="lookup")): str(
                chunk.get("text", "")
            )
            for chunk in retriever._chunks[strategy]
        }
        keyword_results = [
            SearchResult(
                rank=int(result["rank"]),
                score=float(result["score"]),
                chunk_id=str(result["chunk_id"]),
                title=str(result["title"]),
                page=int(result["page"]),
                text=text_by_key.get(result_row_key(result), ""),
            )
            for result in result_rows
        ]

        expected_keywords = list(row.get("expected_keywords", []))
        expected_concepts = list(row.get("expected_concepts", []))
        expected_sections = list(row.get("expected_section_labels", []))
        expected_source_roles = list(row.get("expected_source_roles", []))
        expected_exercises = [str(item) for item in row.get("expected_exercise_labels", [])]

        section_rank = first_matching_rank(result_rows, "section_label", expected_sections)
        source_role_rank = first_matching_rank(result_rows, "source_role", expected_source_roles)
        exercise_rank = first_matching_rank(result_rows, "exercise_label", expected_exercises)

        per_row.append(
            {
                "id": row["id"],
                "intent": intent,
                "routed_strategy": strategy,
                "target_source_role": target_source_role,
                "question": question,
                "top_chunk": result_rows[0]["chunk_id"] if result_rows else None,
                "top_source_role": result_rows[0].get("source_role") if result_rows else None,
                "top_section_label": result_rows[0].get("section_label") if result_rows else None,
                "top_score": result_rows[0]["score"] if result_rows else None,
                "top1_keyword_recall": keyword_recall(keyword_results, expected_keywords, top_k=1),
                "topk_keyword_recall": keyword_recall(keyword_results, expected_keywords, top_k=top_k),
                "topk_concept_recall": concept_recall(result_rows, expected_concepts, top_k=top_k),
                "section_rank": section_rank,
                "section_rr": reciprocal_rank(section_rank),
                "source_role_rank": source_role_rank,
                "source_role_rr": reciprocal_rank(source_role_rank),
                "exercise_rank": exercise_rank,
                "exercise_rr": reciprocal_rank(exercise_rank),
                "has_expected_exercise": bool(expected_exercises),
                "results": result_rows,
            }
        )

    exercise_rows = [row for row in per_row if row["has_expected_exercise"]]
    summary = {
        "strategy": "source_routed_hybrid_exact_metadata" if exact_metadata_first else "source_routed_hybrid",
        "chunk_count": sum(len(chunks) for chunks in retriever._chunks.values()),
        "avg_chunk_words": statistics.mean(
            len(words(str(chunk.get("text", "")))) for chunks in retriever._chunks.values() for chunk in chunks
        ),
        "top_k": top_k,
        "row_count": len(per_row),
        "top1_keyword_recall": statistics.mean(row["top1_keyword_recall"] for row in per_row) if per_row else 0,
        "topk_keyword_recall": statistics.mean(row["topk_keyword_recall"] for row in per_row) if per_row else 0,
        "topk_concept_recall": statistics.mean(row["topk_concept_recall"] for row in per_row) if per_row else 0,
        "section_mrr": statistics.mean(row["section_rr"] for row in per_row) if per_row else 0,
        "source_role_mrr": statistics.mean(row["source_role_rr"] for row in per_row) if per_row else 0,
        "exercise_mrr": statistics.mean(row["exercise_rr"] for row in per_row) if per_row else 0,
        "exercise_query_count": len(exercise_rows),
        "exercise_query_mrr": statistics.mean(row["exercise_rr"] for row in exercise_rows) if exercise_rows else 0,
        "exercise_query_top1_rate": statistics.mean(1.0 if row["exercise_rank"] == 1 else 0.0 for row in exercise_rows)
        if exercise_rows
        else 0,
        "top1_textbook_rate": statistics.mean(1.0 if row["top_source_role"] == "textbook" else 0.0 for row in per_row)
        if per_row
        else 0,
        "top1_solution_rate": statistics.mean(1.0 if row["top_source_role"] == "solution_manual" else 0.0 for row in per_row)
        if per_row
        else 0,
        "exact_metadata_first": exact_metadata_first,
        "dense_model": model_name,
        "sparse_weight": sparse_weight,
        "dense_weight": dense_weight,
        "source_bonus_weight": source_bonus_weight,
        "concept_bonus_weight": concept_bonus_weight,
    }
    return {"summary": summary, "rows": per_row}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v4 source-routed hybrid LinearAXIOM retrieval.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v4_source_routed_hybrid")
    parser.add_argument("--experiment-id", default="linear_axiom_v4_source_routed_hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--runner", default="local")
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-chars", type=int, default=6000)
    parser.add_argument("--sparse-weight", type=float, default=0.45)
    parser.add_argument("--dense-weight", type=float, default=0.45)
    parser.add_argument("--source-bonus-weight", type=float, default=0.08)
    parser.add_argument("--concept-bonus-weight", type=float, default=0.02)
    parser.add_argument("--exact-metadata-first", dest="exact_metadata_first", action="store_true")
    parser.add_argument("--no-exact-metadata-first", dest="exact_metadata_first", action="store_false")
    parser.set_defaults(exact_metadata_first=True)
    parser.add_argument("--skip-baseline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    eval_rows = [row for row in read_jsonl(args.eval_set) if row.get("task") == "qa"]

    results = []
    if not args.skip_baseline:
        results.append(
            evaluate_routed(
                processed_root=processed_root,
                eval_rows=eval_rows,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                exact_metadata_first=args.exact_metadata_first,
            )
        )
    results.append(
        evaluate_hybrid(
            processed_root=processed_root,
            eval_rows=eval_rows,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            exact_metadata_first=args.exact_metadata_first,
            model_name=args.model_name,
            device=args.device,
            batch_size=args.batch_size,
            max_chars=args.max_chars,
            sparse_weight=args.sparse_weight,
            dense_weight=args.dense_weight,
            source_bonus_weight=args.source_bonus_weight,
            concept_bonus_weight=args.concept_bonus_weight,
        )
    )

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "top_k": args.top_k,
        "candidate_k": args.candidate_k,
        "exact_metadata_first": args.exact_metadata_first,
        "dense_model": args.model_name,
        "results": results,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", [{"strategy": result["summary"]["strategy"], **row} for result in results for row in result["rows"]])
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
