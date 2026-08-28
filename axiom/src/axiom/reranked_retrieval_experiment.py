from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from axiom.hybrid_retrieval_experiment import (
    HybridRoutedRetriever,
    chunk_to_result_row,
    embedding_text,
    evaluate_hybrid,
)
from axiom.io import read_jsonl, write_jsonl
from axiom.retrieval_experiment import (
    concept_recall,
    first_matching_rank,
    keyword_recall,
    markdown_summary,
    reciprocal_rank,
    words,
)
from axiom.retrieve import SearchResult
from axiom.routed_retrieval_experiment import result_row_key


def import_cross_encoder() -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required for v5 reranking. "
            "Install it with `pip install sentence-transformers==3.3.1`."
        ) from exc
    return CrossEncoder


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high <= low:
        return [1.0 if value > 0 else 0.0 for value in values]
    return [(value - low) / (high - low) for value in values]


class CrossEncoderReranker:
    def __init__(
        self,
        *,
        model_name: str,
        device: str | None,
        max_length: int,
        batch_size: int,
    ) -> None:
        CrossEncoder = import_cross_encoder()
        model_kwargs = {"device": device} if device else {}
        self.model = CrossEncoder(model_name, max_length=max_length, **model_kwargs)
        self.model_name = model_name
        self.batch_size = batch_size

    def rerank(
        self,
        *,
        question: str,
        candidate_rows: list[dict[str, Any]],
        chunks_by_key: dict[tuple[Any, ...], dict[str, Any]],
        evidence_max_chars: int,
        hybrid_weight: float,
        rerank_weight: float,
    ) -> list[dict[str, Any]]:
        pairs: list[tuple[str, str]] = []
        for row in candidate_rows:
            chunk = chunks_by_key.get(result_row_key(row))
            evidence = embedding_text(chunk or row, max_chars=evidence_max_chars)
            pairs.append((question, evidence))

        raw_scores = [float(score) for score in self.model.predict(pairs, batch_size=self.batch_size)]
        rerank_scores = minmax(raw_scores)
        hybrid_scores = minmax([float(row.get("score", 0.0)) for row in candidate_rows])

        scored_rows: list[dict[str, Any]] = []
        for row, raw_score, rerank_score, hybrid_score in zip(
            candidate_rows,
            raw_scores,
            rerank_scores,
            hybrid_scores,
        ):
            scored = dict(row)
            scored["hybrid_pre_rerank_score"] = row.get("score")
            scored["cross_encoder_raw_score"] = raw_score
            scored["cross_encoder_score"] = rerank_score
            scored["score"] = rerank_weight * rerank_score + hybrid_weight * hybrid_score
            scored["retrieval_signal"] = f"{row.get('retrieval_signal', 'hybrid')}+cross_encoder"
            scored_rows.append(scored)

        scored_rows.sort(key=lambda row: float(row["score"]), reverse=True)
        for rank, row in enumerate(scored_rows, start=1):
            row["rank"] = rank
        return scored_rows


def evaluate_reranked(
    *,
    processed_root: Path,
    eval_rows: list[dict[str, Any]],
    top_k: int,
    candidate_k: int,
    rerank_k: int,
    exact_metadata_first: bool,
    embedding_model_name: str,
    reranker_model_name: str,
    device: str | None,
    batch_size: int,
    reranker_batch_size: int,
    max_chars: int,
    evidence_max_chars: int,
    sparse_weight: float,
    dense_weight: float,
    source_bonus_weight: float,
    concept_bonus_weight: float,
    hybrid_weight: float,
    rerank_weight: float,
) -> dict[str, Any]:
    retriever = HybridRoutedRetriever(
        processed_root=processed_root,
        model_name=embedding_model_name,
        device=device,
        batch_size=batch_size,
        max_chars=max_chars,
        sparse_weight=sparse_weight,
        dense_weight=dense_weight,
        source_bonus_weight=source_bonus_weight,
        concept_bonus_weight=concept_bonus_weight,
    )
    reranker = CrossEncoderReranker(
        model_name=reranker_model_name,
        device=device,
        max_length=512,
        batch_size=reranker_batch_size,
    )
    per_row: list[dict[str, Any]] = []

    for row in eval_rows:
        question = str(row["question"])
        intent = str(row.get("intent") or "broad")
        strategy, target_source_role, candidate_rows = retriever.search(
            question=question,
            intent=intent,
            top_k=rerank_k,
            candidate_k=candidate_k,
            exact_metadata_first=exact_metadata_first,
        )
        chunks_by_key = {
            result_row_key(chunk_to_result_row(chunk=chunk, rank=0, score=0.0, retrieval_signal="lookup")): chunk
            for chunk in retriever._chunks[strategy]
        }
        result_rows = reranker.rerank(
            question=question,
            candidate_rows=candidate_rows,
            chunks_by_key=chunks_by_key,
            evidence_max_chars=evidence_max_chars,
            hybrid_weight=hybrid_weight,
            rerank_weight=rerank_weight,
        )[:top_k]
        text_by_key = {key: str(chunk.get("text", "")) for key, chunk in chunks_by_key.items()}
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
        "strategy": "source_routed_hybrid_cross_encoder_reranked",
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
        "dense_model": embedding_model_name,
        "reranker_model": reranker_model_name,
        "rerank_k": rerank_k,
        "hybrid_weight": hybrid_weight,
        "rerank_weight": rerank_weight,
    }
    return {"summary": summary, "rows": per_row}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v5 hybrid + cross-encoder reranked LinearAXIOM retrieval.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v5_hybrid_reranked")
    parser.add_argument("--experiment-id", default="linear_axiom_v5_hybrid_reranked")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=80)
    parser.add_argument("--rerank-k", type=int, default=30)
    parser.add_argument("--runner", default="local")
    parser.add_argument("--embedding-model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--reranker-model-name", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--reranker-batch-size", type=int, default=16)
    parser.add_argument("--max-chars", type=int, default=6000)
    parser.add_argument("--evidence-max-chars", type=int, default=1800)
    parser.add_argument("--sparse-weight", type=float, default=0.45)
    parser.add_argument("--dense-weight", type=float, default=0.45)
    parser.add_argument("--source-bonus-weight", type=float, default=0.08)
    parser.add_argument("--concept-bonus-weight", type=float, default=0.02)
    parser.add_argument("--hybrid-weight", type=float, default=0.25)
    parser.add_argument("--rerank-weight", type=float, default=0.75)
    parser.add_argument("--exact-metadata-first", dest="exact_metadata_first", action="store_true")
    parser.add_argument("--no-exact-metadata-first", dest="exact_metadata_first", action="store_false")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.set_defaults(exact_metadata_first=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    eval_rows = [row for row in read_jsonl(args.eval_set) if row.get("task") == "qa"]

    results = []
    if not args.skip_baseline:
        results.append(
            evaluate_hybrid(
                processed_root=processed_root,
                eval_rows=eval_rows,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                exact_metadata_first=args.exact_metadata_first,
                model_name=args.embedding_model_name,
                device=args.device,
                batch_size=args.batch_size,
                max_chars=args.max_chars,
                sparse_weight=args.sparse_weight,
                dense_weight=args.dense_weight,
                source_bonus_weight=args.source_bonus_weight,
                concept_bonus_weight=args.concept_bonus_weight,
            )
        )
    results.append(
        evaluate_reranked(
            processed_root=processed_root,
            eval_rows=eval_rows,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            rerank_k=args.rerank_k,
            exact_metadata_first=args.exact_metadata_first,
            embedding_model_name=args.embedding_model_name,
            reranker_model_name=args.reranker_model_name,
            device=args.device,
            batch_size=args.batch_size,
            reranker_batch_size=args.reranker_batch_size,
            max_chars=args.max_chars,
            evidence_max_chars=args.evidence_max_chars,
            sparse_weight=args.sparse_weight,
            dense_weight=args.dense_weight,
            source_bonus_weight=args.source_bonus_weight,
            concept_bonus_weight=args.concept_bonus_weight,
            hybrid_weight=args.hybrid_weight,
            rerank_weight=args.rerank_weight,
        )
    )

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "top_k": args.top_k,
        "candidate_k": args.candidate_k,
        "rerank_k": args.rerank_k,
        "exact_metadata_first": args.exact_metadata_first,
        "dense_model": args.embedding_model_name,
        "reranker_model": args.reranker_model_name,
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
