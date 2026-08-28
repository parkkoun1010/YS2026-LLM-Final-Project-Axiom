from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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


ROUTES = {
    "conceptual": {"strategy": "section", "target_source_role": "textbook"},
    "definition": {"strategy": "section", "target_source_role": "textbook"},
    "theorem": {"strategy": "section", "target_source_role": "textbook"},
    "exercise_solution": {"strategy": "solution", "target_source_role": "solution_manual"},
    "proof_feedback": {"strategy": "solution", "target_source_role": "solution_manual"},
    "broad": {"strategy": "graph_section", "target_source_role": None},
}


def infer_intent(row: dict[str, Any]) -> str:
    if row.get("intent"):
        return str(row["intent"])
    question = str(row.get("question", "")).lower()
    if "exercise" in question or "solution" in question:
        return "exercise_solution"
    if "definition" in question or "what is" in question:
        return "conceptual"
    return "broad"


def rerank_by_source_role(result_rows: list[dict[str, Any]], target_source_role: str | None) -> list[dict[str, Any]]:
    if not target_source_role:
        return result_rows
    preferred = [row for row in result_rows if row.get("source_role") == target_source_role]
    rest = [row for row in result_rows if row.get("source_role") != target_source_role]
    reranked = preferred + rest
    for rank, row in enumerate(reranked, start=1):
        row["rank"] = rank
    return reranked


def extract_section_exercise(question: str) -> tuple[str | None, str | None]:
    patterns = (
        r"section\s+(?P<section>\d+(?:\.\d+)*)\s+exercise\s+(?P<exercise>\d+)",
        r"exercise\s+(?P<exercise>\d+)\s+(?:in|from)\s+section\s+(?P<section>\d+(?:\.\d+)*)",
        r"섹션\s*(?P<section>\d+(?:\.\d+)*)\s*(?:exercise|연습문제|문제)\s*(?P<exercise>\d+)",
        r"(?P<section>\d+(?:\.\d+)*)\s*절\s*(?P<exercise>\d+)\s*번",
        r"(?P<section>\d+(?:\.\d+)*)\s*(?:#|no\.?|number)\s*(?P<exercise>\d+)",
    )
    for pattern in patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if match:
            return match.group("section"), match.group("exercise")
    return None, None


def section_matches(actual: Any, expected: str | None) -> bool:
    if not expected or actual is None:
        return False
    actual_text = str(actual)
    return actual_text == expected or actual_text.startswith(expected + ".")


def rerank_by_explicit_metadata(
    result_rows: list[dict[str, Any]],
    *,
    expected_section: str | None,
    expected_exercise: str | None,
    target_source_role: str | None,
) -> list[dict[str, Any]]:
    def priority(row: dict[str, Any]) -> tuple[int, int]:
        section_ok = section_matches(row.get("section_label"), expected_section)
        exercise_ok = expected_exercise is not None and str(row.get("exercise_label")) == expected_exercise
        source_ok = target_source_role is None or row.get("source_role") == target_source_role
        if section_ok and exercise_ok and source_ok:
            return (0, int(row["rank"]))
        if section_ok and source_ok:
            return (1, int(row["rank"]))
        if exercise_ok and source_ok:
            return (2, int(row["rank"]))
        if source_ok:
            return (3, int(row["rank"]))
        return (4, int(row["rank"]))

    reranked = sorted(result_rows, key=priority)
    for rank, row in enumerate(reranked, start=1):
        row["rank"] = rank
    return reranked


def result_row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("chunk_id"),
        row.get("page"),
        row.get("section_label"),
        row.get("exercise_label"),
        row.get("text_words"),
    )


class RoutedRetriever:
    def __init__(self, processed_root: Path) -> None:
        self.processed_root = processed_root
        self._retrievers: dict[str, Any] = {}
        self._chunks: dict[str, list[dict[str, Any]]] = {}
        self._chunk_by_id: dict[str, dict[str, dict[str, Any]]] = {}

    def load_strategy(self, strategy: str) -> None:
        if strategy in self._retrievers:
            return
        chunks_path = self.processed_root / f"linear_algebra_{strategy}_v0" / "chunks.jsonl"
        chunks = read_jsonl(chunks_path)
        self._chunks[strategy] = chunks
        self._chunk_by_id[strategy] = {str(row["chunk_id"]): row for row in chunks}
        self._retrievers[strategy] = load_retriever(chunks_path)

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
            rows.append(
                {
                    "rank": len(rows) + 1,
                    "score": 1.0,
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
                    "retrieval_signal": "exact_metadata",
                }
            )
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
        raw_results: list[SearchResult] = self._retrievers[strategy].search(question, top_k=candidate_k)
        rows = as_result_rows(raw_results, self._chunk_by_id[strategy])
        for row in rows:
            row["retrieval_signal"] = "sparse"
        expected_section, expected_exercise = extract_section_exercise(question)
        if exact_metadata_first:
            exact_rows = self.exact_metadata_rows(
                strategy=strategy,
                expected_section=expected_section,
                expected_exercise=expected_exercise,
                target_source_role=target_source_role,
            )
            seen = {result_row_key(row) for row in exact_rows}
            rows = exact_rows + [row for row in rows if result_row_key(row) not in seen]
        if expected_section or expected_exercise:
            rows = rerank_by_explicit_metadata(
                rows,
                expected_section=expected_section,
                expected_exercise=expected_exercise,
                target_source_role=target_source_role,
            )
        else:
            rows = rerank_by_source_role(rows, target_source_role)
        return strategy, target_source_role, rows[:top_k]


def evaluate_routed(
    *,
    processed_root: Path,
    eval_rows: list[dict[str, Any]],
    top_k: int,
    candidate_k: int,
    exact_metadata_first: bool,
) -> dict[str, Any]:
    retriever = RoutedRetriever(processed_root)
    per_row: list[dict[str, Any]] = []

    for row in eval_rows:
        question = str(row["question"])
        intent = infer_intent(row)
        strategy, target_source_role, result_rows = retriever.search(
            question=question,
            intent=intent,
            top_k=top_k,
            candidate_k=candidate_k,
            exact_metadata_first=exact_metadata_first,
        )
        pseudo_results = [
            SearchResult(
                rank=int(result["rank"]),
                score=float(result["score"]),
                chunk_id=str(result["chunk_id"]),
                title=str(result["title"]),
                page=int(result["page"]),
                text="",
            )
            for result in result_rows
        ]
        # Use the stored metadata rows for all metadata metrics, and chunk snippets for keyword metrics.
        text_by_id = {
            str(chunk["chunk_id"]): str(chunk.get("text", ""))
            for chunk in retriever._chunks[strategy]
        }
        keyword_results = [
            SearchResult(
                rank=result.rank,
                score=result.score,
                chunk_id=result.chunk_id,
                title=result.title,
                page=result.page,
                text=text_by_id.get(result.chunk_id, ""),
            )
            for result in pseudo_results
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
        "strategy": "source_routed_sparse_exact_metadata" if exact_metadata_first else "source_routed_sparse",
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
    }
    return {"summary": summary, "rows": per_row}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run source-routed LinearAXIOM retrieval.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_routed_retrieval_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v2_source_routed_sparse")
    parser.add_argument("--experiment-id", default="linear_axiom_v2_source_routed_sparse")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("--runner", default="local")
    parser.add_argument("--exact-metadata-first", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eval_rows = [row for row in read_jsonl(args.eval_set) if row.get("task") == "qa"]
    result = evaluate_routed(
        processed_root=Path(args.processed_root),
        eval_rows=eval_rows,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        exact_metadata_first=args.exact_metadata_first,
    )
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "top_k": args.top_k,
        "candidate_k": args.candidate_k,
        "exact_metadata_first": args.exact_metadata_first,
        "results": [result],
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", result["rows"])
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
