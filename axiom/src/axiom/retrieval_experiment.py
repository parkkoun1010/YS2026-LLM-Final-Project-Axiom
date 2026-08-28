from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl, write_jsonl
from axiom.retrieve import SearchResult, load_retriever


DEFAULT_STRATEGIES = ("page", "fixed", "section", "solution", "graph_section")


def words(text: str) -> list[str]:
    return text.split()


def lower_contains(text: str, needle: str) -> bool:
    return needle.lower() in text.lower()


def keyword_recall(results: list[SearchResult], keywords: list[str], top_k: int) -> float:
    if not keywords:
        return 1.0
    haystack = "\n".join(result.text for result in results[:top_k])
    hits = sum(1 for keyword in keywords if lower_contains(haystack, keyword))
    return hits / len(keywords)


def concept_recall(result_rows: list[dict[str, Any]], expected_concepts: list[str], top_k: int) -> float:
    if not expected_concepts:
        return 1.0
    seen: set[str] = set()
    for row in result_rows[:top_k]:
        seen.update(str(concept).lower() for concept in row.get("concepts", []))
    hits = sum(1 for concept in expected_concepts if concept.lower() in seen)
    return hits / len(expected_concepts)


def first_matching_rank(
    result_rows: list[dict[str, Any]],
    key: str,
    expected_values: list[str],
) -> int | None:
    if not expected_values:
        return None
    expected = {value.lower() for value in expected_values}
    for index, row in enumerate(result_rows, start=1):
        value = row.get(key)
        if value is None:
            continue
        values = value if isinstance(value, list) else [value]
        for item in values:
            item_text = str(item).lower()
            if item_text in expected:
                return index
            if key == "section_label" and any(item_text.startswith(parent + ".") for parent in expected):
                return index
    return None


def reciprocal_rank(rank: int | None) -> float:
    return 0.0 if rank is None else 1.0 / rank


def as_result_rows(results: list[SearchResult], chunk_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        source = chunk_by_id.get(result.chunk_id, {})
        rows.append(
            {
                "rank": result.rank,
                "score": result.score,
                "chunk_id": result.chunk_id,
                "title": result.title,
                "page": result.page,
                "source_role": source.get("source_role"),
                "structure": source.get("structure"),
                "section_label": source.get("section_label"),
                "section_title": source.get("section_title"),
                "exercise_label": source.get("exercise_label"),
                "concepts": source.get("concepts", []),
                "text_words": len(words(result.text)),
            }
        )
    return rows


def evaluate_strategy(
    *,
    strategy: str,
    chunks_path: Path,
    eval_rows: list[dict[str, Any]],
    top_k: int,
) -> dict[str, Any]:
    chunks = read_jsonl(chunks_path)
    chunk_by_id = {str(row["chunk_id"]): row for row in chunks}
    retriever = load_retriever(chunks_path)
    per_row: list[dict[str, Any]] = []

    for row in eval_rows:
        question = str(row["question"])
        results = retriever.search(question, top_k=top_k)
        result_rows = as_result_rows(results, chunk_by_id)

        expected_keywords = list(row.get("expected_keywords", []))
        expected_concepts = list(row.get("expected_concepts", []))
        expected_sections = list(row.get("expected_section_labels", []))
        expected_source_roles = list(row.get("expected_source_roles", []))
        expected_exercises = [str(item) for item in row.get("expected_exercise_labels", [])]

        top1_keyword_recall = keyword_recall(results, expected_keywords, top_k=1)
        topk_keyword_recall = keyword_recall(results, expected_keywords, top_k=top_k)
        topk_concept_recall = concept_recall(result_rows, expected_concepts, top_k=top_k)
        section_rank = first_matching_rank(result_rows, "section_label", expected_sections)
        source_role_rank = first_matching_rank(result_rows, "source_role", expected_source_roles)
        exercise_rank = first_matching_rank(result_rows, "exercise_label", expected_exercises)

        per_row.append(
            {
                "id": row["id"],
                "question": question,
                "top_chunk": result_rows[0]["chunk_id"] if result_rows else None,
                "top_source_role": result_rows[0].get("source_role") if result_rows else None,
                "top_section_label": result_rows[0].get("section_label") if result_rows else None,
                "top_score": result_rows[0]["score"] if result_rows else None,
                "top1_keyword_recall": top1_keyword_recall,
                "topk_keyword_recall": topk_keyword_recall,
                "topk_concept_recall": topk_concept_recall,
                "section_rank": section_rank,
                "section_rr": reciprocal_rank(section_rank),
                "source_role_rank": source_role_rank,
                "source_role_rr": reciprocal_rank(source_role_rank),
                "exercise_rank": exercise_rank,
                "exercise_rr": reciprocal_rank(exercise_rank),
                "results": result_rows,
            }
        )

    summary = {
        "strategy": strategy,
        "chunks_path": str(chunks_path),
        "chunk_count": len(chunks),
        "avg_chunk_words": statistics.mean(len(words(str(row.get("text", "")))) for row in chunks) if chunks else 0,
        "top_k": top_k,
        "row_count": len(per_row),
        "top1_keyword_recall": statistics.mean(row["top1_keyword_recall"] for row in per_row) if per_row else 0,
        "topk_keyword_recall": statistics.mean(row["topk_keyword_recall"] for row in per_row) if per_row else 0,
        "topk_concept_recall": statistics.mean(row["topk_concept_recall"] for row in per_row) if per_row else 0,
        "section_mrr": statistics.mean(row["section_rr"] for row in per_row) if per_row else 0,
        "source_role_mrr": statistics.mean(row["source_role_rr"] for row in per_row) if per_row else 0,
        "exercise_mrr": statistics.mean(row["exercise_rr"] for row in per_row) if per_row else 0,
        "top1_textbook_rate": statistics.mean(1.0 if row["top_source_role"] == "textbook" else 0.0 for row in per_row)
        if per_row
        else 0,
        "top1_solution_rate": statistics.mean(1.0 if row["top_source_role"] == "solution_manual" else 0.0 for row in per_row)
        if per_row
        else 0,
    }
    return {"summary": summary, "rows": per_row}


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Top-k: `{experiment['top_k']}`",
        f"- Runner: `{experiment.get('runner', 'unknown')}`",
        "",
        "## Strategy Summary",
        "",
        "| Strategy | Chunks | Avg words | Top1 keyword recall | Top-k keyword recall | Concept recall | Section MRR | Source-role MRR | Exercise MRR | Top1 textbook | Top1 solution |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in experiment["results"]:
        summary = result["summary"]
        lines.append(
            "| {strategy} | {chunk_count} | {avg_chunk_words:.1f} | {top1_keyword_recall:.3f} | "
            "{topk_keyword_recall:.3f} | {topk_concept_recall:.3f} | {section_mrr:.3f} | "
            "{source_role_mrr:.3f} | {exercise_mrr:.3f} | {top1_textbook_rate:.3f} | {top1_solution_rate:.3f} |".format(**summary)
        )

    extra_metric_rows = [
        result["summary"]
        for result in experiment["results"]
        if "exercise_query_mrr" in result["summary"]
    ]
    if extra_metric_rows:
        lines.extend(
            [
                "",
                "## Exercise Query Metrics",
                "",
                "| Strategy | Exercise rows | Exercise-query MRR | Exercise-query top1 rate |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for summary in extra_metric_rows:
            lines.append(
                "| {strategy} | {exercise_query_count} | {exercise_query_mrr:.3f} | "
                "{exercise_query_top1_rate:.3f} |".format(**summary)
            )

    lines.extend(["", "## Top-1 Retrievals", ""])
    for result in experiment["results"]:
        lines.extend(["", f"### {result['summary']['strategy']}", ""])
        lines.append("| Row | Top chunk | Role | Section | Score |")
        lines.append("| --- | --- | --- | --- | ---: |")
        for row in result["rows"]:
            lines.append(
                f"| {row['id']} | `{row['top_chunk']}` | {row['top_source_role']} | "
                f"{row['top_section_label']} | {row['top_score']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LinearAXIOM retrieval experiments across corpus variants.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_retrieval_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v1_sparse_retrieval")
    parser.add_argument("--experiment-id", default="linear_axiom_v1_sparse_retrieval")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES))
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    eval_set = Path(args.eval_set)
    output_dir = Path(args.output_dir)
    eval_rows = [row for row in read_jsonl(eval_set) if row.get("task") == "qa"]

    results = []
    for strategy in args.strategies:
        chunks_path = processed_root / f"linear_algebra_{strategy}_v0" / "chunks.jsonl"
        result = evaluate_strategy(
            strategy=strategy,
            chunks_path=chunks_path,
            eval_rows=eval_rows,
            top_k=args.top_k,
        )
        results.append(result)

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": str(eval_set),
        "top_k": args.top_k,
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", [{"strategy": result["summary"]["strategy"], **row} for result in results for row in result["rows"]])
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
