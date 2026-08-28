from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import section_matches
from axiom.io import read_jsonl, write_jsonl
from axiom.targeted_broad_retry_experiment import evidence_satisfies_concept, evidence_text


DEFAULT_STRATEGIES = ("page", "fixed", "section", "solution", "graph_section")
FORMULA_NORMALIZATION_PAIRS = (
    ("unicode_minus", "−", "-"),
    ("unicode_multiply", "×", "x"),
    ("transpose_t", "^T", "^t"),
)


def load_eval_rows(eval_set: Path, unsupported_eval_set: Path | None) -> list[dict[str, Any]]:
    rows = [row for row in read_jsonl(eval_set) if bool(row.get("answerable", True))]
    if unsupported_eval_set is not None and unsupported_eval_set.exists():
        rows.extend(row for row in read_jsonl(unsupported_eval_set) if bool(row.get("answerable", True)))
    return rows


def load_strategy_chunks(processed_root: Path, strategy: str) -> list[dict[str, Any]]:
    path = processed_root / f"linear_algebra_{strategy}_v0" / "chunks.jsonl"
    if not path.exists():
        return []
    return read_jsonl(path)


def text_for_chunk(chunk: dict[str, Any]) -> str:
    return "\n".join(
        [
            str(chunk.get("section_title", "")),
            " ".join(str(item) for item in chunk.get("concepts", [])),
            str(chunk.get("text", "")),
        ]
    )


def normalized_formula_text(text: str) -> str:
    normalized = text
    for _, source, target in FORMULA_NORMALIZATION_PAIRS:
        normalized = normalized.replace(source, target)
    normalized = re.sub(r"\s+", "", normalized.lower())
    return normalized


def row_matches_chunk(row: dict[str, Any], chunk: dict[str, Any]) -> dict[str, bool]:
    text = text_for_chunk(chunk)
    concepts = [str(item).lower() for item in row.get("expected_concepts", [])]
    keywords = [str(item).lower() for item in row.get("expected_keywords", [])]
    sections = [str(item) for item in row.get("expected_section_labels", [])]
    exercises = [str(item) for item in row.get("expected_exercise_labels", [])]
    roles = [str(item) for item in row.get("expected_source_roles", [])]

    return {
        "role": not roles or str(chunk.get("source_role")) in roles,
        "section": not sections
        or (
            chunk.get("section_label") is not None
            and any(section_matches(str(chunk.get("section_label")), section) for section in sections)
        ),
        "exercise": not exercises or str(chunk.get("exercise_label")) in exercises,
        "concept": not concepts or all(evidence_satisfies_concept(concept, text) for concept in concepts),
        "keyword": not keywords
        or all(keyword in text.lower() or keyword.replace(" ", "") in normalized_formula_text(text) for keyword in keywords),
    }


def best_chunk_for_row(row: dict[str, Any], chunks: list[dict[str, Any]]) -> dict[str, Any] | None:
    roles = [str(item) for item in row.get("expected_source_roles", [])]
    sections = [str(item) for item in row.get("expected_section_labels", [])]
    exercises = [str(item) for item in row.get("expected_exercise_labels", [])]

    best: tuple[float, dict[str, Any]] | None = None
    for chunk in chunks:
        matches = row_matches_chunk(row, chunk)
        score = 0.0
        if matches["role"]:
            score += 2.0
        if matches["section"]:
            score += 4.0
        if matches["exercise"]:
            score += 5.0
        if matches["concept"]:
            score += 4.0
        if matches["keyword"]:
            score += 1.0
        if roles and str(chunk.get("source_role")) not in roles:
            score -= 2.0
        if sections and chunk.get("section_label") is None:
            score -= 1.0
        if exercises and chunk.get("exercise_label") is None:
            score -= 2.0
        if best is None or score > best[0]:
            best = (score, chunk)
    return None if best is None else best[1]


def formula_normalization_hits(chunks: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for chunk in chunks:
        text = str(chunk.get("text", ""))
        for label, source, target in FORMULA_NORMALIZATION_PAIRS:
            if source in text and source != target:
                counts[label] += 1
    return dict(counts)


def summarize_strategy(strategy: str, rows: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    outputs: list[dict[str, Any]] = []
    for row in rows:
        best = best_chunk_for_row(row, chunks)
        matches = row_matches_chunk(row, best) if best is not None else {}
        full_support = bool(best is not None and all(matches.values()))
        outputs.append(
            {
                "strategy": strategy,
                "id": row["id"],
                "intent": row.get("intent"),
                "best_chunk_id": None if best is None else best.get("chunk_id"),
                "best_section": None if best is None else best.get("section_label"),
                "best_role": None if best is None else best.get("source_role"),
                "best_exercise": None if best is None else best.get("exercise_label"),
                "role_match": bool(matches.get("role", False)),
                "section_match": bool(matches.get("section", False)),
                "exercise_match": bool(matches.get("exercise", False)),
                "concept_match": bool(matches.get("concept", False)),
                "keyword_match": bool(matches.get("keyword", False)),
                "full_support": full_support,
            }
        )

    def rate(key: str) -> float:
        return statistics.mean(float(row[key]) for row in outputs) if outputs else 0.0

    words = [len(str(chunk.get("text", "")).split()) for chunk in chunks]
    summary = {
        "strategy": strategy,
        "chunk_count": len(chunks),
        "avg_words": statistics.mean(words) if words else 0.0,
        "row_count": len(rows),
        "full_support_rate": rate("full_support"),
        "role_match_rate": rate("role_match"),
        "section_match_rate": rate("section_match"),
        "exercise_match_rate": rate("exercise_match"),
        "concept_match_rate": rate("concept_match"),
        "keyword_match_rate": rate("keyword_match"),
        "formula_normalization_hits": formula_normalization_hits(chunks),
    }
    return summary, outputs


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Unsupported eval set: `{experiment.get('unsupported_eval_set') or '-'}`",
        f"- Runner: `{experiment['runner']}`",
        "",
        "## Summary",
        "",
        "| Strategy | Chunks | Avg words | Full support | Role | Section | Exercise | Concept | Keyword |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {strategy} | {chunk_count} | {avg_words:.1f} | {full_support_rate:.3f} | "
            "{role_match_rate:.3f} | {section_match_rate:.3f} | {exercise_match_rate:.3f} | "
            "{concept_match_rate:.3f} | {keyword_match_rate:.3f} |".format(**row)
        )
    lines.extend(["", "## Formula Normalization Signals", ""])
    for row in experiment["summaries"]:
        lines.append(f"- `{row['strategy']}`: {row['formula_normalization_hits']}")
    lines.extend(["", "## Failed Full-Support Rows", ""])
    for row in experiment["rows"]:
        if not row["full_support"]:
            lines.append(
                f"- `{row['strategy']}` `{row['id']}` role={row['role_match']} section={row['section_match']} "
                f"exercise={row['exercise_match']} concept={row['concept_match']} keyword={row['keyword_match']} "
                f"best={row['best_chunk_id']}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark LinearAXIOM parser outputs in a Document-Parse-style structural evaluation.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl")
    parser.add_argument("--unsupported-eval-set", default="axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_unsupported_v0.jsonl")
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES))
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v35_document_parse_style_benchmark")
    parser.add_argument("--experiment-id", default="linear_axiom_v35_document_parse_style_benchmark")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_eval_rows(Path(args.eval_set), Path(args.unsupported_eval_set) if args.unsupported_eval_set else None)
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for strategy in args.strategies:
        chunks = load_strategy_chunks(Path(args.processed_root), strategy)
        summary, strategy_rows = summarize_strategy(strategy, rows, chunks)
        summaries.append(summary)
        all_rows.extend(strategy_rows)

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "unsupported_eval_set": args.unsupported_eval_set,
        "strategies": args.strategies,
        "summaries": summaries,
        "rows": all_rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
