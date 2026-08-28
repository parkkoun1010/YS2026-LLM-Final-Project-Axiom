from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import section_matches
from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import evidence_package_verdict
from axiom.targeted_broad_retry_experiment import strict_citation_error
from axiom.web_app import DEFAULT_ALIAS_MODE, extractive_answer, get_retriever, runtime_row_for_question, select_web_evidence


DEFAULT_DATASET_SPECS = (
    (
        "v30_english_fresh",
        "axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl",
        "axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_unsupported_v0.jsonl",
    ),
    (
        "v37_korean_mixed",
        "axiom/data/eval_sets/linear_algebra_v37_multilingual_retrieval_v0.jsonl",
        "axiom/data/eval_sets/linear_algebra_v37_multilingual_unsupported_v0.jsonl",
    ),
    (
        "v48_fresh_localized",
        "axiom/data/eval_sets/linear_algebra_v48_fresh_localized_alias_retrieval_v0.jsonl",
        "axiom/data/eval_sets/linear_algebra_v48_fresh_localized_alias_unsupported_v0.jsonl",
    ),
)
DEFAULT_PROCESSED_ROOT = "axiom/data/processed"
DEFAULT_INDEX_NAME = "linear_algebra_graph_section_v0"
DEFAULT_CONDITIONS = ("guarded_no_formula", "guarded_formula")


def parse_dataset_specs(values: list[str]) -> list[tuple[str, Path, Path]]:
    specs: list[tuple[str, Path, Path]] = []
    for value in values:
        parts = value.split("=")
        if len(parts) != 3:
            raise ValueError(f"Dataset spec must be label=answerable_path=unsupported_path: {value}")
        specs.append((parts[0], Path(parts[1]), Path(parts[2])))
    return specs


def load_rows(specs: list[tuple[str, Path, Path]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, answerable_path, unsupported_path in specs:
        for source_path, answerable in ((answerable_path, True), (unsupported_path, False)):
            for row in read_jsonl(source_path):
                copied = dict(row)
                copied["eval_dataset"] = label
                copied["answerable"] = answerable
                rows.append(copied)
    return rows


def top1_supported(row: dict[str, Any], selected: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    if not bool(row.get("answerable", True)):
        return (not selected), ([] if not selected else ["unsupported_false_evidence"])
    if not selected:
        return False, ["empty_selection"]
    return evidence_package_verdict(row, selected[:1])


def top1_location_status(row: dict[str, Any], selected: list[dict[str, Any]]) -> dict[str, Any]:
    if not bool(row.get("answerable", True)) or not selected:
        return {
            "top1_source_match": False,
            "top1_section_match": False,
            "top1_exercise_match": False,
        }
    item = selected[0]
    roles = [str(role) for role in row.get("expected_source_roles", [])]
    sections = [str(section) for section in row.get("expected_section_labels", [])]
    exercises = [str(exercise) for exercise in row.get("expected_exercise_labels", [])]
    source_match = not roles or str(item.get("source_role")) in roles
    section_match = not sections or (
        item.get("section_label") is not None
        and any(section_matches(str(item.get("section_label")), section) for section in sections)
    )
    exercise_match = not exercises or str(item.get("exercise_label")) in exercises
    return {
        "top1_source_match": source_match,
        "top1_section_match": section_match,
        "top1_exercise_match": exercise_match,
    }


def run_condition(
    *,
    condition: str,
    rows: list[dict[str, Any]],
    processed_root: str,
    index_name: str,
    alias_dtype: str,
    top_k: int,
    selected_k: int,
    max_chars_per_candidate: int,
) -> list[dict[str, Any]]:
    retriever = get_retriever(processed_root, index_name)
    formula_aware = condition == "guarded_formula"
    outputs: list[dict[str, Any]] = []
    for row in rows:
        started = time.perf_counter()
        question = str(row.get("question", ""))
        retrieved = retriever.search(question, top_k=top_k, max_chars=max_chars_per_candidate)
        runtime = runtime_row_for_question(
            question,
            DEFAULT_ALIAS_MODE,
            retrieved,
            processed_root=processed_root,
            alias_dtype=alias_dtype,
        )
        selected = select_web_evidence(
            runtime,
            selected_k=selected_k,
            processed_root=processed_root,
            safety_gate=True,
            formula_aware=formula_aware,
        )
        answer = extractive_answer(question, runtime, selected)
        package_supported, package_missing = evidence_package_verdict(row, selected)
        top1_ok, top1_missing = top1_supported(row, selected)
        location = top1_location_status(row, selected)
        elapsed = time.perf_counter() - started
        outputs.append(
            {
                "condition": condition,
                "eval_dataset": row.get("eval_dataset"),
                "id": row.get("id"),
                "intent": row.get("intent") if bool(row.get("answerable", True)) else "unsupported",
                "answerable": bool(row.get("answerable", True)),
                "question": question,
                "runtime_concepts": runtime.get("expected_concepts", []),
                "runtime_sections": runtime.get("expected_section_labels", []),
                "runtime_roles": runtime.get("expected_source_roles", []),
                "runtime_exercises": runtime.get("expected_exercise_labels", []),
                "web_refusal_reason": runtime.get("web_refusal_reason", ""),
                "retrieved_chunk_ids": [item.get("chunk_id") for item in retrieved],
                "selected_chunk_ids": [item.get("chunk_id") for item in selected],
                "selected_sections": [item.get("section_label") for item in selected],
                "selected_exercises": [item.get("exercise_label") for item in selected],
                "selected_roles": [item.get("source_role") for item in selected],
                "top1_chunk_id": selected[0].get("chunk_id") if selected else None,
                "top1_section": selected[0].get("section_label") if selected else None,
                "top1_exercise": selected[0].get("exercise_label") if selected else None,
                "top1_role": selected[0].get("source_role") if selected else None,
                "top1_formula_hits": selected[0].get("formula_target_hits", []) if selected else [],
                "evidence_package_supported": package_supported,
                "evidence_package_missing": package_missing,
                "top1_supported": top1_ok,
                "top1_missing": top1_missing,
                **location,
                "answer": answer,
                "citation_error": strict_citation_error(answer, selected),
                "latency_sec": elapsed,
            }
        )
    return outputs


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def summarize_group(rows: list[dict[str, Any]], *, condition: str, eval_dataset: str | None = None) -> dict[str, Any]:
    selected = [row for row in rows if row["condition"] == condition]
    if eval_dataset is not None:
        selected = [row for row in selected if row["eval_dataset"] == eval_dataset]
    answerable = [row for row in selected if row["answerable"]]
    unsupported = [row for row in selected if not row["answerable"]]
    unsupported_empty = [row for row in unsupported if not row["selected_chunk_ids"]]
    latencies = [float(row["latency_sec"]) for row in selected]
    top1_failures = [row for row in answerable if not row["top1_supported"]]
    package_failures = [row for row in answerable if not row["evidence_package_supported"]]
    top1_missing = Counter(
        missing for row in top1_failures for missing in row.get("top1_missing", [])
    )
    return {
        "condition": condition,
        "eval_dataset": eval_dataset or "all",
        "row_count": len(selected),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "answerable_evidence_support_rate": rate(answerable, "evidence_package_supported"),
        "answerable_top1_support_rate": rate(answerable, "top1_supported"),
        "top1_source_match_rate": rate(answerable, "top1_source_match"),
        "top1_section_match_rate": rate(answerable, "top1_section_match"),
        "top1_exercise_match_rate": rate(answerable, "top1_exercise_match"),
        "unsupported_empty_selection_rate": len(unsupported_empty) / len(unsupported) if unsupported else 0.0,
        "unsupported_false_evidence_rate": 1.0 - (len(unsupported_empty) / len(unsupported) if unsupported else 0.0),
        "citation_clean_rate": rate(selected, "citation_error") if False else (
            sum(1 for row in selected if not row["citation_error"]) / len(selected) if selected else 0.0
        ),
        "avg_latency_sec": statistics.mean(latencies) if latencies else 0.0,
        "p95_latency_sec": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else 0.0,
        "failed_answerable_ids": [str(row["id"]) for row in package_failures],
        "failed_top1_ids": [str(row["id"]) for row in top1_failures],
        "top1_missing_reasons": dict(top1_missing),
        "unsupported_with_evidence_ids": [str(row["id"]) for row in unsupported if row["selected_chunk_ids"]],
    }


def summarize(rows: list[dict[str, Any]], conditions: list[str]) -> list[dict[str, Any]]:
    datasets = sorted({str(row["eval_dataset"]) for row in rows})
    summaries: list[dict[str, Any]] = []
    for condition in conditions:
        summaries.append(summarize_group(rows, condition=condition))
        for dataset in datasets:
            summaries.append(summarize_group(rows, condition=condition, eval_dataset=dataset))
    return summaries


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Index: `{experiment['index_name']}`",
        f"- Row count: `{experiment['row_count']}`",
        "",
        "## Summary",
        "",
        "| Condition | Dataset | Evidence support | Top-1 support | Top-1 section | Top-1 exercise | Unsupported empty | Unsupported false evidence | Avg sec | Failed top-1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {condition} | {eval_dataset} | {answerable_evidence_support_rate:.3f} | "
            "{answerable_top1_support_rate:.3f} | {top1_section_match_rate:.3f} | "
            "{top1_exercise_match_rate:.3f} | {unsupported_empty_selection_rate:.3f} | "
            "{unsupported_false_evidence_rate:.3f} | {avg_latency_sec:.2f} | {failed_top1_ids} |".format(**row)
        )
    lines.extend(["", "## Notes", ""])
    lines.append("- `guarded_no_formula` is the v49/v53 guarded web path without formula-aware reranking.")
    lines.append("- `guarded_formula` is the current web app default with guarded formula-aware evidence reranking.")
    lines.append("- Top-1 support matters because the web answer cites and summarizes the first selected evidence item.")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit broad web QA top-1 evidence quality.")
    parser.add_argument(
        "--dataset",
        action="append",
        default=[f"{label}={answerable}={unsupported}" for label, answerable, unsupported in DEFAULT_DATASET_SPECS],
        help="Dataset spec in label=answerable_path=unsupported_path form. May be repeated.",
    )
    parser.add_argument("--processed-root", default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--index-name", default=DEFAULT_INDEX_NAME)
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v54_broad_web_top1_audit")
    parser.add_argument("--experiment-id", default="linear_axiom_v54_broad_web_top1_audit")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_specs = parse_dataset_specs(args.dataset)
    eval_rows = load_rows(dataset_specs)
    all_rows: list[dict[str, Any]] = []
    for condition in args.conditions:
        all_rows.extend(
            run_condition(
                condition=condition,
                rows=eval_rows,
                processed_root=args.processed_root,
                index_name=args.index_name,
                alias_dtype=args.alias_dtype,
                top_k=args.top_k,
                selected_k=args.selected_k,
                max_chars_per_candidate=args.max_chars_per_candidate,
            )
        )
    summaries = summarize(all_rows, list(args.conditions))
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "datasets": [(label, str(answerable), str(unsupported)) for label, answerable, unsupported in dataset_specs],
        "conditions": list(args.conditions),
        "row_count": len(eval_rows),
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
