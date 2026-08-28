from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl, write_jsonl
from axiom.web_app import DEFAULT_ALIAS_MODE, DEFAULT_PROCESSED_ROOT, DEFAULT_SEARCH_INDEX
from axiom.web_local_model_scaffold_audit_experiment import run_rows, summarize


DEFAULT_EVAL_SETS = (
    "axiom/data/eval_sets/linear_algebra_v83_general_concept_qa_v0.jsonl",
    "axiom/data/eval_sets/linear_algebra_v84_broad_concept_bridge_v0.jsonl",
    "axiom/data/eval_sets/linear_algebra_v68_natural_web_queries_v0.jsonl",
)
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def dataset_name(path: str) -> str:
    stem = Path(path).stem
    for prefix in ("linear_algebra_",):
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
    return stem


def load_dataset_rows(paths: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        name = dataset_name(path)
        for row in read_jsonl(path):
            copied = dict(row)
            copied["dataset"] = name
            copied["source_eval_set"] = path
            copied["id"] = f"{name}:{row.get('id')}"
            rows.append(copied)
    return rows


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize(rows)
    summary["action_counts"] = dict(Counter(str(row.get("status_action", "")) for row in rows))
    summary["verdict_counts"] = dict(Counter(str(row.get("final_verdict", "")) for row in rows))
    summary["repair_or_template_rate"] = (
        sum(
            1
            for row in rows
            if str(row.get("status_action", ""))
            in {"accepted_after_scaffold_citation_repair", "accepted_after_template_scaffold"}
        )
        / len(rows)
        if rows
        else 0.0
    )
    return summary


def dataset_summaries(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for name in sorted({str(row.get("dataset", "")) for row in rows}):
        output[name] = summarize_subset([row for row in rows if row.get("dataset") == name])
    return output


def category_summaries(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for key in sorted({(str(row.get("dataset", "")), str(row.get("audit_category", ""))) for row in rows}):
        dataset, category = key
        subset = [
            row
            for row in rows
            if str(row.get("dataset", "")) == dataset and str(row.get("audit_category", "")) == category
        ]
        output[f"{dataset}::{category}"] = summarize_subset(subset)
    return output


def pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "answerable_evidence_support_at_least_0_95": float(summary["evidence_package_supported_rate"]) >= 0.95,
        "answerable_final_support_at_least_0_90": float(summary["final_generation_supported_rate"]) >= 0.90,
        "unsupported_refusal_is_one": float(summary["unsupported_refusal_rate"]) == 1.0,
        "citation_clean_is_one": float(summary["citation_clean_rate"]) == 1.0,
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    summary = experiment["summary"]
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Metadata mode: `{experiment['metadata_mode']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        "",
        "## Overall Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| rows | {summary['row_count']} |",
        f"| answerable | {summary['answerable_count']} |",
        f"| unsupported | {summary['unsupported_count']} |",
        f"| evidence support | {summary['evidence_package_supported_rate']:.3f} |",
        f"| final generation support | {summary['final_generation_supported_rate']:.3f} |",
        f"| unsupported refusal | {summary['unsupported_refusal_rate']:.3f} |",
        f"| citation clean | {summary['citation_clean_rate']:.3f} |",
        f"| repair/template | {summary['repair_or_template_rate']:.3f} |",
        f"| avg latency sec | {summary['avg_latency_sec']:.2f} |",
        "",
        "## Dataset Summary",
        "",
        "| Dataset | Rows | Evidence | Final | Unsupported refusal | Citation clean | Repair/template | Failed answerable | Failed unsupported | Actions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for name, row in experiment["dataset_summaries"].items():
        actions = ", ".join(f"{key}={value}" for key, value in sorted(row["action_counts"].items()))
        lines.append(
            "| {name} | {rows} | {evidence:.3f} | {final:.3f} | {refusal:.3f} | {citation:.3f} | {repair:.3f} | {failed_a} | {failed_u} | {actions} |".format(
                name=name,
                rows=row["row_count"],
                evidence=row["evidence_package_supported_rate"],
                final=row["final_generation_supported_rate"],
                refusal=row["unsupported_refusal_rate"],
                citation=row["citation_clean_rate"],
                repair=row["repair_or_template_rate"],
                failed_a=row["failed_answerable_ids"],
                failed_u=row["failed_unsupported_ids"],
                actions=actions or "-",
            )
        )
    lines.extend(
        [
            "",
            "## Failed Rows",
            "",
            "| ID | Dataset | Category | Answerable | Evidence | Final | Action | Verdict | Reason | Concepts | Sections | Preview |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- |",
        ]
    )
    failed = [
        row
        for row in experiment["rows"]
        if (row["answerable"] and not row["final_supported"]) or ((not row["answerable"]) and not row["unsupported_refusal"])
    ]
    if not failed:
        lines.append("| - | - | - | - | - | - | - | - | - | - | - | - |")
    for row in failed:
        lines.append(
            "| {id} | {dataset} | {category} | {answerable} | {evidence} | {final} | {action} | {verdict} | {reason} | {concepts} | {sections} | {preview} |".format(
                id=row["id"],
                dataset=row.get("dataset", ""),
                category=row.get("audit_category", ""),
                answerable=row["answerable"],
                evidence=row["evidence_package_supported"],
                final=row["final_supported"] or row["unsupported_refusal"],
                action=row["status_action"],
                verdict=row["final_verdict"],
                reason=str(row["final_verdict_reason"]).replace("|", "\\|"),
                concepts=", ".join(str(item) for item in row.get("runtime_concepts", [])) or "-",
                sections=", ".join(str(item) for item in row.get("runtime_sections", [])) or "-",
                preview=str(row["answer_preview"]).replace("|", "\\|")[:220],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v89 broadens the v87/v88 web local-model audit from the compact generator set to the general concept, broad concept, and natural user-query eval sets.",
            "- A passing result would support the claim that the scaffolded `Local model` path is robust beyond curated generator rows.",
            "- Any failures should be treated as the next bottleneck map rather than hidden behind the smaller v87/v88 pass.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Broad audit of the scaffolded Local-model web path.")
    parser.add_argument("--eval-sets", nargs="+", default=list(DEFAULT_EVAL_SETS))
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v89_web_broad_local_model_audit")
    parser.add_argument("--experiment-id", default="linear_axiom_v89_web_broad_local_model_audit")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_dataset_rows(args.eval_sets)
    outputs = run_rows(
        rows=rows,
        model_id=args.model_id,
        dtype=args.dtype,
        metadata_mode=args.metadata_mode,
        top_k=args.top_k,
        selected_k=args.selected_k,
        max_chars_per_candidate=args.max_chars_per_candidate,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        processed_root=args.processed_root,
        index_name=args.index_name,
    )
    by_id = {str(row["id"]): row for row in rows}
    for row in outputs:
        source = by_id[str(row["id"])]
        row["dataset"] = source.get("dataset", "")
        row["source_eval_set"] = source.get("source_eval_set", "")
    summary = summarize_subset(outputs)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eval_sets": args.eval_sets,
        "model_id": args.model_id,
        "dtype": args.dtype,
        "metadata_mode": args.metadata_mode,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "summary": summary,
        "dataset_summaries": dataset_summaries(outputs),
        "category_summaries": category_summaries(outputs),
        "pass_summary": pass_summary(summary),
        "rows": outputs,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", outputs)
    print(markdown_summary(experiment))
    if not args.allow_fail and not experiment["pass_summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
