from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl, write_jsonl
from axiom.web_app import DEFAULT_ALIAS_MODE, DEFAULT_PROCESSED_ROOT, DEFAULT_SEARCH_INDEX
from axiom.web_user_audit_experiment import run_audit, summarize


DEFAULT_EVAL_SET = "axiom/data/eval_sets/linear_algebra_v68_natural_web_queries_v0.jsonl"


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def category_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for category in sorted({str(row.get("audit_category", "")) for row in rows}):
        subset = [row for row in rows if row.get("audit_category") == category]
        answerable = [row for row in subset if row["answerable"]]
        unsupported = [row for row in subset if not row["answerable"]]
        summaries[category] = {
            "row_count": len(subset),
            "demo_ready_rate": rate(subset, "demo_ready"),
            "answerable_evidence_support_rate": rate(answerable, "evidence_package_supported"),
            "answerable_top1_support_rate": rate(answerable, "top1_supported"),
            "unsupported_empty_selection_rate": sum(1 for row in unsupported if not row["selected_chunk_ids"]) / len(unsupported)
            if unsupported
            else 0.0,
            "failed_ids": [str(row["id"]) for row in subset if not row["demo_ready"]],
        }
    return summaries


def pass_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    repaired_natural_ids = {
        "v68_natural_001",
        "v68_natural_002",
        "v68_natural_003",
        "v68_natural_004",
    }
    repaired_rows = [row for row in rows if str(row["id"]) in repaired_natural_ids]
    checks = {
        "demo_ready_is_one": abs(float(summary["demo_ready_rate"]) - 1.0) < 1e-9,
        "answerable_evidence_support_is_one": abs(
            float(summary["answerable_evidence_support_rate"]) - 1.0
        )
        < 1e-9,
        "answerable_top1_support_is_one": abs(float(summary["answerable_top1_support_rate"]) - 1.0)
        < 1e-9,
        "answer_terms_present_is_one": abs(float(summary["answerable_answer_term_rate"]) - 1.0)
        < 1e-9,
        "unsupported_empty_is_one": abs(float(summary["unsupported_empty_selection_rate"]) - 1.0)
        < 1e-9,
        "repaired_natural_cases_ready": all(row["demo_ready"] for row in repaired_rows),
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    summary = experiment["summary"]
    passed = experiment["pass_summary"]
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Overall passed: `{passed['passed']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Row count | {summary['row_count']} |",
        f"| Demo-ready | {summary['demo_ready_rate']:.3f} |",
        f"| Answerable demo-ready | {summary['answerable_demo_ready_rate']:.3f} |",
        f"| Unsupported demo-ready | {summary['unsupported_demo_ready_rate']:.3f} |",
        f"| Answerable evidence support | {summary['answerable_evidence_support_rate']:.3f} |",
        f"| Answerable top-1 support | {summary['answerable_top1_support_rate']:.3f} |",
        f"| Answer term present | {summary['answerable_answer_term_rate']:.3f} |",
        f"| Unsupported empty selection | {summary['unsupported_empty_selection_rate']:.3f} |",
        f"| Citation clean | {summary['citation_clean_rate']:.3f} |",
        f"| Avg latency sec | {summary['avg_latency_sec']:.2f} |",
        f"| Max latency sec | {summary['max_latency_sec']:.2f} |",
        "",
        "## Pass Checks",
        "",
        "| Check | Passed |",
        "| --- | ---: |",
    ]
    for key, value in passed["checks"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Category Summary",
            "",
            "| Category | Rows | Demo-ready | Evidence support | Top-1 support | Unsupported empty | Failed IDs |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for category, row in experiment["category_summaries"].items():
        lines.append(
            f"| {category} | {row['row_count']} | {row['demo_ready_rate']:.3f} | "
            f"{row['answerable_evidence_support_rate']:.3f} | {row['answerable_top1_support_rate']:.3f} | "
            f"{row['unsupported_empty_selection_rate']:.3f} | {row['failed_ids']} |"
        )
    lines.extend(
        [
            "",
            "## Row Audit",
            "",
            "| ID | Category | Ready | Runtime concepts | Top-1 | Refusal | Answer preview | Reasons |",
            "| --- | --- | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for row in experiment["rows"]:
        top1 = f"{row.get('top1_role') or '-'} {row.get('top1_section') or '-'}"
        if row.get("top1_exercise") is not None:
            top1 += f" ex {row['top1_exercise']}"
        preview = str(row["answer_preview"]).replace("|", "\\|")
        lines.append(
            "| {id} | {category} | {ready} | {concepts} | {top1} | {refusal} | {preview} | {reasons} |".format(
                id=row["id"],
                category=row["audit_category"],
                ready=row["demo_ready"],
                concepts=", ".join(str(item) for item in row["runtime_concepts"]) or "-",
                top1=top1,
                refusal=row["web_refusal_reason"] or "-",
                preview=preview[:220],
                reasons=row["demo_readiness_reasons"] or "-",
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v68 moves from curated demo prompts to natural, compact, and unsupported user-style prompts.",
            "- The repaired router handles generic concept questions, reversed exercise/section wording, and compact `4.6 #2` references.",
            "- Out-of-domain and invalid-target questions still refuse without selected evidence.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit natural user-style final web queries.")
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v68_natural_web_query_audit")
    parser.add_argument("--experiment-id", default="linear_axiom_v68_natural_web_query_audit")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.eval_set)
    outputs = run_audit(
        rows=rows,
        processed_root=args.processed_root,
        index_name=args.index_name,
        metadata_mode=args.metadata_mode,
        alias_dtype=args.alias_dtype,
        top_k=args.top_k,
        selected_k=args.selected_k,
        max_chars_per_candidate=args.max_chars_per_candidate,
    )
    summary = summarize(outputs)
    categories = category_summary(outputs)
    passes = pass_summary(summary, outputs)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "metadata_mode": args.metadata_mode,
        "summary": summary,
        "category_summaries": categories,
        "pass_summary": passes,
        "rows": outputs,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", outputs)
    print(markdown_summary(experiment))
    if not args.allow_fail and not passes["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
