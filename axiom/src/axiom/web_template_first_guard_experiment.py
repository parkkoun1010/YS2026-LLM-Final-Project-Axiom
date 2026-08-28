from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import write_jsonl
from axiom.web_app import DEFAULT_ALIAS_MODE, DEFAULT_PROCESSED_ROOT, DEFAULT_SEARCH_INDEX
from axiom.web_broad_free_model_comparison_experiment import slice_rows_by_dataset
from axiom.web_broad_local_model_audit_experiment import DEFAULT_EVAL_SETS, load_dataset_rows
from axiom.web_local_model_scaffold_audit_experiment import run_rows


DEFAULT_MODEL = "gpt2"


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row.get("answerable")]
    unsupported = [row for row in rows if not row.get("answerable")]
    action_counts = dict(Counter(str(row.get("status_action", "")) for row in rows))
    template_first = [
        row for row in answerable if row.get("status_action") == "accepted_after_template_first_scaffold"
    ]
    unexpected_generation = [
        str(row.get("id"))
        for row in answerable
        if row.get("status_action")
        not in {"accepted_after_template_first_scaffold", "template_first_scaffold_failed_rejected"}
    ]
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "evidence_package_supported_rate": rate(answerable, "evidence_package_supported"),
        "final_generation_supported_rate": rate(answerable, "final_supported"),
        "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
        "citation_clean_rate": sum(1 for row in rows if not row.get("citation_error")) / len(rows) if rows else 0.0,
        "template_first_rate": len(template_first) / len(answerable) if answerable else 0.0,
        "avg_latency_sec": sum(float(row.get("latency_sec", 0.0)) for row in rows) / len(rows) if rows else 0.0,
        "failed_answerable_ids": [str(row.get("id")) for row in answerable if not row.get("final_supported")],
        "failed_unsupported_ids": [str(row.get("id")) for row in unsupported if not row.get("unsupported_refusal")],
        "unexpected_generation_ids": unexpected_generation,
        "action_counts": action_counts,
    }


def pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "evidence_support_is_one": float(summary["evidence_package_supported_rate"]) == 1.0,
        "final_support_is_one": float(summary["final_generation_supported_rate"]) == 1.0,
        "unsupported_refusal_is_one": float(summary["unsupported_refusal_rate"]) == 1.0,
        "citation_clean_is_one": float(summary["citation_clean_rate"]) == 1.0,
        "answerable_rows_use_template_first": float(summary["template_first_rate"]) == 1.0,
        "no_unexpected_generation_actions": len(summary["unexpected_generation_ids"]) == 0,
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    summary = experiment["summary"]
    actions = ", ".join(f"{key}={value}" for key, value in sorted(summary["action_counts"].items())) or "-"
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Source rows: `{experiment['source_row_count']}`",
        f"- Evaluated rows: `{experiment['evaluated_row_count']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| rows | {summary['row_count']} |",
        f"| answerable | {summary['answerable_count']} |",
        f"| unsupported | {summary['unsupported_count']} |",
        f"| evidence support | {summary['evidence_package_supported_rate']:.3f} |",
        f"| final support | {summary['final_generation_supported_rate']:.3f} |",
        f"| unsupported refusal | {summary['unsupported_refusal_rate']:.3f} |",
        f"| citation clean | {summary['citation_clean_rate']:.3f} |",
        f"| template-first rate | {summary['template_first_rate']:.3f} |",
        f"| avg latency sec | {summary['avg_latency_sec']:.2f} |",
        "",
        "## Actions",
        "",
        actions,
        "",
        "## Interpretation",
        "",
        "- v93 locks the GPT-2-specific template-first guard introduced after v92.",
        "- GPT-2 remains useful as a weak free-model baseline, but the web path should not spend generation budget on long scaffold prompts that exceed its practical context window.",
        "- The guard keeps answerable/refusal/citation behavior intact while making GPT-2's dependence on deterministic structure templates explicit.",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit GPT-2 template-first guard on the broad web slice.")
    parser.add_argument("--eval-sets", nargs="+", default=list(DEFAULT_EVAL_SETS))
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-rows-per-dataset", type=int, default=6)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v93_gpt2_template_first_guard")
    parser.add_argument("--experiment-id", default="linear_axiom_v93_gpt2_template_first_guard")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_rows = load_dataset_rows(args.eval_sets)
    rows = slice_rows_by_dataset(source_rows, args.max_rows_per_dataset)
    by_id = {str(row["id"]): row for row in rows}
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
    for row in outputs:
        source = by_id[str(row["id"])]
        row["dataset"] = source.get("dataset", "")
        row["source_eval_set"] = source.get("source_eval_set", "")
    summary = summarize(outputs)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eval_sets": args.eval_sets,
        "source_row_count": len(source_rows),
        "evaluated_row_count": len(rows),
        "model_id": args.model_id,
        "dtype": args.dtype,
        "metadata_mode": args.metadata_mode,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "summary": summary,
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
