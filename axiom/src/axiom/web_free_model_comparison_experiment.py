from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl, write_jsonl
from axiom.web_app import DEFAULT_ALIAS_MODE, DEFAULT_PROCESSED_ROOT, DEFAULT_SEARCH_INDEX
from axiom.web_local_model_scaffold_audit_experiment import (
    DEFAULT_EVAL_SET,
    pass_summary,
    run_rows,
    summarize,
)


DEFAULT_MODELS = (
    "gpt2",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
)


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def summarize_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize(rows)
    summary["action_counts"] = dict(Counter(str(row.get("status_action", "")) for row in rows))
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


def overall_pass(model_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    for model_id, summary in model_summaries.items():
        model_pass = pass_summary(summary)["passed"]
        checks[f"{model_id}:web_path_passed"] = bool(model_pass)
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Models: `{', '.join(experiment['models'])}`",
        f"- Metadata mode: `{experiment['metadata_mode']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        "",
        "## Model Summary",
        "",
        "| Model | Evidence | Final | Unsupported refusal | Citation clean | Repair/template | Avg latency | Actions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for model_id in experiment["models"]:
        summary = experiment["model_summaries"][model_id]
        actions = ", ".join(f"{key}={value}" for key, value in sorted(summary["action_counts"].items()))
        lines.append(
            "| {model} | {evidence:.3f} | {final:.3f} | {refusal:.3f} | {citation:.3f} | {repair:.3f} | {latency:.2f}s | {actions} |".format(
                model=model_id,
                evidence=summary["evidence_package_supported_rate"],
                final=summary["final_generation_supported_rate"],
                refusal=summary["unsupported_refusal_rate"],
                citation=summary["citation_clean_rate"],
                repair=summary["repair_or_template_rate"],
                latency=summary["avg_latency_sec"],
                actions=actions,
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v88 checks that the user-facing web path is not tied to a single free/open-weight generator.",
            "- The main comparison is not only final support; action counts show how often the structured scaffold had to repair or replace model output.",
            "- The retrieval and metadata path is fixed across models, so differences mainly reflect generator behavior under the same evidence package.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare free/open-weight generators through the scaffolded web path.")
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v88_web_free_model_comparison")
    parser.add_argument("--experiment-id", default="linear_axiom_v88_web_free_model_comparison")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.eval_set)
    all_rows: list[dict[str, Any]] = []
    model_summaries: dict[str, dict[str, Any]] = {}
    for model_id in args.models:
        model_rows = run_rows(
            rows=rows,
            model_id=model_id,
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
        for row in model_rows:
            row["model_slug"] = model_slug(model_id)
        all_rows.extend(model_rows)
        model_summaries[model_id] = summarize_model(model_rows)

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eval_set": args.eval_set,
        "models": list(args.models),
        "dtype": args.dtype,
        "metadata_mode": args.metadata_mode,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "model_summaries": model_summaries,
        "pass_summary": overall_pass(model_summaries),
        "rows": all_rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    print(markdown_summary(experiment))
    if not args.allow_fail and not experiment["pass_summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
