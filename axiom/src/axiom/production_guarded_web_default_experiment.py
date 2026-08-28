from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.guarded_metadata_suppression_experiment import (
    TRAP_ROWS,
    load_demo_rows,
    parse_dataset_specs,
    run_web_rows,
    summarize_web,
)
from axiom.io import write_jsonl
from axiom.web_app import DEFAULT_ALIAS_MODE, DEFAULT_PROCESSED_ROOT, DEFAULT_SEARCH_INDEX
from axiom.web_top1_audit_experiment import load_rows as load_broad_rows
from axiom.web_user_audit_experiment import DEFAULT_EVAL_SET


EXPECTED_GUARDED_ROOT = "axiom/data/processed_caption_table_guard_v0"
ROOT_LABEL = "production_default"


def script_default_matches(script_path: Path, expected_root: str) -> bool:
    if not script_path.exists():
        return False
    text = script_path.read_text(encoding="utf-8")
    return f"${{PROCESSED_ROOT:-{expected_root}}}" in text


def rate_is_one(value: Any) -> bool:
    return abs(float(value) - 1.0) < 1e-9


def contract_summary(*, expected_root: str, project_root: Path, processed_root: str) -> dict[str, Any]:
    script_path = project_root / "axiom/scripts/run_web_app.sh"
    return {
        "expected_guarded_root": expected_root,
        "web_app_default_processed_root": str(DEFAULT_PROCESSED_ROOT),
        "run_web_app_script": str(script_path),
        "run_web_app_script_default_matches_guarded": script_default_matches(script_path, expected_root),
        "experiment_processed_root": processed_root,
        "web_app_default_matches_guarded": str(DEFAULT_PROCESSED_ROOT) == expected_root,
        "experiment_uses_guarded_default": processed_root == expected_root,
    }


def suite_passes(summary: dict[str, Any]) -> bool:
    suite = str(summary["suite"])
    if suite in {"broad_web", "demo_web"}:
        return (
            rate_is_one(summary["answerable_evidence_support_rate"])
            and rate_is_one(summary["answerable_top1_support_rate"])
            and rate_is_one(summary["demo_ready_rate"])
            and rate_is_one(summary["unsupported_empty_selection_rate"])
            and rate_is_one(summary["unsupported_expected_refusal_rate"])
            and not summary["failed_top1_ids"]
            and not summary["unsupported_with_evidence_ids"]
        )
    if suite == "contamination_traps":
        return (
            rate_is_one(summary["demo_ready_rate"])
            and rate_is_one(summary["unsupported_empty_selection_rate"])
            and rate_is_one(summary["unsupported_expected_refusal_rate"])
            and not summary["unsupported_with_evidence_ids"]
        )
    return False


def pass_summary(contract: dict[str, Any], web_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    suite_results = {f"{row['suite']}::{row['root_label']}": suite_passes(row) for row in web_summaries}
    contract_results = {
        "web_app_default_matches_guarded": bool(contract["web_app_default_matches_guarded"]),
        "run_web_app_script_default_matches_guarded": bool(
            contract["run_web_app_script_default_matches_guarded"]
        ),
        "experiment_uses_guarded_default": bool(contract["experiment_uses_guarded_default"]),
    }
    return {
        "contract_results": contract_results,
        "suite_results": suite_results,
        "passed": all(contract_results.values()) and all(suite_results.values()),
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    contract = experiment["production_contract"]
    passed = experiment["pass_summary"]
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Expected guarded root: `{contract['expected_guarded_root']}`",
        f"- Web app default root: `{contract['web_app_default_processed_root']}`",
        f"- Experiment root: `{contract['experiment_processed_root']}`",
        f"- Overall passed: `{passed['passed']}`",
        "",
        "## Production Default Contract",
        "",
        "| Check | Passed |",
        "| --- | ---: |",
    ]
    for key, value in passed["contract_results"].items():
        lines.append(f"| `{key}` | {value} |")

    lines.extend(
        [
            "",
            "## Web Regression And Trap Audit",
            "",
            "| Suite | Root | Rows | Evidence support | Top-1 support | Demo-ready | Unsupported empty | Expected refusal | Avg sec | Failed top-1 | Unsupported with evidence |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in experiment["web_summaries"]:
        lines.append(
            "| {suite} | {root_label} | {row_count} | {answerable_evidence_support_rate:.3f} | "
            "{answerable_top1_support_rate:.3f} | {demo_ready_rate:.3f} | "
            "{unsupported_empty_selection_rate:.3f} | {unsupported_expected_refusal_rate:.3f} | "
            "{avg_latency_sec:.2f} | {failed_top1_ids} | {unsupported_with_evidence_ids} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The guarded caption/table metadata root is now the default web runtime root.",
            "- Broad and demo web audits are rerun against that production default rather than a temporary experiment root.",
            "- Contaminated explicit-section traps must refuse without selecting false evidence.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate guarded metadata as the production web default.")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--processed-root", default=None)
    parser.add_argument("--expected-guarded-root", default=EXPECTED_GUARDED_ROOT)
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v59_production_guarded_web_default")
    parser.add_argument("--experiment-id", default="linear_axiom_v59_production_guarded_web_default")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = args.processed_root or str(DEFAULT_PROCESSED_ROOT)
    project_root = Path(args.project_root)

    broad_rows = load_broad_rows(parse_dataset_specs())
    demo_rows = load_demo_rows(Path(DEFAULT_EVAL_SET))
    trap_rows = [dict(row, eval_dataset="v59_contamination_traps") for row in TRAP_ROWS]

    all_web_rows: list[dict[str, Any]] = []
    for suite, rows in (
        ("broad_web", broad_rows),
        ("demo_web", demo_rows),
        ("contamination_traps", trap_rows),
    ):
        all_web_rows.extend(
            run_web_rows(
                suite=suite,
                root_label=ROOT_LABEL,
                rows=rows,
                processed_root=processed_root,
                index_name=args.index_name,
                metadata_mode=args.metadata_mode,
                alias_dtype=args.alias_dtype,
                top_k=args.top_k,
                selected_k=args.selected_k,
                max_chars_per_candidate=args.max_chars_per_candidate,
            )
        )

    web_summaries = summarize_web(all_web_rows)
    contract = contract_summary(
        expected_root=args.expected_guarded_root,
        project_root=project_root,
        processed_root=processed_root,
    )
    passes = pass_summary(contract, web_summaries)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "index_name": args.index_name,
        "metadata_mode": args.metadata_mode,
        "production_contract": contract,
        "web_summaries": web_summaries,
        "pass_summary": passes,
    }

    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_web_rows)
    print(markdown_summary(experiment))
    if not args.allow_fail and not passes["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
