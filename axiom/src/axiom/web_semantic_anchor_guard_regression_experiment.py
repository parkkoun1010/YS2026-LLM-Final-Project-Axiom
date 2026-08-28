from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import write_jsonl
from axiom.web_app import semantic_block_matches_text


ANCHOR_TRAPS = [
    {
        "id": "valid_definition_159_anchor",
        "target": {"kind": "definition", "label": "Definition", "number": "159", "marker": "Definition 159"},
        "text": "206 Finite-Dimensional Linear Algebra Definition 159 Let X be a vector space over a field F.",
        "should_match": True,
    },
    {
        "id": "valid_lemma_33_anchor",
        "target": {"kind": "lemma", "label": "Lemma", "number": "33", "marker": "Lemma 33"},
        "text": "We first need the following lemma: Lemma 33.Let V be a vector space over a field F.",
        "should_match": True,
    },
    {
        "id": "valid_corollary_35_anchor",
        "target": {"kind": "corollary", "label": "Corollary", "number": "35", "marker": "Corollary 35"},
        "text": "62 Finite-Dimensional Linear Algebra Corollary 35.Let V be a vector space over a field F.",
        "should_match": True,
    },
    {
        "id": "reject_illustrates_theorem_261_reference",
        "target": {"kind": "theorem", "label": "Theorem", "number": "261", "marker": "Theorem 261"},
        "text": "Find the eigenvalues of G and explain how this Example illustrates Theorem 261.",
        "should_match": False,
    },
    {
        "id": "reject_by_theorem_64_reference",
        "target": {"kind": "theorem", "label": "Theorem", "number": "64", "marker": "Theorem 64"},
        "text": "Also, by Theorem 64, any linear combination of derivative operators is linear.",
        "should_match": False,
    },
    {
        "id": "reject_example_2x1_prose_collision",
        "target": {"kind": "example", "label": "Example", "number": "2", "marker": "Example 2"},
        "text": "We illustrate with the example 2x1 + 4x2 - 2x3 = 4.",
        "should_match": False,
    },
]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_anchor_traps() -> list[dict[str, Any]]:
    rows = []
    for trap in ANCHOR_TRAPS:
        matched = semantic_block_matches_text(trap["target"], trap["text"])
        rows.append(
            {
                "id": trap["id"],
                "target": trap["target"],
                "should_match": trap["should_match"],
                "matched": matched,
                "passed": matched == trap["should_match"],
                "text": trap["text"],
            }
        )
    return rows


def summarize_anchor_traps(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if row["should_match"]]
    traps = [row for row in rows if not row["should_match"]]
    return {
        "row_count": len(rows),
        "valid_anchor_match_rate": sum(1 for row in valid if row["matched"]) / len(valid) if valid else 0.0,
        "reference_trap_rejection_rate": sum(1 for row in traps if not row["matched"]) / len(traps) if traps else 0.0,
        "failed_ids": [row["id"] for row in rows if not row["passed"]],
        "failure_reason_counts": dict(Counter("anchor_trap_failed" for row in rows if not row["passed"])),
    }


def pass_summary(experiment: dict[str, Any]) -> dict[str, Any]:
    anchor = experiment["anchor_trap_summary"]
    v69 = experiment["v69_summary"].get("semantic_block_guarded", {})
    v74 = experiment["v74_summary"]
    checks = {
        "valid_anchor_match_rate_is_one": abs(float(anchor.get("valid_anchor_match_rate", 0.0)) - 1.0) < 1e-9,
        "reference_trap_rejection_rate_is_one": abs(float(anchor.get("reference_trap_rejection_rate", 0.0)) - 1.0)
        < 1e-9,
        "v69_demo_ready_is_one": abs(float(v69.get("demo_ready_rate", 0.0)) - 1.0) < 1e-9,
        "v69_semantic_support_is_one": abs(float(v69.get("answerable_semantic_support_rate", 0.0)) - 1.0)
        < 1e-9,
        "v69_top1_section_is_one": abs(float(v69.get("answerable_top1_section_match_rate", 0.0)) - 1.0)
        < 1e-9,
        "v74_regression_passed": bool(experiment.get("v74_pass_summary", {}).get("passed")),
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- v69 regression: `{experiment['v69_regression_path']}`",
        f"- v74 regression: `{experiment['v74_regression_path']}`",
        f"- Overall passed: `{experiment['pass_summary']['passed']}`",
        "",
        "## Anchor Trap Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for key, value in experiment["anchor_trap_summary"].items():
        if isinstance(value, float):
            lines.append(f"| `{key}` | {value:.3f} |")
        elif key not in {"failed_ids", "failure_reason_counts"}:
            lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Web Regression Summary",
            "",
            "| Check | Value |",
            "| --- | ---: |",
            f"| v69 semantic demo-ready | {experiment['v69_summary']['semantic_block_guarded']['demo_ready_rate']:.3f} |",
            f"| v69 semantic support | {experiment['v69_summary']['semantic_block_guarded']['answerable_semantic_support_rate']:.3f} |",
            f"| v69 top-1 section | {experiment['v69_summary']['semantic_block_guarded']['answerable_top1_section_match_rate']:.3f} |",
            f"| v74 repaired target match | {experiment['v74_summary']['repaired_answerable_target_match_rate']:.3f} |",
            f"| v74 repaired top-1 support | {experiment['v74_summary']['repaired_answerable_top1_support_rate']:.3f} |",
            "",
            "## Pass Checks",
            "",
            "| Check | Passed |",
            "| --- | ---: |",
        ]
    )
    for key, value in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v78 promotes the v77 anchor-context insight into the web semantic evidence matcher.",
            "- The first regression failed because truncated retrieved chunks could reserve a chunk ID before full semantic fallback chunks were scored.",
            "- The fix deduplicates semantic candidates only after positive semantic scoring, so full fallback chunks can repair truncated retrieved evidence.",
            "- v69 and v74 web semantic audits pass again, while explicit reference/prose traps are rejected.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate web semantic anchor guard regressions.")
    parser.add_argument("--v69-regression-path", default="axiom/runs/linear_axiom_v78_anchor_guard_regression_v69/results.json")
    parser.add_argument("--v74-regression-path", default="axiom/runs/linear_axiom_v78_anchor_guard_regression_v74/results.json")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v78_web_semantic_anchor_guard_regression")
    parser.add_argument("--experiment-id", default="linear_axiom_v78_web_semantic_anchor_guard_regression")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    v69 = load_json(Path(args.v69_regression_path))
    v74 = load_json(Path(args.v74_regression_path))
    anchor_rows = evaluate_anchor_traps()
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "v69_regression_path": args.v69_regression_path,
        "v74_regression_path": args.v74_regression_path,
        "anchor_trap_summary": summarize_anchor_traps(anchor_rows),
        "anchor_trap_rows": anchor_rows,
        "v69_summary": v69.get("summary", {}),
        "v69_pass_summary": v69.get("pass_summary", {}),
        "v74_summary": v74.get("summary", {}),
        "v74_pass_summary": v74.get("pass_summary", {}),
    }
    experiment["pass_summary"] = pass_summary(experiment)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", anchor_rows)
    print(markdown_summary(experiment))
    if not experiment["pass_summary"]["passed"] and not args.allow_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
