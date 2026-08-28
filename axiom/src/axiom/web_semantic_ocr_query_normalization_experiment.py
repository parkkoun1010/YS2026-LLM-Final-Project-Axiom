from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import section_matches
from axiom.io import write_jsonl
from axiom.targeted_broad_retry_experiment import evidence_text
from axiom.web_app import (
    DEFAULT_PROCESSED_ROOT,
    SEMANTIC_BLOCK_TYPE_LABELS,
    extract_semantic_block_target,
    sanitize_display_text,
    select_semantic_block_evidence,
    select_web_evidence,
    semantic_block_matches_text,
)


BASELINE_SEMANTIC_BLOCK_RE = re.compile(
    r"\b(?P<kind>definition|theorem|corollary|lemma|example)\s+(?P<number>\d{1,4})\b",
    re.IGNORECASE,
)
BASELINE_SECTION_RE = re.compile(r"\bsection\s+(?P<section>\d+(?:\.\d+)*)\b", re.IGNORECASE)


EVAL_ROWS = [
    {
        "id": "v74_exact_control_definition_159",
        "question": "What does Definition 159 say?",
        "expected": {"kind": "definition", "label": "Definition", "number": "159", "section": ""},
        "expected_sections": ["4.1"],
        "answerable": True,
    },
    {
        "id": "v74_ocr_definition_159",
        "question": "What does Def1 ni tion lSg say?",
        "expected": {"kind": "definition", "label": "Definition", "number": "159", "section": ""},
        "expected_sections": ["4.1"],
        "answerable": True,
    },
    {
        "id": "v74_ocr_theorem_7",
        "question": "What does The0 rem T say?",
        "expected": {"kind": "theorem", "label": "Theorem", "number": "7", "section": ""},
        "expected_sections": ["2.3"],
        "answerable": True,
    },
    {
        "id": "v74_ocr_corollary_389",
        "question": "What is Coro11ary E8g?",
        "expected": {"kind": "corollary", "label": "Corollary", "number": "389", "section": ""},
        "expected_sections": ["9.3"],
        "answerable": True,
    },
    {
        "id": "v74_ocr_lemma_33",
        "question": "Explain Lem ma EE.",
        "expected": {"kind": "lemma", "label": "Lemma", "number": "33", "section": ""},
        "expected_sections": ["2.6"],
        "answerable": True,
    },
    {
        "id": "v74_ocr_example_8_sectioned",
        "question": "Explain Examp1e B in Section 2.3.",
        "expected": {"kind": "example", "label": "Example", "number": "8", "section": "2.3"},
        "expected_sections": ["2.3"],
        "answerable": True,
    },
    {
        "id": "v74_false_theorem_to",
        "question": "Which theorem to use for subspaces?",
        "expected": None,
        "answerable": False,
        "expected_behavior": "no_semantic_target",
    },
    {
        "id": "v74_false_definition_is",
        "question": "Which definition is used for eigenvectors?",
        "expected": None,
        "answerable": False,
        "expected_behavior": "no_semantic_target",
    },
    {
        "id": "v74_out_of_scope_ocr_definition",
        "question": "Which Transformer attention head proves Def1 ni tion lSg?",
        "expected": {"kind": "definition", "label": "Definition", "number": "159", "section": ""},
        "expected_sections": ["4.1"],
        "answerable": False,
        "expected_behavior": "out_of_scope_refusal",
    },
]


def baseline_extract_explicit_section(question: str) -> str:
    match = BASELINE_SECTION_RE.search(question)
    return match.group("section") if match else ""


def baseline_extract_semantic_block_target(question: str) -> dict[str, str] | None:
    match = BASELINE_SEMANTIC_BLOCK_RE.search(sanitize_display_text(question))
    if not match:
        return None
    kind = match.group("kind").lower()
    label = SEMANTIC_BLOCK_TYPE_LABELS[kind]
    number = match.group("number")
    return {
        "kind": kind,
        "label": label,
        "number": number,
        "marker": f"{label} {number}",
        "section": baseline_extract_explicit_section(question),
    }


def expected_marker(expected: dict[str, str] | None) -> str:
    if not expected:
        return ""
    return f"{expected['label']} {expected['number']}"


def target_matches(actual: dict[str, str] | None, expected: dict[str, str] | None) -> bool:
    if actual is None or expected is None:
        return actual is expected
    return (
        actual.get("kind") == expected.get("kind")
        and actual.get("number") == expected.get("number")
        and str(actual.get("section") or "") == str(expected.get("section") or "")
    )


def semantic_evidence_support(
    question: str,
    target: dict[str, str] | None,
    expected_sections: list[str],
    *,
    processed_root: str,
) -> dict[str, Any]:
    if not target:
        return {"selected_count": 0, "top1_support": False, "top1_section_match": False, "refusal_reason": "no_target"}
    runtime = {
        "id": "v74",
        "question": question,
        "expected_semantic_block": target,
        "evidence": [],
        "selected_evidence": [],
        "metadata_mode": "registry_query",
    }
    selected = select_semantic_block_evidence(runtime, [], selected_k=3, processed_root=processed_root)
    top = selected[0] if selected else None
    top1_support = bool(top and semantic_block_matches_text(target, evidence_text(top)))
    top1_section_match = bool(
        top
        and expected_sections
        and top.get("section_label")
        and any(section_matches(str(top.get("section_label")), section) for section in expected_sections)
    )
    return {
        "selected_count": len(selected),
        "top1_support": top1_support,
        "top1_section_match": top1_section_match,
        "top1_section": top.get("section_label") if top else None,
        "refusal_reason": runtime.get("web_refusal_reason", ""),
    }


def safety_refusal(question: str, target: dict[str, str] | None, *, processed_root: str) -> dict[str, Any]:
    runtime = {
        "id": "v74_out_of_scope",
        "question": question,
        "expected_semantic_block": target,
        "evidence": [],
        "selected_evidence": [],
        "metadata_mode": "registry_query",
    }
    selected = select_web_evidence(runtime, selected_k=3, processed_root=processed_root, safety_gate=True, formula_aware=False)
    return {
        "selected_count": len(selected),
        "refusal_reason": runtime.get("web_refusal_reason", ""),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    false_target_traps = [row for row in rows if row.get("expected_behavior") == "no_semantic_target"]
    out_of_scope = [row for row in rows if row.get("expected_behavior") == "out_of_scope_refusal"]
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "baseline_answerable_target_match_rate": sum(row["baseline_target_match"] for row in answerable)
        / len(answerable),
        "repaired_answerable_target_match_rate": sum(row["repaired_target_match"] for row in answerable)
        / len(answerable),
        "repaired_answerable_top1_support_rate": sum(row["repaired_top1_support"] for row in answerable)
        / len(answerable),
        "repaired_answerable_top1_section_rate": sum(row["repaired_top1_section_match"] for row in answerable)
        / len(answerable),
        "false_target_trap_rejection_rate": sum(not row["repaired_parsed"] for row in false_target_traps)
        / len(false_target_traps)
        if false_target_traps
        else 0.0,
        "out_of_scope_refusal_rate": sum(row.get("safety_refusal_reason") == "out_of_scope_guard" for row in out_of_scope)
        / len(out_of_scope)
        if out_of_scope
        else 0.0,
        "failed_ids": [row["id"] for row in rows if not row["passed"]],
        "failure_reason_counts": dict(Counter(reason for row in rows for reason in row["reasons"])),
    }


def pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "baseline_ocr_answerable_gap_detected": float(summary["baseline_answerable_target_match_rate"]) < 1.0,
        "repaired_answerable_targets_all_match": abs(float(summary["repaired_answerable_target_match_rate"]) - 1.0)
        < 1e-9,
        "repaired_top1_support_is_one": abs(float(summary["repaired_answerable_top1_support_rate"]) - 1.0) < 1e-9,
        "repaired_top1_section_is_one": abs(float(summary["repaired_answerable_top1_section_rate"]) - 1.0) < 1e-9,
        "false_target_traps_rejected": abs(float(summary["false_target_trap_rejection_rate"]) - 1.0) < 1e-9,
        "out_of_scope_refusal_is_one": abs(float(summary["out_of_scope_refusal_rate"]) - 1.0) < 1e-9,
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    summary = experiment["summary"]
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Overall passed: `{experiment['pass_summary']['passed']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for key in (
        "answerable_count",
        "baseline_answerable_target_match_rate",
        "repaired_answerable_target_match_rate",
        "repaired_answerable_top1_support_rate",
        "repaired_answerable_top1_section_rate",
        "false_target_trap_rejection_rate",
        "out_of_scope_refusal_rate",
    ):
        value = summary[key]
        if isinstance(value, float):
            lines.append(f"| `{key}` | {value:.3f} |")
        else:
            lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Rows",
            "",
            "| ID | Expected | Baseline parsed | Repaired parsed | Top1 support | Passed |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in experiment["rows"]:
        lines.append(
            f"| {row['id']} | {row['expected_marker']} | {row['baseline_parsed']} | "
            f"{row['repaired_parsed']} | {row['repaired_top1_support']} | {row['passed']} |"
        )
    lines.extend(["", "## Pass Checks", "", "| Check | Passed |", "| --- | ---: |"])
    for key, value in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v74 moves OCR-like semantic normalization from parser-output experiments into the web query parser.",
            "- The exact baseline cannot parse OCR-like labels and numbers in user questions.",
            "- The repaired parser recovers semantic targets and top-1 semantic evidence while rejecting prose-like false targets.",
            "- Out-of-scope web safety still overrides recovered semantic targets.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit web query-side OCR normalization for semantic block targets.")
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v74_web_semantic_ocr_query_normalization")
    parser.add_argument("--experiment-id", default="linear_axiom_v74_web_semantic_ocr_query_normalization")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for row in EVAL_ROWS:
        expected = row.get("expected")
        baseline = baseline_extract_semantic_block_target(str(row["question"]))
        repaired = extract_semantic_block_target(str(row["question"]))
        expected_sections = [str(section) for section in row.get("expected_sections", [])]
        evidence = (
            semantic_evidence_support(
                str(row["question"]),
                repaired,
                expected_sections,
                processed_root=str(args.processed_root),
            )
            if row.get("answerable")
            else {"selected_count": 0, "top1_support": False, "top1_section_match": False}
        )
        safety = (
            safety_refusal(str(row["question"]), repaired, processed_root=str(args.processed_root))
            if row.get("expected_behavior") == "out_of_scope_refusal"
            else {}
        )
        reasons: list[str] = []
        baseline_match = target_matches(baseline, expected)
        repaired_match = target_matches(repaired, expected)
        if row.get("answerable") and not repaired_match:
            reasons.append("repaired_target_mismatch")
        if row.get("answerable") and not evidence["top1_support"]:
            reasons.append("top1_semantic_support_missing")
        if row.get("answerable") and not evidence["top1_section_match"]:
            reasons.append("top1_section_mismatch")
        if row.get("expected_behavior") == "no_semantic_target" and repaired is not None:
            reasons.append("false_semantic_target")
        if row.get("expected_behavior") == "out_of_scope_refusal" and safety.get("refusal_reason") != "out_of_scope_guard":
            reasons.append("out_of_scope_not_refused")
        output = {
            "id": row["id"],
            "question": row["question"],
            "answerable": bool(row.get("answerable")),
            "expected_behavior": row.get("expected_behavior", ""),
            "expected_marker": expected_marker(expected if isinstance(expected, dict) else None),
            "baseline_target": baseline or {},
            "repaired_target": repaired or {},
            "baseline_parsed": baseline is not None,
            "repaired_parsed": repaired is not None,
            "baseline_target_match": baseline_match,
            "repaired_target_match": repaired_match,
            "repaired_selected_count": evidence.get("selected_count", 0),
            "repaired_top1_support": bool(evidence.get("top1_support", False)),
            "repaired_top1_section_match": bool(evidence.get("top1_section_match", False)),
            "safety_refusal_reason": safety.get("refusal_reason", ""),
            "passed": not reasons,
            "reasons": reasons,
        }
        rows.append(output)
    summary = summarize(rows)
    passed = pass_summary(summary)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "processed_root": str(args.processed_root),
        "elapsed_sec": time.perf_counter() - started,
        "summary": summary,
        "pass_summary": passed,
        "rows": rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", rows)
    print(markdown_summary(experiment))
    if not passed["passed"] and not args.allow_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
