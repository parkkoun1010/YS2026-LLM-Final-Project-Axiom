from __future__ import annotations

import argparse
import json
import re
from collections import Counter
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
from axiom.io import read_jsonl, write_jsonl
from axiom.web_app import DEFAULT_ALIAS_MODE, DEFAULT_SEARCH_INDEX
from axiom.web_top1_audit_experiment import load_rows as load_broad_rows
from axiom.web_user_audit_experiment import DEFAULT_EVAL_SET


SOURCE_GUARDED_ROOT = "axiom/data/processed_caption_table_guard_v0"
TARGET_ROOT = "axiom/data/processed_exercise_anchor_guard_v0"
ROOT_LABEL_BASELINE = "caption_table_guarded"
ROOT_LABEL_REPAIRED = "exercise_anchor_guarded"
SECTION_EXERCISE_HEADER_RE = re.compile(
    r"^Section\s+(?P<section>\d+(?:\.\d+)*)\s+(?P<title>.+?)\s+Exercise\s+"
    r"(?P<exercise>\d+)\.\s+(?P<body>\d{1,2}\.\s+[A-Z][A-Z0-9 ,;:'()/-]{2,100}\s+\d{1,4})$"
)


EXERCISE_HEADER_CASES = [
    {
        "id": "v64_solution_header_3_9_ex3",
        "question": "Find the worked solution in Section 3.9 Exercise 3.",
        "answerable": True,
        "expected_source_roles": ["solution_manual"],
        "expected_section_labels": ["3.9"],
        "expected_exercise_labels": ["3"],
        "expected_answer_terms": ["general solution"],
        "audit_category": "exercise_header_false_chunk",
    },
    {
        "id": "v64_solution_header_4_1_ex4",
        "question": "Find the worked solution in Section 4.1 Exercise 4.",
        "answerable": True,
        "expected_source_roles": ["solution_manual"],
        "expected_section_labels": ["4.1"],
        "expected_exercise_labels": ["4"],
        "expected_answer_terms": ["determinant"],
        "audit_category": "exercise_header_false_chunk",
    },
    {
        "id": "v64_solution_header_9_1_ex9",
        "question": "Find the worked solution in Section 9.1 Exercise 9.",
        "answerable": True,
        "expected_source_roles": ["solution_manual"],
        "expected_section_labels": ["9.1"],
        "expected_exercise_labels": ["9"],
        "expected_answer_terms": ["operations"],
        "audit_category": "exercise_header_false_chunk",
    },
]


def source_chunks_path(root: Path, strategy: str) -> Path:
    return root / f"linear_algebra_{strategy}_v0" / "chunks.jsonl"


def is_solution_exercise_header_chunk(chunk: dict[str, Any]) -> bool:
    if chunk.get("source_role") != "solution_manual" or chunk.get("exercise_label") is None:
        return False
    text = re.sub(r"\s+", " ", str(chunk.get("text", ""))).strip()
    match = SECTION_EXERCISE_HEADER_RE.match(text)
    if not match:
        return False
    return (
        str(chunk.get("section_label")) == match.group("section")
        and str(chunk.get("exercise_label")) == match.group("exercise")
    )


def repair_chunk(chunk: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    copied = dict(chunk)
    if not is_solution_exercise_header_chunk(copied):
        copied.setdefault("exercise_anchor_guard_reasons", [])
        return copied, False

    copied["section_label_raw_exercise_anchor_guard"] = copied.get("section_label")
    copied["section_title_raw_exercise_anchor_guard"] = copied.get("section_title")
    copied["exercise_label_raw_exercise_anchor_guard"] = copied.get("exercise_label")
    copied["metadata_trust_before_exercise_anchor_guard"] = copied.get("metadata_trust")
    copied["section_label"] = None
    copied["section_title"] = None
    copied["exercise_label"] = None
    copied["metadata_trust"] = "suppressed_exercise_header"
    copied["exercise_anchor_guard_reasons"] = ["trailing_dot_section_page_header_as_exercise"]
    return copied, True


def build_repaired_root(
    *,
    source_root: Path,
    target_root: Path,
    strategies: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    target_root.mkdir(parents=True, exist_ok=True)
    for strategy in strategies:
        path = source_chunks_path(source_root, strategy)
        if not path.exists():
            continue
        chunks = read_jsonl(path)
        repaired: list[dict[str, Any]] = []
        target_dir = target_root / f"linear_algebra_{strategy}_v0"
        target_dir.mkdir(parents=True, exist_ok=True)
        for chunk in chunks:
            copied, suppressed = repair_chunk(chunk)
            repaired.append(copied)
            rows.append(
                {
                    "row_type": "exercise_anchor_transform",
                    "strategy": strategy,
                    "chunk_id": copied.get("chunk_id"),
                    "source_role": copied.get("source_role"),
                    "page": copied.get("page"),
                    "section_label_before": chunk.get("section_label"),
                    "section_title_before": chunk.get("section_title"),
                    "exercise_label_before": chunk.get("exercise_label"),
                    "section_label_after": copied.get("section_label"),
                    "section_title_after": copied.get("section_title"),
                    "exercise_label_after": copied.get("exercise_label"),
                    "metadata_trust_before": chunk.get("metadata_trust"),
                    "metadata_trust_after": copied.get("metadata_trust"),
                    "exercise_header_suppressed": suppressed,
                    "exercise_anchor_guard_reasons": copied.get("exercise_anchor_guard_reasons", []),
                    "text_excerpt": re.sub(r"\s+", " ", str(chunk.get("text", ""))).strip()[:500],
                }
            )
        write_jsonl(target_dir / "chunks.jsonl", repaired)
    suppressed = [row for row in rows if row["exercise_header_suppressed"]]
    summary = {
        "transformed_chunk_count": len(rows),
        "exercise_header_suppressed_count": len(suppressed),
        "exercise_header_suppressed_rate": len(suppressed) / len(rows) if rows else 0.0,
        "suppressed_by_strategy": dict(Counter(row["strategy"] for row in suppressed)),
        "suppressed_examples": suppressed[:12],
    }
    return rows, summary


def mark_selected_suppressed_ids(rows: list[dict[str, Any]], suppressed_ids: set[str]) -> list[dict[str, Any]]:
    marked: list[dict[str, Any]] = []
    for row in rows:
        copied = dict(row)
        selected = [str(item) for item in copied.get("selected_chunk_ids", [])]
        copied["selected_exercise_header_suppressed_ids"] = [
            chunk_id for chunk_id in selected if chunk_id in suppressed_ids
        ]
        copied["selected_exercise_header_suppressed_count"] = len(
            copied["selected_exercise_header_suppressed_ids"]
        )
        marked.append(copied)
    return marked


def exercise_header_case_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for root_label in sorted({str(row["root_label"]) for row in rows if row["suite"] == "exercise_header_cases"}):
        subset = [
            row for row in rows if row["suite"] == "exercise_header_cases" and row["root_label"] == root_label
        ]
        summaries.append(
            {
                "root_label": root_label,
                "row_count": len(subset),
                "demo_ready_rate": sum(1 for row in subset if row["demo_ready"]) / len(subset)
                if subset
                else 0.0,
                "top1_support_rate": sum(1 for row in subset if row["top1_supported"]) / len(subset)
                if subset
                else 0.0,
                "selected_suppressed_chunk_count": sum(
                    int(row.get("selected_exercise_header_suppressed_count", 0)) for row in subset
                ),
                "rows_with_suppressed_selection": [
                    str(row["id"]) for row in subset if row.get("selected_exercise_header_suppressed_count", 0)
                ],
                "failed_demo_ids": [str(row["id"]) for row in subset if not row["demo_ready"]],
            }
        )
    return summaries


def suite_passes(summary: dict[str, Any]) -> bool:
    suite = str(summary["suite"])
    if suite in {"broad_web", "demo_web", "exercise_header_cases"}:
        return (
            abs(float(summary["answerable_evidence_support_rate"]) - 1.0) < 1e-9
            and abs(float(summary["answerable_top1_support_rate"]) - 1.0) < 1e-9
            and abs(float(summary["demo_ready_rate"]) - 1.0) < 1e-9
            and not summary["failed_top1_ids"]
        )
    if suite == "contamination_traps":
        return (
            abs(float(summary["demo_ready_rate"]) - 1.0) < 1e-9
            and abs(float(summary["unsupported_empty_selection_rate"]) - 1.0) < 1e-9
            and abs(float(summary["unsupported_expected_refusal_rate"]) - 1.0) < 1e-9
            and not summary["unsupported_with_evidence_ids"]
        )
    return False


def pass_summary(web_summaries: list[dict[str, Any]], header_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    repaired_suite_results = {
        f"{row['suite']}::{row['root_label']}": suite_passes(row)
        for row in web_summaries
        if row["root_label"] == ROOT_LABEL_REPAIRED
    }
    header_result = {
        row["root_label"]: row["selected_suppressed_chunk_count"] == 0
        for row in header_summaries
        if row["root_label"] == ROOT_LABEL_REPAIRED
    }
    return {
        "repaired_suite_results": repaired_suite_results,
        "repaired_header_suppressed_selection_results": header_result,
        "passed": all(repaired_suite_results.values()) and all(header_result.values()),
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Source guarded root: `{experiment['source_guarded_root']}`",
        f"- Exercise-anchor guarded root: `{experiment['target_guarded_root']}`",
        f"- Overall passed: `{experiment['pass_summary']['passed']}`",
        "",
        "## Transform Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for key, value in experiment["transform_summary"].items():
        if isinstance(value, (dict, list)):
            continue
        if isinstance(value, float):
            lines.append(f"| {key} | {value:.3f} |")
        else:
            lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "## Web Regression And Header Audit",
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
            "## Exercise Header Case Selection",
            "",
            "| Root | Rows | Demo-ready | Top-1 support | Selected suppressed chunks | Rows with suppressed selection | Failed demo IDs |",
            "| --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in experiment["exercise_header_case_summaries"]:
        lines.append(
            "| {root_label} | {row_count} | {demo_ready_rate:.3f} | {top1_support_rate:.3f} | "
            "{selected_suppressed_chunk_count} | {rows_with_suppressed_selection} | {failed_demo_ids} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v63 found that section/page headers can become false solution-exercise chunks.",
            "- This experiment suppresses their section/exercise metadata while preserving raw text and raw metadata fields.",
            "- Broad/demo/trap web audits must remain stable on the repaired root, and targeted exercise-header cases should stop selecting the suppressed header chunks.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Integrate exercise-anchor header suppression into a guarded root.")
    parser.add_argument("--source-guarded-root", default=SOURCE_GUARDED_ROOT)
    parser.add_argument("--target-guarded-root", default=TARGET_ROOT)
    parser.add_argument("--strategies", nargs="+", default=["page", "fixed", "section", "solution", "graph_section"])
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v64_exercise_anchor_guarded_root")
    parser.add_argument("--experiment-id", default="linear_axiom_v64_exercise_anchor_guarded_root")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = Path(args.source_guarded_root)
    target_root = Path(args.target_guarded_root)
    transform_rows, transform = build_repaired_root(
        source_root=source_root,
        target_root=target_root,
        strategies=args.strategies,
    )
    suppressed_ids = {str(row["chunk_id"]) for row in transform_rows if row["exercise_header_suppressed"]}

    broad_rows = load_broad_rows(parse_dataset_specs())
    demo_rows = load_demo_rows(Path(DEFAULT_EVAL_SET))
    trap_rows = [dict(row, eval_dataset="v64_contamination_traps") for row in TRAP_ROWS]
    header_rows = [dict(row, eval_dataset="v64_exercise_header_cases") for row in EXERCISE_HEADER_CASES]

    all_web_rows: list[dict[str, Any]] = []
    for root_label, processed_root in (
        (ROOT_LABEL_BASELINE, str(source_root)),
        (ROOT_LABEL_REPAIRED, str(target_root)),
    ):
        for suite, rows in (
            ("broad_web", broad_rows),
            ("demo_web", demo_rows),
            ("contamination_traps", trap_rows),
            ("exercise_header_cases", header_rows),
        ):
            all_web_rows.extend(
                run_web_rows(
                    suite=suite,
                    root_label=root_label,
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
    all_web_rows = mark_selected_suppressed_ids(all_web_rows, suppressed_ids)
    web_summaries = summarize_web(all_web_rows)
    header_summaries = exercise_header_case_summary(all_web_rows)
    passes = pass_summary(web_summaries, header_summaries)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "source_guarded_root": str(source_root),
        "target_guarded_root": str(target_root),
        "index_name": args.index_name,
        "metadata_mode": args.metadata_mode,
        "transform_summary": transform,
        "web_summaries": web_summaries,
        "exercise_header_case_summaries": header_summaries,
        "pass_summary": passes,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", transform_rows + all_web_rows)
    print(markdown_summary(experiment))
    if not args.allow_fail and not passes["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
