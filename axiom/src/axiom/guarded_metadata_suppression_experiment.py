from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.caption_table_structure_benchmark_experiment import (
    DEFAULT_STRATEGIES,
    figure_or_table_content,
    suspicious_reasons,
    summarize_strategy,
)
from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import evidence_package_verdict
from axiom.targeted_broad_retry_experiment import strict_citation_error
from axiom.web_app import DEFAULT_ALIAS_MODE, extractive_answer, get_retriever, runtime_row_for_question, select_web_evidence
from axiom.web_top1_audit_experiment import DEFAULT_DATASET_SPECS, load_rows as load_broad_rows
from axiom.web_user_audit_experiment import DEFAULT_EVAL_SET, demo_readiness, selected_formula_hits, top1_supported


TRAP_ROWS = [
    {
        "id": "v58_trap_solution_section_19156_ex6",
        "question": "Find the worked solution in Section 1.9156 Exercise 6.",
        "answerable": False,
        "expected_refusal_reason": "invalid_section_target",
        "audit_category": "contaminated_solution_section",
    },
    {
        "id": "v58_trap_solution_section_92828_ex1",
        "question": "Find the worked solution in Section 9.2828 Exercise 1.",
        "answerable": False,
        "expected_refusal_reason": "invalid_section_target",
        "audit_category": "contaminated_solution_section",
    },
    {
        "id": "v58_trap_numeric_section_10000_ex2",
        "question": "Find the answer in Section 1.0000 Exercise 2.",
        "answerable": False,
        "expected_refusal_reason": "invalid_section_target",
        "audit_category": "numeric_section_label",
    },
]


def source_chunks_path(root: Path, strategy: str) -> Path:
    return root / f"linear_algebra_{strategy}_v0" / "chunks.jsonl"


def guarded_chunk(chunk: dict[str, Any], duplicate_index: int, duplicate_count: int) -> tuple[dict[str, Any], list[str]]:
    copied = dict(chunk)
    reasons = suspicious_reasons(copied)
    if reasons:
        copied["section_label_raw"] = copied.get("section_label")
        copied["section_title_raw"] = copied.get("section_title")
        if copied.get("exercise_label") is not None:
            copied["exercise_label_raw"] = copied.get("exercise_label")
        copied["section_label"] = None
        copied["section_title"] = None
        copied["exercise_label"] = None
        copied["metadata_trust"] = "suppressed_caption_table"
        copied["metadata_suppressed_reasons"] = reasons
    else:
        copied["metadata_trust"] = "trusted"
        copied["metadata_suppressed_reasons"] = []

    if duplicate_count > 1:
        original_id = str(copied.get("chunk_id"))
        copied["chunk_id_raw"] = original_id
        copied["chunk_id"] = f"{original_id}:guarded{duplicate_index}"
        copied["duplicate_id_repaired"] = True
    else:
        copied["duplicate_id_repaired"] = False
    return copied, reasons


def build_guarded_strategy(chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    id_counts = Counter(str(chunk.get("chunk_id")) for chunk in chunks)
    seen: Counter[str] = Counter()
    guarded: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for chunk in chunks:
        original_id = str(chunk.get("chunk_id"))
        seen[original_id] += 1
        copied, reasons = guarded_chunk(chunk, seen[original_id], id_counts[original_id])
        guarded.append(copied)
        rows.append(
            {
                "row_type": "metadata_transform",
                "chunk_id": copied.get("chunk_id"),
                "chunk_id_raw": copied.get("chunk_id_raw", original_id),
                "source_role": copied.get("source_role"),
                "page": copied.get("page"),
                "section_label_before": chunk.get("section_label"),
                "section_title_before": chunk.get("section_title"),
                "exercise_label_before": chunk.get("exercise_label"),
                "section_label_after": copied.get("section_label"),
                "section_title_after": copied.get("section_title"),
                "exercise_label_after": copied.get("exercise_label"),
                "metadata_suppressed": bool(reasons),
                "metadata_suppressed_reasons": reasons,
                "duplicate_id_repaired": copied.get("duplicate_id_repaired", False),
                "figure_or_table_content": figure_or_table_content(str(chunk.get("text", "")))
                or figure_or_table_content(str(chunk.get("section_title", ""))),
            }
        )
    return guarded, rows


def build_guarded_processed_root(
    *,
    source_root: Path,
    guarded_root: Path,
    strategies: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    all_rows: list[dict[str, Any]] = []
    before_summaries: list[dict[str, Any]] = []
    after_summaries: list[dict[str, Any]] = []
    guarded_root.mkdir(parents=True, exist_ok=True)
    for strategy in strategies:
        path = source_chunks_path(source_root, strategy)
        if not path.exists():
            continue
        chunks = read_jsonl(path)
        before_summary, _ = summarize_strategy(strategy, chunks)
        guarded, rows = build_guarded_strategy(chunks)
        after_summary, _ = summarize_strategy(strategy, guarded)
        before_summaries.append(before_summary)
        after_summaries.append(after_summary)
        all_rows.extend({"strategy": strategy, **row} for row in rows)
        target_dir = guarded_root / f"linear_algebra_{strategy}_v0"
        target_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(target_dir / "chunks.jsonl", guarded)
    return before_summaries, after_summaries, all_rows


def load_demo_rows(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def top1_location_status(row: dict[str, Any], selected: list[dict[str, Any]]) -> dict[str, bool]:
    from axiom.web_user_audit_experiment import top1_location_status as status

    return status(row, selected)


def run_web_rows(
    *,
    suite: str,
    root_label: str,
    rows: list[dict[str, Any]],
    processed_root: str,
    index_name: str,
    metadata_mode: str,
    alias_dtype: str,
    top_k: int,
    selected_k: int,
    max_chars_per_candidate: int,
) -> list[dict[str, Any]]:
    retriever = get_retriever(processed_root, index_name)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        started = time.perf_counter()
        question = str(row.get("question", ""))
        retrieved = retriever.search(question, top_k=top_k, max_chars=max_chars_per_candidate)
        runtime = runtime_row_for_question(
            question,
            metadata_mode,
            retrieved,
            processed_root=processed_root,
            alias_dtype=alias_dtype,
        )
        selected = select_web_evidence(
            runtime,
            selected_k=selected_k,
            processed_root=processed_root,
            safety_gate=True,
            formula_aware=True,
        )
        answer = extractive_answer(question, runtime, selected)
        package_supported, package_missing = evidence_package_verdict(row, selected)
        top1_ok, top1_missing = top1_supported(row, selected)
        citation_error = strict_citation_error(answer, selected)
        ready, readiness_reasons = demo_readiness(
            row=row,
            selected=selected,
            answer=answer,
            package_supported=package_supported,
            package_missing=package_missing,
            top1_ok=top1_ok,
            top1_missing=top1_missing,
            citation_error=citation_error,
            runtime=runtime,
        )
        elapsed = time.perf_counter() - started
        outputs.append(
            {
                "row_type": "web_eval",
                "suite": suite,
                "root_label": root_label,
                "id": row.get("id"),
                "eval_dataset": row.get("eval_dataset", suite),
                "audit_category": row.get("audit_category", ""),
                "answerable": bool(row.get("answerable", True)),
                "expected_refusal_reason": row.get("expected_refusal_reason", ""),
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
                "formula_hits": selected_formula_hits(selected),
                "evidence_package_supported": package_supported,
                "evidence_package_missing": package_missing,
                "top1_supported": top1_ok,
                "top1_missing": top1_missing,
                **top1_location_status(row, selected),
                "answer_preview": " ".join(answer.split())[:700],
                "demo_ready": ready,
                "demo_readiness_reasons": readiness_reasons,
                "citation_error": citation_error,
                "latency_sec": elapsed,
            }
        )
    return outputs


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def summarize_web(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    keys = sorted({(row["suite"], row["root_label"]) for row in rows})
    for suite, root_label in keys:
        subset = [row for row in rows if row["suite"] == suite and row["root_label"] == root_label]
        answerable = [row for row in subset if row["answerable"]]
        unsupported = [row for row in subset if not row["answerable"]]
        latencies = [float(row["latency_sec"]) for row in subset]
        summaries.append(
            {
                "suite": suite,
                "root_label": root_label,
                "row_count": len(subset),
                "answerable_count": len(answerable),
                "unsupported_count": len(unsupported),
                "answerable_evidence_support_rate": rate(answerable, "evidence_package_supported"),
                "answerable_top1_support_rate": rate(answerable, "top1_supported"),
                "demo_ready_rate": rate(subset, "demo_ready"),
                "answerable_demo_ready_rate": rate(answerable, "demo_ready"),
                "unsupported_empty_selection_rate": sum(1 for row in unsupported if not row["selected_chunk_ids"])
                / len(unsupported)
                if unsupported
                else 0.0,
                "unsupported_expected_refusal_rate": sum(
                    1
                    for row in unsupported
                    if str(row.get("web_refusal_reason", "")) == str(row.get("expected_refusal_reason", ""))
                    or not row.get("expected_refusal_reason")
                )
                / len(unsupported)
                if unsupported
                else 0.0,
                "citation_clean_rate": sum(1 for row in subset if not row["citation_error"]) / len(subset)
                if subset
                else 0.0,
                "avg_latency_sec": statistics.mean(latencies) if latencies else 0.0,
                "failed_answerable_ids": [str(row["id"]) for row in answerable if not row["evidence_package_supported"]],
                "failed_top1_ids": [str(row["id"]) for row in answerable if not row["top1_supported"]],
                "unsupported_with_evidence_ids": [str(row["id"]) for row in unsupported if row["selected_chunk_ids"]],
                "unexpected_refusal_ids": [
                    str(row["id"])
                    for row in unsupported
                    if row.get("expected_refusal_reason")
                    and str(row.get("web_refusal_reason", "")) != str(row.get("expected_refusal_reason", ""))
                ],
            }
        )
    return summaries


def transform_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    suppressed = [row for row in rows if row["metadata_suppressed"]]
    duplicate_repaired = [row for row in rows if row["duplicate_id_repaired"]]
    return {
        "transformed_chunk_count": len(rows),
        "metadata_suppressed_count": len(suppressed),
        "metadata_suppressed_rate": len(suppressed) / len(rows) if rows else 0.0,
        "duplicate_id_repaired_count": len(duplicate_repaired),
        "duplicate_id_repaired_rate": len(duplicate_repaired) / len(rows) if rows else 0.0,
        "reason_counts": dict(Counter(reason for row in suppressed for reason in row["metadata_suppressed_reasons"])),
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Source processed root: `{experiment['source_processed_root']}`",
        f"- Guarded processed root: `{experiment['guarded_processed_root']}`",
        "",
        "## Metadata Suppression",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for key, value in experiment["transform_summary"].items():
        if isinstance(value, dict):
            continue
        if isinstance(value, float):
            lines.append(f"| {key} | {value:.3f} |")
        else:
            lines.append(f"| {key} | {value} |")

    lines.extend(["", "## Before/After Structure Audit", ""])
    lines.extend(
        [
            "| Strategy | Before suspicious | After suspicious | Before duplicate IDs | After duplicate IDs |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    before_by_strategy = {row["strategy"]: row for row in experiment["before_structure_summaries"]}
    after_by_strategy = {row["strategy"]: row for row in experiment["after_structure_summaries"]}
    for strategy in sorted(before_by_strategy):
        before = before_by_strategy[strategy]
        after = after_by_strategy[strategy]
        lines.append(
            "| {strategy} | {b_susp} ({b_rate:.3f}) | {a_susp} ({a_rate:.3f}) | "
            "{b_dup} ({b_dup_rate:.3f}) | {a_dup} ({a_dup_rate:.3f}) |".format(
                strategy=strategy,
                b_susp=before["metadata_suspicious_count"],
                b_rate=before["metadata_suspicious_rate"],
                a_susp=after["metadata_suspicious_count"],
                a_rate=after["metadata_suspicious_rate"],
                b_dup=before["duplicate_chunk_id_count"],
                b_dup_rate=before["duplicate_chunk_id_rate"],
                a_dup=after["duplicate_chunk_id_count"],
                a_dup_rate=after["duplicate_chunk_id_rate"],
            )
        )

    lines.extend(["", "## Web Regression And Trap Audit", ""])
    lines.extend(
        [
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
            "- The guarded variant preserves raw text but suppresses low-trust section/exercise metadata on caption/table-contaminated chunks.",
            "- Existing broad/demo web rows should remain stable; contaminated explicit section/exercise traps should switch from evidence selection to invalid-target refusal.",
            "- This is a metadata repair, not a content deletion pass.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_dataset_specs() -> list[tuple[str, Path, Path]]:
    return [(label, Path(answerable), Path(unsupported)) for label, answerable, unsupported in DEFAULT_DATASET_SPECS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and evaluate a caption/table guarded metadata variant.")
    parser.add_argument("--source-processed-root", default="axiom/data/processed")
    parser.add_argument("--guarded-processed-root", default="axiom/data/processed_caption_table_guard_v0")
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES))
    parser.add_argument("--index-name", default="linear_algebra_graph_section_v0")
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v58_guarded_metadata_suppression")
    parser.add_argument("--experiment-id", default="linear_axiom_v58_guarded_metadata_suppression")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = Path(args.source_processed_root)
    guarded_root = Path(args.guarded_processed_root)

    before_summaries, after_summaries, transform_rows = build_guarded_processed_root(
        source_root=source_root,
        guarded_root=guarded_root,
        strategies=args.strategies,
    )

    broad_rows = load_broad_rows(parse_dataset_specs())
    demo_rows = load_demo_rows(Path(DEFAULT_EVAL_SET))
    trap_rows = [dict(row, eval_dataset="v58_contamination_traps") for row in TRAP_ROWS]

    all_web_rows: list[dict[str, Any]] = []
    web_specs = [
        ("baseline", str(source_root)),
        ("guarded", str(guarded_root)),
    ]
    for root_label, processed_root in web_specs:
        all_web_rows.extend(
            run_web_rows(
                suite="broad_web",
                root_label=root_label,
                rows=broad_rows,
                processed_root=processed_root,
                index_name=args.index_name,
                metadata_mode=args.metadata_mode,
                alias_dtype=args.alias_dtype,
                top_k=args.top_k,
                selected_k=args.selected_k,
                max_chars_per_candidate=args.max_chars_per_candidate,
            )
        )
        all_web_rows.extend(
            run_web_rows(
                suite="demo_web",
                root_label=root_label,
                rows=demo_rows,
                processed_root=processed_root,
                index_name=args.index_name,
                metadata_mode=args.metadata_mode,
                alias_dtype=args.alias_dtype,
                top_k=args.top_k,
                selected_k=args.selected_k,
                max_chars_per_candidate=args.max_chars_per_candidate,
            )
        )
        all_web_rows.extend(
            run_web_rows(
                suite="contamination_traps",
                root_label=root_label,
                rows=trap_rows,
                processed_root=processed_root,
                index_name=args.index_name,
                metadata_mode=args.metadata_mode,
                alias_dtype=args.alias_dtype,
                top_k=args.top_k,
                selected_k=args.selected_k,
                max_chars_per_candidate=args.max_chars_per_candidate,
            )
        )

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "source_processed_root": str(source_root),
        "guarded_processed_root": str(guarded_root),
        "index_name": args.index_name,
        "metadata_mode": args.metadata_mode,
        "before_structure_summaries": before_summaries,
        "after_structure_summaries": after_summaries,
        "transform_summary": transform_summary(transform_rows),
        "web_summaries": summarize_web(all_web_rows),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", transform_rows + all_web_rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
