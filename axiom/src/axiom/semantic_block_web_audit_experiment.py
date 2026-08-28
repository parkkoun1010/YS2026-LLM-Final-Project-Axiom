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
from axiom.targeted_broad_retry_experiment import evidence_text, strict_citation_error
from axiom.web_app import (
    DEFAULT_ALIAS_MODE,
    DEFAULT_PROCESSED_ROOT,
    DEFAULT_SEARCH_INDEX,
    extract_semantic_block_target,
    extractive_answer,
    get_retriever,
    runtime_row_for_question,
    select_web_evidence,
    semantic_block_matches_text,
)


DEFAULT_EVAL_SET = "axiom/data/eval_sets/linear_algebra_v69_semantic_block_queries_v0.jsonl"


def expected_semantic_target(row: dict[str, Any], runtime: dict[str, Any]) -> dict[str, str] | None:
    expected = row.get("expected_semantic_block")
    if isinstance(expected, dict):
        return {key: str(value) for key, value in expected.items()}
    parsed = extract_semantic_block_target(str(row.get("question", "")))
    return parsed if isinstance(parsed, dict) else None


def selected_contains_semantic(target: dict[str, str] | None, selected: list[dict[str, Any]]) -> bool:
    if not target:
        return False
    return any(semantic_block_matches_text(target, evidence_text(item)) for item in selected)


def top1_contains_semantic(target: dict[str, str] | None, selected: list[dict[str, Any]]) -> bool:
    if not target or not selected:
        return False
    return semantic_block_matches_text(target, evidence_text(selected[0]))


def top1_section_match(row: dict[str, Any], selected: list[dict[str, Any]]) -> bool:
    sections = [str(section) for section in row.get("expected_section_labels", [])]
    if not sections:
        return True
    if not selected or selected[0].get("section_label") is None:
        return False
    return any(section_matches(str(selected[0].get("section_label")), section) for section in sections)


def top1_source_match(row: dict[str, Any], selected: list[dict[str, Any]]) -> bool:
    roles = [str(role) for role in row.get("expected_source_roles", [])]
    if not roles:
        return True
    return bool(selected) and str(selected[0].get("source_role")) in roles


def answer_terms_present(row: dict[str, Any], answer: str) -> bool:
    terms = [str(term).lower() for term in row.get("expected_answer_terms", []) if str(term).strip()]
    if not terms:
        return True
    lower = answer.lower()
    return all(term in lower for term in terms)


def strip_semantic_target(runtime: dict[str, Any]) -> dict[str, Any]:
    copied = dict(runtime)
    copied.pop("expected_semantic_block", None)
    return copied


def evaluate_condition(
    *,
    row: dict[str, Any],
    runtime: dict[str, Any],
    selected: list[dict[str, Any]],
    answer: str,
    condition: str,
    latency_sec: float,
) -> dict[str, Any]:
    answerable = bool(row.get("answerable", True))
    target = expected_semantic_target(row, runtime)
    semantic_supported = selected_contains_semantic(target, selected)
    top1_semantic_supported = top1_contains_semantic(target, selected)
    citation_error = strict_citation_error(answer, selected)
    expected_refusal = str(row.get("expected_refusal_reason", ""))
    actual_refusal = str(runtime.get("web_refusal_reason", ""))

    reasons: list[str] = []
    if answerable:
        if not selected:
            reasons.append("no_selected_evidence")
        if not semantic_supported:
            reasons.append("semantic_marker_missing")
        if not top1_semantic_supported:
            reasons.append("top1_semantic_marker_missing")
        if not top1_section_match(row, selected):
            reasons.append("top1_section_mismatch")
        if not top1_source_match(row, selected):
            reasons.append("top1_source_mismatch")
        if citation_error:
            reasons.append(f"citation_error:{citation_error}")
        if "citations: none" in answer.lower() or "insufficient" in answer.lower():
            reasons.append("answer_refused")
        if not answer_terms_present(row, answer):
            reasons.append("answer_missing_expected_terms")
    else:
        if selected:
            reasons.append("unsupported_selected_evidence")
        if "citations: none" not in answer.lower():
            reasons.append("unsupported_missing_none_citation")
        if expected_refusal and actual_refusal != expected_refusal:
            reasons.append(f"refusal_reason:{actual_refusal or 'missing'}")

    return {
        "id": row.get("id"),
        "condition": condition,
        "audit_category": row.get("audit_category", ""),
        "answerable": answerable,
        "question": row.get("question", ""),
        "expected_semantic_block": target or {},
        "runtime_semantic_block": runtime.get("expected_semantic_block", {}),
        "runtime_concepts": runtime.get("expected_concepts", []),
        "runtime_sections": runtime.get("expected_section_labels", []),
        "web_refusal_reason": actual_refusal,
        "selected_chunk_ids": [item.get("chunk_id") for item in selected],
        "selected_sections": [item.get("section_label") for item in selected],
        "selected_roles": [item.get("source_role") for item in selected],
        "top1_chunk_id": selected[0].get("chunk_id") if selected else None,
        "top1_section": selected[0].get("section_label") if selected else None,
        "top1_role": selected[0].get("source_role") if selected else None,
        "semantic_supported": semantic_supported,
        "top1_semantic_supported": top1_semantic_supported,
        "top1_section_match": top1_section_match(row, selected),
        "top1_source_match": top1_source_match(row, selected),
        "answer_terms_present": answer_terms_present(row, answer),
        "citation_error": citation_error,
        "demo_ready": not reasons,
        "demo_readiness_reasons": reasons,
        "answer_preview": " ".join(answer.split())[:700],
        "latency_sec": latency_sec,
    }


def run_audit(
    *,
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
        question = str(row.get("question", ""))
        retrieved = retriever.search(question, top_k=top_k, max_chars=max_chars_per_candidate)
        runtime = runtime_row_for_question(
            question,
            metadata_mode,
            retrieved,
            processed_root=processed_root,
            alias_dtype=alias_dtype,
        )

        baseline_runtime = strip_semantic_target(runtime)
        started = time.perf_counter()
        baseline_selected = select_web_evidence(
            baseline_runtime,
            selected_k=selected_k,
            processed_root=processed_root,
            safety_gate=True,
            formula_aware=True,
        )
        baseline_answer = extractive_answer(question, baseline_runtime, baseline_selected)
        baseline_elapsed = time.perf_counter() - started
        outputs.append(
            evaluate_condition(
                row=row,
                runtime=baseline_runtime,
                selected=baseline_selected,
                answer=baseline_answer,
                condition="baseline_without_semantic_block",
                latency_sec=baseline_elapsed,
            )
        )

        started = time.perf_counter()
        semantic_selected = select_web_evidence(
            runtime,
            selected_k=selected_k,
            processed_root=processed_root,
            safety_gate=True,
            formula_aware=True,
        )
        semantic_answer = extractive_answer(question, runtime, semantic_selected)
        semantic_elapsed = time.perf_counter() - started
        outputs.append(
            evaluate_condition(
                row=row,
                runtime=runtime,
                selected=semantic_selected,
                answer=semantic_answer,
                condition="semantic_block_guarded",
                latency_sec=semantic_elapsed,
            )
        )
    return outputs


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def summarize_condition(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    latencies = [float(row["latency_sec"]) for row in rows]
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "demo_ready_rate": rate(rows, "demo_ready"),
        "answerable_semantic_support_rate": rate(answerable, "semantic_supported"),
        "answerable_top1_semantic_support_rate": rate(answerable, "top1_semantic_supported"),
        "answerable_top1_section_match_rate": rate(answerable, "top1_section_match"),
        "answerable_answer_term_rate": rate(answerable, "answer_terms_present"),
        "unsupported_empty_selection_rate": sum(1 for row in unsupported if not row["selected_chunk_ids"]) / len(unsupported)
        if unsupported
        else 0.0,
        "citation_clean_rate": sum(1 for row in rows if not row["citation_error"]) / len(rows) if rows else 0.0,
        "avg_latency_sec": statistics.mean(latencies) if latencies else 0.0,
        "max_latency_sec": max(latencies) if latencies else 0.0,
        "failed_ids": [str(row["id"]) for row in rows if not row["demo_ready"]],
        "readiness_reason_counts": dict(Counter(reason for row in rows for reason in row["demo_readiness_reasons"])),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        condition: summarize_condition([row for row in rows if row["condition"] == condition])
        for condition in sorted({str(row["condition"]) for row in rows})
    }


def pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    current = summary.get("semantic_block_guarded", {})
    checks = {
        "semantic_demo_ready_is_one": abs(float(current.get("demo_ready_rate", 0.0)) - 1.0) < 1e-9,
        "semantic_support_is_one": abs(float(current.get("answerable_semantic_support_rate", 0.0)) - 1.0) < 1e-9,
        "semantic_top1_support_is_one": abs(float(current.get("answerable_top1_semantic_support_rate", 0.0)) - 1.0)
        < 1e-9,
        "semantic_section_match_is_one": abs(float(current.get("answerable_top1_section_match_rate", 0.0)) - 1.0)
        < 1e-9,
        "unsupported_empty_is_one": abs(float(current.get("unsupported_empty_selection_rate", 0.0)) - 1.0) < 1e-9,
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Overall passed: `{experiment['pass_summary']['passed']}`",
        "",
        "## Condition Summary",
        "",
        "| Condition | Demo-ready | Semantic support | Top-1 semantic | Top-1 section | Answer terms | Unsupported empty | Citation clean | Failed IDs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for condition, row in experiment["summary"].items():
        lines.append(
            f"| {condition} | {row['demo_ready_rate']:.3f} | {row['answerable_semantic_support_rate']:.3f} | "
            f"{row['answerable_top1_semantic_support_rate']:.3f} | {row['answerable_top1_section_match_rate']:.3f} | "
            f"{row['answerable_answer_term_rate']:.3f} | {row['unsupported_empty_selection_rate']:.3f} | "
            f"{row['citation_clean_rate']:.3f} | {row['failed_ids']} |"
        )
    lines.extend(["", "## Pass Checks", "", "| Check | Passed |", "| --- | ---: |"])
    for key, value in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Row Audit",
            "",
            "| ID | Condition | Ready | Target | Top-1 | Refusal | Reasons | Answer preview |",
            "| --- | --- | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for row in experiment["rows"]:
        target = row.get("expected_semantic_block") or {}
        top1 = f"{row.get('top1_role') or '-'} {row.get('top1_section') or '-'}"
        preview = str(row["answer_preview"]).replace("|", "\\|")
        lines.append(
            f"| {row['id']} | {row['condition']} | {row['demo_ready']} | "
            f"{target.get('marker', '-')} | {top1} | {row.get('web_refusal_reason') or '-'} | "
            f"{row['demo_readiness_reasons'] or '-'} | {preview[:220]} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v69 tests semantic block targets such as `Definition 159`, `Theorem 7`, `Corollary 389`, and section-qualified examples.",
            "- The baseline simulates the previous web path by removing semantic block metadata before evidence selection.",
            "- The repaired path uses ligature-normalized marker matching and numeric-boundary checks before returning evidence.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit web QA over semantic PDF block targets.")
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v69_semantic_block_web_audit")
    parser.add_argument("--experiment-id", default="linear_axiom_v69_semantic_block_web_audit")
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
    passed = pass_summary(summary)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "metadata_mode": args.metadata_mode,
        "summary": summary,
        "pass_summary": passed,
        "rows": outputs,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", outputs)
    print(markdown_summary(experiment))
    if not passed["passed"] and not args.allow_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
