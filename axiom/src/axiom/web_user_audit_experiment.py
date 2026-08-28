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
from axiom.metadata_ablation_experiment import evidence_package_verdict
from axiom.targeted_broad_retry_experiment import evidence_text, strict_citation_error
from axiom.web_app import DEFAULT_ALIAS_MODE, extractive_answer, get_retriever, runtime_row_for_question, select_web_evidence


DEFAULT_EVAL_SET = "axiom/data/eval_sets/linear_algebra_v55_web_user_audit_v0.jsonl"
DEFAULT_PROCESSED_ROOT = "axiom/data/processed"
DEFAULT_INDEX_NAME = "linear_algebra_graph_section_v0"


def top1_supported(row: dict[str, Any], selected: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    if not bool(row.get("answerable", True)):
        return (not selected), ([] if not selected else ["unsupported_false_evidence"])
    if not selected:
        return False, ["empty_selection"]
    return evidence_package_verdict(row, selected[:1])


def top1_location_status(row: dict[str, Any], selected: list[dict[str, Any]]) -> dict[str, bool]:
    if not bool(row.get("answerable", True)) or not selected:
        return {"top1_source_match": False, "top1_section_match": False, "top1_exercise_match": False}
    item = selected[0]
    roles = [str(role) for role in row.get("expected_source_roles", [])]
    sections = [str(section) for section in row.get("expected_section_labels", [])]
    exercises = [str(exercise) for exercise in row.get("expected_exercise_labels", [])]
    return {
        "top1_source_match": not roles or str(item.get("source_role")) in roles,
        "top1_section_match": not sections
        or (
            item.get("section_label") is not None
            and any(section_matches(str(item.get("section_label")), section) for section in sections)
        ),
        "top1_exercise_match": not exercises or str(item.get("exercise_label")) in exercises,
    }


def answer_terms_present(row: dict[str, Any], answer: str) -> bool:
    terms = [str(term).lower() for term in row.get("expected_answer_terms", []) if str(term).strip()]
    if not terms:
        return True
    lower = answer.lower()
    return all(term in lower for term in terms)


def selected_formula_hits(selected: list[dict[str, Any]]) -> list[str]:
    hits: list[str] = []
    for item in selected:
        for hit in item.get("formula_target_hits", []):
            if str(hit) not in hits:
                hits.append(str(hit))
    return hits


def demo_readiness(
    *,
    row: dict[str, Any],
    selected: list[dict[str, Any]],
    answer: str,
    package_supported: bool,
    package_missing: list[str],
    top1_ok: bool,
    top1_missing: list[str],
    citation_error: str | None,
    runtime: dict[str, Any],
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    answerable = bool(row.get("answerable", True))
    lower_answer = answer.lower()
    if answerable:
        if not selected:
            reasons.append("no_selected_evidence")
        if not package_supported:
            reasons.extend(f"package_missing:{item}" for item in package_missing)
        if not top1_ok:
            reasons.extend(f"top1_missing:{item}" for item in top1_missing)
        if citation_error:
            reasons.append(f"citation_error:{citation_error}")
        if "citations: none" in lower_answer or "insufficient" in lower_answer:
            reasons.append("answer_refused")
        if not answer_terms_present(row, answer):
            reasons.append("answer_missing_expected_terms")
    else:
        if selected:
            reasons.append("unsupported_selected_evidence")
        if "citations: none" not in lower_answer:
            reasons.append("unsupported_missing_none_citation")
        expected_reason = str(row.get("expected_refusal_reason", ""))
        actual_reason = str(runtime.get("web_refusal_reason", ""))
        if expected_reason and actual_reason != expected_reason:
            reasons.append(f"refusal_reason:{actual_reason or 'missing'}")
    return not reasons, reasons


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
                "id": row.get("id"),
                "audit_category": row.get("audit_category", ""),
                "intent": row.get("intent") if bool(row.get("answerable", True)) else "unsupported",
                "answerable": bool(row.get("answerable", True)),
                "question": question,
                "runtime_concepts": runtime.get("expected_concepts", []),
                "runtime_sections": runtime.get("expected_section_labels", []),
                "runtime_roles": runtime.get("expected_source_roles", []),
                "runtime_exercises": runtime.get("expected_exercise_labels", []),
                "web_refusal_reason": runtime.get("web_refusal_reason", ""),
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
                "answer_terms_present": answer_terms_present(row, answer),
                "demo_ready": ready,
                "demo_readiness_reasons": readiness_reasons,
                "answer_preview": " ".join(answer.split())[:700],
                "citation_error": citation_error,
                "latency_sec": elapsed,
            }
        )
    return outputs


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    latencies = [float(row["latency_sec"]) for row in rows]
    warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
    categories: dict[str, dict[str, Any]] = {}
    for category in sorted({str(row["audit_category"]) for row in rows}):
        subset = [row for row in rows if row["audit_category"] == category]
        categories[category] = {
            "row_count": len(subset),
            "demo_ready_rate": rate(subset, "demo_ready"),
            "failed_ids": [str(row["id"]) for row in subset if not row["demo_ready"]],
        }
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "demo_ready_rate": rate(rows, "demo_ready"),
        "answerable_demo_ready_rate": rate(answerable, "demo_ready"),
        "unsupported_demo_ready_rate": rate(unsupported, "demo_ready"),
        "answerable_evidence_support_rate": rate(answerable, "evidence_package_supported"),
        "answerable_top1_support_rate": rate(answerable, "top1_supported"),
        "answerable_answer_term_rate": rate(answerable, "answer_terms_present"),
        "unsupported_empty_selection_rate": sum(1 for row in unsupported if not row["selected_chunk_ids"]) / len(unsupported)
        if unsupported
        else 0.0,
        "citation_clean_rate": sum(1 for row in rows if not row["citation_error"]) / len(rows) if rows else 0.0,
        "avg_latency_sec": statistics.mean(latencies) if latencies else 0.0,
        "warm_avg_latency_sec": statistics.mean(warm_latencies) if warm_latencies else 0.0,
        "p95_latency_sec": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else 0.0,
        "max_latency_sec": max(latencies) if latencies else 0.0,
        "cold_start_latency_sec": latencies[0] if latencies else 0.0,
        "failed_demo_ids": [str(row["id"]) for row in rows if not row["demo_ready"]],
        "readiness_reason_counts": dict(Counter(reason for row in rows for reason in row["demo_readiness_reasons"])),
        "refusal_reason_counts": dict(Counter(str(row["web_refusal_reason"]) for row in unsupported)),
        "category_summaries": categories,
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    summary = experiment["summary"]
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Index: `{experiment['index_name']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Row count: `{summary['row_count']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Demo-ready rate | {summary['demo_ready_rate']:.3f} |",
        f"| Answerable demo-ready | {summary['answerable_demo_ready_rate']:.3f} |",
        f"| Unsupported demo-ready | {summary['unsupported_demo_ready_rate']:.3f} |",
        f"| Answerable evidence support | {summary['answerable_evidence_support_rate']:.3f} |",
        f"| Answerable top-1 support | {summary['answerable_top1_support_rate']:.3f} |",
        f"| Answer term present | {summary['answerable_answer_term_rate']:.3f} |",
        f"| Unsupported empty selection | {summary['unsupported_empty_selection_rate']:.3f} |",
        f"| Citation clean | {summary['citation_clean_rate']:.3f} |",
        f"| Avg latency sec | {summary['avg_latency_sec']:.2f} |",
        f"| Warm avg latency sec | {summary['warm_avg_latency_sec']:.2f} |",
        f"| P95 latency sec | {summary['p95_latency_sec']:.2f} |",
        f"| Max latency sec | {summary['max_latency_sec']:.2f} |",
        f"| Cold-start latency sec | {summary['cold_start_latency_sec']:.2f} |",
        "",
        "## Category Summary",
        "",
        "| Category | Rows | Demo-ready | Failed IDs |",
        "| --- | ---: | ---: | --- |",
    ]
    for category, row in summary["category_summaries"].items():
        lines.append(f"| {category} | {row['row_count']} | {row['demo_ready_rate']:.3f} | {row['failed_ids']} |")
    lines.extend(
        [
            "",
            "## Row Audit",
            "",
            "| ID | Category | Ready | Runtime concepts | Top-1 | Refusal | Reasons |",
            "| --- | --- | ---: | --- | --- | --- | --- |",
        ]
    )
    for row in experiment["rows"]:
        top1 = f"{row.get('top1_role') or '-'} {row.get('top1_section') or '-'}"
        if row.get("top1_exercise") is not None:
            top1 += f" ex {row['top1_exercise']}"
        lines.append(
            "| {id} | {audit_category} | {demo_ready} | {concepts} | {top1} | {refusal} | {reasons} |".format(
                id=row["id"],
                audit_category=row["audit_category"],
                demo_ready=row["demo_ready"],
                concepts=", ".join(str(item) for item in row["runtime_concepts"]) or "-",
                top1=top1,
                refusal=row["web_refusal_reason"] or "-",
                reasons=row["demo_readiness_reasons"] or "-",
            )
        )
    lines.extend(["", "## Notes", ""])
    lines.append("- `demo_ready` is an automated proxy for whether an evidence-only web answer is safe to show in a short demo.")
    lines.append("- Answerable rows must have supported selected evidence, supported top-1 evidence, clean citation syntax, and the expected term in the answer text.")
    lines.append("- Unsupported rows must select no evidence and end with `Citations: none`.")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run demo-oriented web user audit over the guarded web path.")
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--processed-root", default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--index-name", default=DEFAULT_INDEX_NAME)
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v55_web_user_audit")
    parser.add_argument("--experiment-id", default="linear_axiom_v55_web_user_audit")
    parser.add_argument("--runner", default="local")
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
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "metadata_mode": args.metadata_mode,
        "summary": summarize(outputs),
        "rows": outputs,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", outputs)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
