from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import section_matches
from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import evidence_package_verdict
from axiom.targeted_broad_retry_experiment import strict_citation_error
from axiom.web_app import (
    DEFAULT_PROCESSED_ROOT,
    DEFAULT_SEARCH_INDEX,
    extractive_answer,
    get_retriever,
    runtime_row_for_question,
    select_web_evidence,
)


DEFAULT_EVAL_SET = "axiom/data/eval_sets/linear_algebra_v83_general_concept_qa_v0.jsonl"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def first_line(answer: str) -> str:
    for line in str(answer).splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def required_terms_present(text: str, terms: list[str]) -> bool:
    lower = normalize_text(text)
    return all(normalize_text(term) in lower for term in terms if str(term).strip())


def explanatory_first_line(row: dict[str, Any], answer: str) -> tuple[bool, list[str]]:
    if not bool(row.get("answerable", True)):
        return True, []
    line = first_line(answer)
    reasons: list[str] = []
    if not (line.startswith("Answer:") or line.startswith("짧은 답:")):
        reasons.append("missing_answer_lead")
    if "selected evidence supports" in line.lower() or "선택된 근거" in line:
        reasons.append("generic_non_explanatory_lead")
    terms = [str(term) for term in row.get("required_lead_terms", [])]
    if terms and not required_terms_present(line, terms):
        reasons.append("missing_required_lead_terms")
    if len(line) < 40 and not any(char for char in line if ord(char) > 127):
        reasons.append("lead_too_short")
    return not reasons, reasons


def top1_location_status(row: dict[str, Any], selected: list[dict[str, Any]]) -> dict[str, bool]:
    if not bool(row.get("answerable", True)) or not selected:
        return {"top1_source_match": False, "top1_section_match": False}
    item = selected[0]
    roles = [str(role) for role in row.get("expected_source_roles", [])]
    sections = [str(section) for section in row.get("expected_section_labels", [])]
    return {
        "top1_source_match": not roles or str(item.get("source_role")) in roles,
        "top1_section_match": not sections
        or (
            item.get("section_label") is not None
            and any(section_matches(str(item.get("section_label")), section) for section in sections)
        ),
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
        lead_ok, lead_reasons = explanatory_first_line(row, answer)
        citation_error = strict_citation_error(answer, selected)
        answerable = bool(row.get("answerable", True))
        expected_refusal_reason = str(row.get("expected_refusal_reason") or "")
        actual_refusal_reason = str(runtime.get("web_refusal_reason") or "")
        reasons: list[str] = []
        if answerable:
            if not selected:
                reasons.append("no_selected_evidence")
            if not package_supported:
                reasons.extend(f"package_missing:{item}" for item in package_missing)
            if not lead_ok:
                reasons.extend(lead_reasons)
            if citation_error:
                reasons.append(f"citation_error:{citation_error}")
            if "citations: none" in answer.lower() or "insufficient" in answer.lower():
                reasons.append("answer_refused")
        else:
            if selected:
                reasons.append("unsupported_selected_evidence")
            if "citations: none" not in answer.lower():
                reasons.append("unsupported_missing_none_citation")
            if expected_refusal_reason and actual_refusal_reason != expected_refusal_reason:
                reasons.append(f"refusal_reason:{actual_refusal_reason or 'missing'}")
        location = top1_location_status(row, selected)
        outputs.append(
            {
                "id": row.get("id"),
                "audit_category": row.get("audit_category", ""),
                "answerable": answerable,
                "question": question,
                "runtime_concepts": runtime.get("expected_concepts", []),
                "runtime_sections": runtime.get("expected_section_labels", []),
                "runtime_roles": runtime.get("expected_source_roles", []),
                "web_refusal_reason": actual_refusal_reason,
                "selected_chunk_ids": [item.get("chunk_id") for item in selected],
                "top1_chunk_id": selected[0].get("chunk_id") if selected else None,
                "top1_section": selected[0].get("section_label") if selected else None,
                "top1_role": selected[0].get("source_role") if selected else None,
                **location,
                "evidence_package_supported": package_supported,
                "evidence_package_missing": package_missing,
                "first_line": first_line(answer),
                "explanatory_first_line": lead_ok,
                "lead_reasons": lead_reasons,
                "citation_error": citation_error,
                "demo_ready": not reasons,
                "demo_readiness_reasons": reasons,
                "answer_preview": " ".join(answer.split())[:700],
                "latency_sec": time.perf_counter() - started,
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
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "demo_ready_rate": rate(rows, "demo_ready"),
        "answerable_demo_ready_rate": rate(answerable, "demo_ready"),
        "unsupported_demo_ready_rate": rate(unsupported, "demo_ready"),
        "answerable_evidence_support_rate": rate(answerable, "evidence_package_supported"),
        "answerable_explanatory_first_line_rate": rate(answerable, "explanatory_first_line"),
        "top1_source_match_rate": rate(answerable, "top1_source_match"),
        "top1_section_match_rate": rate(answerable, "top1_section_match"),
        "unsupported_empty_selection_rate": sum(1 for row in unsupported if not row["selected_chunk_ids"]) / len(unsupported)
        if unsupported
        else 0.0,
        "citation_clean_rate": sum(1 for row in rows if not row["citation_error"]) / len(rows) if rows else 0.0,
        "avg_latency_sec": statistics.mean(latencies) if latencies else 0.0,
        "warm_avg_latency_sec": statistics.mean(warm_latencies) if warm_latencies else 0.0,
        "max_latency_sec": max(latencies) if latencies else 0.0,
        "failed_ids": [str(row["id"]) for row in rows if not row["demo_ready"]],
        "reason_counts": dict(Counter(reason for row in rows for reason in row["demo_readiness_reasons"])),
    }


def category_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for category in sorted({str(row["audit_category"]) for row in rows}):
        subset = [row for row in rows if row["audit_category"] == category]
        answerable = [row for row in subset if row["answerable"]]
        unsupported = [row for row in subset if not row["answerable"]]
        output[category] = {
            "row_count": len(subset),
            "demo_ready_rate": rate(subset, "demo_ready"),
            "explanatory_first_line_rate": rate(answerable, "explanatory_first_line"),
            "evidence_support_rate": rate(answerable, "evidence_package_supported"),
            "unsupported_empty_selection_rate": sum(1 for row in unsupported if not row["selected_chunk_ids"])
            / len(unsupported)
            if unsupported
            else 0.0,
            "failed_ids": [str(row["id"]) for row in subset if not row["demo_ready"]],
        }
    return output


def build_pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "demo_ready_is_one": abs(float(summary["demo_ready_rate"]) - 1.0) < 1e-9,
        "answerable_evidence_support_is_one": abs(float(summary["answerable_evidence_support_rate"]) - 1.0)
        < 1e-9,
        "explanatory_first_line_is_one": abs(float(summary["answerable_explanatory_first_line_rate"]) - 1.0)
        < 1e-9,
        "top1_source_match_is_one": abs(float(summary["top1_source_match_rate"]) - 1.0) < 1e-9,
        "unsupported_empty_is_one": abs(float(summary["unsupported_empty_selection_rate"]) - 1.0) < 1e-9,
        "citation_clean_is_one": abs(float(summary["citation_clean_rate"]) - 1.0) < 1e-9,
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
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Overall passed: `{experiment['pass_summary']['passed']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Row count | {summary['row_count']} |",
        f"| Demo-ready | {summary['demo_ready_rate']:.3f} |",
        f"| Answerable evidence support | {summary['answerable_evidence_support_rate']:.3f} |",
        f"| Explanatory first line | {summary['answerable_explanatory_first_line_rate']:.3f} |",
        f"| Top-1 source match | {summary['top1_source_match_rate']:.3f} |",
        f"| Top-1 section match | {summary['top1_section_match_rate']:.3f} |",
        f"| Unsupported empty selection | {summary['unsupported_empty_selection_rate']:.3f} |",
        f"| Citation clean | {summary['citation_clean_rate']:.3f} |",
        f"| Warm avg latency sec | {summary['warm_avg_latency_sec']:.2f} |",
        "",
        "## Pass Checks",
        "",
        "| Check | Passed |",
        "| --- | ---: |",
    ]
    for check, passed in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{check}` | {passed} |")
    lines.extend(
        [
            "",
            "## Category Summary",
            "",
            "| Category | Rows | Demo-ready | Explanatory first line | Evidence support | Unsupported empty | Failed IDs |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for category, row in experiment["category_summaries"].items():
        lines.append(
            f"| {category} | {row['row_count']} | {row['demo_ready_rate']:.3f} | "
            f"{row['explanatory_first_line_rate']:.3f} | {row['evidence_support_rate']:.3f} | "
            f"{row['unsupported_empty_selection_rate']:.3f} | {row['failed_ids']} |"
        )
    lines.extend(
        [
            "",
            "## Row Audit",
            "",
            "| ID | Category | Ready | Runtime concepts | Top-1 | First line | Reasons |",
            "| --- | --- | ---: | --- | --- | --- | --- |",
        ]
    )
    for row in experiment["rows"]:
        top1 = f"{row.get('top1_role') or '-'} {row.get('top1_section') or '-'}"
        first = str(row["first_line"]).replace("|", "\\|")
        lines.append(
            "| {id} | {category} | {ready} | {concepts} | {top1} | {first} | {reasons} |".format(
                id=row["id"],
                category=row["audit_category"],
                ready=row["demo_ready"],
                concepts=", ".join(str(item) for item in row["runtime_concepts"]) or "-",
                top1=top1,
                first=first[:240],
                reasons=row["demo_readiness_reasons"] or "-",
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v83 checks that the final web app can answer general linear-algebra concept questions, not only locate sections, exercises, or numbered blocks.",
            "- The improved evidence-only answer surface adds a short explanatory lead while preserving citation-grounded evidence.",
            "- This keeps the demo fast and local because the default evidence-only path does not require running a generator model.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit general linear-algebra concept QA in the final web path.")
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--metadata-mode", default="query_signal_guard")
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v83_general_concept_web_qa_audit")
    parser.add_argument("--experiment-id", default="linear_axiom_v83_general_concept_web_qa_audit")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run_audit(
        rows=read_jsonl(args.eval_set),
        processed_root=args.processed_root,
        index_name=args.index_name,
        metadata_mode=args.metadata_mode,
        alias_dtype=args.alias_dtype,
        top_k=args.top_k,
        selected_k=args.selected_k,
        max_chars_per_candidate=args.max_chars_per_candidate,
    )
    summary = summarize(outputs)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "metadata_mode": args.metadata_mode,
        "summary": summary,
        "category_summaries": category_summary(outputs),
        "pass_summary": build_pass_summary(summary),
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
