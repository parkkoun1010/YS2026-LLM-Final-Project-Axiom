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

from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import evidence_package_verdict
from axiom.targeted_broad_retry_experiment import evidence_text, strict_citation_error
from axiom.web_app import (
    DEFAULT_ALIAS_MODE,
    DEFAULT_PROCESSED_ROOT,
    DEFAULT_SEARCH_INDEX,
    compact_text,
    extractive_answer,
    focused_evidence_snippet,
    get_retriever,
    runtime_row_for_question,
    select_web_evidence,
)
from axiom.web_user_audit_experiment import (
    DEFAULT_EVAL_SET,
    answer_terms_present,
    demo_readiness,
    selected_formula_hits,
    top1_location_status,
    top1_supported,
)


def has_korean(text: str) -> bool:
    return bool(re.search(r"[가-힣]", text))


def expected_markers(row: dict[str, Any]) -> list[str]:
    markers: list[str] = []
    for field in ("expected_answer_terms", "expected_keywords", "expected_concepts"):
        markers.extend(str(item) for item in row.get(field, []) if str(item).strip())
    deduped: list[str] = []
    seen: set[str] = set()
    for marker in markers:
        key = marker.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(marker)
    return deduped


def marker_present(text: str, markers: list[str]) -> bool:
    lower = text.lower()
    return any(str(marker).lower() in lower for marker in markers if len(str(marker).strip()) >= 2)


def first_line(text: str) -> str:
    return next((line.strip() for line in str(text).splitlines() if line.strip()), "")


def direct_first_line(answer: str, row: dict[str, Any], *, max_chars: int = 190) -> bool:
    if not bool(row.get("answerable", True)):
        return first_line(answer).lower().startswith("insufficient")
    line = first_line(answer)
    terms = [str(term).lower() for term in row.get("expected_answer_terms", []) if str(term).strip()]
    return len(line) <= max_chars and all(term in line.lower() for term in terms)


def legacy_answer(question: str, runtime_row: dict[str, Any], evidence: list[dict[str, Any]]) -> tuple[str, str]:
    if not evidence:
        answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
        return answer, ""
    cited = evidence[0]
    concepts = [str(item) for item in runtime_row.get("expected_concepts", [])]
    section = cited.get("section_label")
    title = cited.get("section_title")
    snippet = compact_text(evidence_text(cited), 520)
    citation = f"[{cited.get('evidence_id')}]"
    concept_text = ", ".join(concepts) if concepts else "the retrieved evidence"
    location = f"Section {section} {title or ''}".strip() if section else "the selected evidence"
    if has_korean(question):
        answer = (
            f"답변: 이 질문은 `{concept_text}`와 관련이 있으며, 가장 강한 근거는 {location}입니다. "
            f"근거 내용은 다음과 같습니다: {snippet} {citation}\n"
            f"Citations: {citation}"
        )
    else:
        answer = (
            f"Answer: This question is grounded in {concept_text}; the strongest support is {location}. "
            f"Evidence excerpt: {snippet} {citation}\n"
            f"Citations: {citation}"
        )
    return answer, snippet


def run_rows(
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
        legacy, legacy_snippet = legacy_answer(question, runtime, selected)
        focused = extractive_answer(question, runtime, selected)
        focused_snippet = (
            focused_evidence_snippet(question, runtime, selected[0]) if selected else ""
        )
        package_supported, package_missing = evidence_package_verdict(row, selected)
        top1_ok, top1_missing = top1_supported(row, selected)
        citation_error = strict_citation_error(focused, selected)
        ready, readiness_reasons = demo_readiness(
            row=row,
            selected=selected,
            answer=focused,
            package_supported=package_supported,
            package_missing=package_missing,
            top1_ok=top1_ok,
            top1_missing=top1_missing,
            citation_error=citation_error,
            runtime=runtime,
        )
        markers = expected_markers(row)
        outputs.append(
            {
                "id": row.get("id"),
                "audit_category": row.get("audit_category", ""),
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
                "answer_terms_present": answer_terms_present(row, focused),
                "demo_ready": ready,
                "demo_readiness_reasons": readiness_reasons,
                "citation_error": citation_error,
                "legacy_direct_first_line": direct_first_line(legacy, row),
                "focused_direct_first_line": direct_first_line(focused, row),
                "legacy_snippet_marker_present": marker_present(legacy_snippet, markers),
                "focused_snippet_marker_present": marker_present(focused_snippet, markers),
                "legacy_first_line_len": len(first_line(legacy)),
                "focused_first_line_len": len(first_line(focused)),
                "legacy_snippet_preview": legacy_snippet[:360],
                "focused_snippet_preview": focused_snippet[:360],
                "legacy_answer_preview": " ".join(legacy.split())[:520],
                "focused_answer_preview": " ".join(focused.split())[:520],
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
    categories: dict[str, dict[str, Any]] = {}
    for category in sorted({str(row["audit_category"]) for row in rows}):
        subset = [row for row in rows if row["audit_category"] == category]
        categories[category] = {
            "row_count": len(subset),
            "focused_direct_first_line_rate": rate(subset, "focused_direct_first_line"),
            "focused_snippet_marker_rate": rate(subset, "focused_snippet_marker_present"),
            "failed_ids": [
                str(row["id"])
                for row in subset
                if not row["focused_direct_first_line"] or not row["focused_snippet_marker_present"]
            ],
        }
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "legacy_direct_first_line_rate": rate(answerable, "legacy_direct_first_line"),
        "focused_direct_first_line_rate": rate(answerable, "focused_direct_first_line"),
        "legacy_snippet_marker_rate": rate(answerable, "legacy_snippet_marker_present"),
        "focused_snippet_marker_rate": rate(answerable, "focused_snippet_marker_present"),
        "demo_ready_rate": rate(rows, "demo_ready"),
        "answerable_evidence_support_rate": rate(answerable, "evidence_package_supported"),
        "answerable_top1_support_rate": rate(answerable, "top1_supported"),
        "answer_term_present_rate": rate(answerable, "answer_terms_present"),
        "unsupported_empty_selection_rate": sum(1 for row in unsupported if not row["selected_chunk_ids"]) / len(unsupported)
        if unsupported
        else 0.0,
        "avg_focused_first_line_len": statistics.mean(
            float(row["focused_first_line_len"]) for row in answerable
        )
        if answerable
        else 0.0,
        "avg_legacy_first_line_len": statistics.mean(float(row["legacy_first_line_len"]) for row in answerable)
        if answerable
        else 0.0,
        "avg_latency_sec": statistics.mean(latencies) if latencies else 0.0,
        "max_latency_sec": max(latencies) if latencies else 0.0,
        "focused_failed_ids": [
            str(row["id"])
            for row in answerable
            if not row["focused_direct_first_line"] or not row["focused_snippet_marker_present"]
        ],
        "legacy_failed_ids": [
            str(row["id"])
            for row in answerable
            if not row["legacy_direct_first_line"] or not row["legacy_snippet_marker_present"]
        ],
        "reason_counts": dict(Counter(reason for row in rows for reason in row["demo_readiness_reasons"])),
        "category_summaries": categories,
    }


def pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "focused_direct_first_line_is_one": abs(float(summary["focused_direct_first_line_rate"]) - 1.0)
        < 1e-9,
        "focused_snippet_marker_is_one": abs(float(summary["focused_snippet_marker_rate"]) - 1.0)
        < 1e-9,
        "directness_improved": float(summary["focused_direct_first_line_rate"])
        > float(summary["legacy_direct_first_line_rate"]),
        "snippet_focus_improved": float(summary["focused_snippet_marker_rate"])
        > float(summary["legacy_snippet_marker_rate"]),
        "demo_ready_is_one": abs(float(summary["demo_ready_rate"]) - 1.0) < 1e-9,
        "evidence_support_is_one": abs(float(summary["answerable_evidence_support_rate"]) - 1.0)
        < 1e-9,
        "unsupported_empty_is_one": abs(float(summary["unsupported_empty_selection_rate"]) - 1.0)
        < 1e-9,
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    summary = experiment["summary"]
    passed = experiment["pass_summary"]
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Overall passed: `{passed['passed']}`",
        "",
        "## Summary",
        "",
        "| Metric | Legacy start-snippet | Focused answer |",
        "| --- | ---: | ---: |",
        f"| Direct first-line rate | {summary['legacy_direct_first_line_rate']:.3f} | {summary['focused_direct_first_line_rate']:.3f} |",
        f"| Snippet expected-marker rate | {summary['legacy_snippet_marker_rate']:.3f} | {summary['focused_snippet_marker_rate']:.3f} |",
        f"| Avg first-line length | {summary['avg_legacy_first_line_len']:.1f} | {summary['avg_focused_first_line_len']:.1f} |",
        "",
        "## Guardrail Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Demo-ready | {summary['demo_ready_rate']:.3f} |",
        f"| Answerable evidence support | {summary['answerable_evidence_support_rate']:.3f} |",
        f"| Answerable top-1 support | {summary['answerable_top1_support_rate']:.3f} |",
        f"| Answer term present | {summary['answer_term_present_rate']:.3f} |",
        f"| Unsupported empty selection | {summary['unsupported_empty_selection_rate']:.3f} |",
        f"| Avg latency sec | {summary['avg_latency_sec']:.2f} |",
        f"| Max latency sec | {summary['max_latency_sec']:.2f} |",
        "",
        "## Pass Checks",
        "",
        "| Check | Passed |",
        "| --- | ---: |",
    ]
    for key, value in passed["checks"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Category Summary",
            "",
            "| Category | Rows | Direct first-line | Snippet marker | Failed IDs |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for category, row in summary["category_summaries"].items():
        lines.append(
            f"| {category} | {row['row_count']} | {row['focused_direct_first_line_rate']:.3f} | {row['focused_snippet_marker_rate']:.3f} | {row['failed_ids']} |"
        )
    lines.extend(
        [
            "",
            "## Row Comparisons",
            "",
            "| ID | Legacy marker | Focused marker | Focused first line | Focused snippet preview |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for row in experiment["rows"]:
        if not row["answerable"]:
            continue
        lines.append(
            "| {id} | {legacy_marker} | {focused_marker} | {direct} | {snippet} |".format(
                id=row["id"],
                legacy_marker=row["legacy_snippet_marker_present"],
                focused_marker=row["focused_snippet_marker_present"],
                direct=row["focused_direct_first_line"],
                snippet=row["focused_snippet_preview"].replace("|", "\\|"),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v67 keeps retrieval, selected evidence, and safety gates fixed, then changes only answer presentation.",
            "- The legacy answer often buried the actual answer and displayed the beginning of a long chunk rather than the relevant local window.",
            "- The focused answer separates a short answer line from a question-centered evidence snippet, improving demo readability without relaxing grounding checks.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit direct answer formatting and focused evidence snippets.")
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v67_web_answer_focus_audit")
    parser.add_argument("--experiment-id", default="linear_axiom_v67_web_answer_focus_audit")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.eval_set)
    outputs = run_rows(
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
    passes = pass_summary(summary)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "metadata_mode": args.metadata_mode,
        "summary": summary,
        "pass_summary": passes,
        "rows": outputs,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", outputs)
    print(markdown_summary(experiment))
    if not args.allow_fail and not passes["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
