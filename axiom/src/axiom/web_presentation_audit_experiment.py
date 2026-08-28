from __future__ import annotations

import argparse
import json
import statistics
import time
import unicodedata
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
    get_chunk_cache,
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


DISPLAY_NOISE_LIMIT = 1100
LIGATURES = ("\ufb00", "\ufb01", "\ufb02", "\ufb03", "\ufb04")


def raw_compact_text(text: str, limit: int) -> str:
    normalized = " ".join(str(text).split())
    if len(normalized) <= limit:
        return normalized
    return normalized[:limit].rstrip() + "..."


def raw_extractive_answer(question: str, runtime_row: dict[str, Any], evidence: list[dict[str, Any]]) -> str:
    if not evidence:
        return "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"

    cited = evidence[0]
    concepts = [str(item) for item in runtime_row.get("expected_concepts", [])]
    section = cited.get("section_label")
    title = cited.get("section_title")
    snippet = raw_compact_text(evidence_text(cited), 520)
    citation = f"[{cited.get('evidence_id')}]"
    if any("\uac00" <= ch <= "\ud7a3" for ch in question):
        concept_text = ", ".join(concepts) if concepts else "검색된 근거"
        location = f"Section {section} {title or ''}".strip() if section else "선택된 근거"
        return (
            f"답변: 이 질문은 `{concept_text}`와 관련이 있으며, 가장 강한 근거는 {location}입니다. "
            f"근거 내용은 다음과 같습니다: {snippet} {citation}\n"
            f"Citations: {citation}"
        )
    concept_text = ", ".join(concepts) if concepts else "the retrieved evidence"
    location = f"Section {section} {title or ''}".strip() if section else "the selected evidence"
    return (
        f"Answer: This question is grounded in {concept_text}; the strongest support is {location}. "
        f"Evidence excerpt: {snippet} {citation}\n"
        f"Citations: {citation}"
    )


def control_chars(text: str) -> list[str]:
    return [
        ch
        for ch in str(text)
        if unicodedata.category(ch).startswith("C") and ch not in "\n\t"
    ]


def display_noise_counts(text: str) -> dict[str, int]:
    return {
        "control_char_count": len(control_chars(text)),
        "replacement_char_count": str(text).count("\ufffd"),
        "ligature_count": sum(str(text).count(item) for item in LIGATURES),
    }


def display_noise_reasons(answer: str, evidence_preview: str) -> list[str]:
    reasons: list[str] = []
    answer_counts = display_noise_counts(answer)
    evidence_counts = display_noise_counts(evidence_preview)
    for key, value in answer_counts.items():
        if value:
            reasons.append(f"answer_{key}:{value}")
    for key, value in evidence_counts.items():
        if value:
            reasons.append(f"evidence_{key}:{value}")
    if len(answer) > DISPLAY_NOISE_LIMIT:
        reasons.append(f"answer_too_long:{len(answer)}")
    lines = [line.strip() for line in str(answer).splitlines() if line.strip()]
    if not lines or not lines[-1].lower().startswith("citations:"):
        reasons.append("citation_line_not_last")
    return reasons


def presentation_ready(demo_ready: bool, answer: str, evidence_preview: str) -> tuple[bool, list[str]]:
    reasons = display_noise_reasons(answer, evidence_preview)
    if not demo_ready:
        reasons.append("not_demo_ready")
    return (not reasons), reasons


def escaped_preview(text: str, limit: int = 260) -> str:
    compact = raw_compact_text(text, limit)
    return compact.encode("unicode_escape", errors="backslashreplace").decode("ascii")


def chunk_text_lookup(processed_root: str) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for chunks in get_chunk_cache(processed_root).values():
        for chunk in chunks:
            chunk_id = str(chunk.get("chunk_id"))
            if chunk_id and chunk_id not in lookup:
                lookup[chunk_id] = chunk
    return lookup


def raw_selected_evidence(selected: list[dict[str, Any]], lookup: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    raw_items: list[dict[str, Any]] = []
    for item in selected:
        copied = dict(item)
        chunk = lookup.get(str(item.get("chunk_id")))
        if chunk is not None:
            copied["text"] = chunk.get("text", copied.get("text", ""))
        raw_items.append(copied)
    return raw_items


def evidence_preview(selected: list[dict[str, Any]], *, sanitized: bool) -> str:
    pieces: list[str] = []
    for item in selected:
        text = evidence_text(item)
        snippet = compact_text(text, 260) if sanitized else raw_compact_text(text, 260)
        pieces.append(f"{item.get('evidence_id')} {item.get('chunk_id')}: {snippet}")
    return "\n".join(pieces)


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
    raw_lookup = chunk_text_lookup(processed_root)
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
        raw_selected = raw_selected_evidence(selected, raw_lookup)
        raw_answer = raw_extractive_answer(question, runtime, raw_selected)
        sanitized_answer = extractive_answer(question, runtime, selected)
        raw_evidence_preview = evidence_preview(raw_selected, sanitized=False)
        sanitized_evidence_preview = evidence_preview(selected, sanitized=True)

        package_supported, package_missing = evidence_package_verdict(row, selected)
        top1_ok, top1_missing = top1_supported(row, selected)
        raw_citation_error = strict_citation_error(raw_answer, selected)
        sanitized_citation_error = strict_citation_error(sanitized_answer, selected)
        raw_demo_ready, raw_demo_reasons = demo_readiness(
            row=row,
            selected=selected,
            answer=raw_answer,
            package_supported=package_supported,
            package_missing=package_missing,
            top1_ok=top1_ok,
            top1_missing=top1_missing,
            citation_error=raw_citation_error,
            runtime=runtime,
        )
        sanitized_demo_ready, sanitized_demo_reasons = demo_readiness(
            row=row,
            selected=selected,
            answer=sanitized_answer,
            package_supported=package_supported,
            package_missing=package_missing,
            top1_ok=top1_ok,
            top1_missing=top1_missing,
            citation_error=sanitized_citation_error,
            runtime=runtime,
        )
        raw_presentation_ready, raw_presentation_reasons = presentation_ready(
            raw_demo_ready, raw_answer, raw_evidence_preview
        )
        sanitized_presentation_ready, sanitized_presentation_reasons = presentation_ready(
            sanitized_demo_ready, sanitized_answer, sanitized_evidence_preview
        )
        raw_noise = display_noise_counts(raw_answer + "\n" + raw_evidence_preview)
        sanitized_noise = display_noise_counts(sanitized_answer + "\n" + sanitized_evidence_preview)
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
                "answer_terms_present": answer_terms_present(row, sanitized_answer),
                "raw_demo_ready": raw_demo_ready,
                "raw_demo_reasons": raw_demo_reasons,
                "sanitized_demo_ready": sanitized_demo_ready,
                "sanitized_demo_reasons": sanitized_demo_reasons,
                "raw_presentation_ready": raw_presentation_ready,
                "raw_presentation_reasons": raw_presentation_reasons,
                "sanitized_presentation_ready": sanitized_presentation_ready,
                "sanitized_presentation_reasons": sanitized_presentation_reasons,
                "raw_display_noise_counts": raw_noise,
                "sanitized_display_noise_counts": sanitized_noise,
                "raw_answer_preview_escaped": escaped_preview(raw_answer),
                "sanitized_answer_preview": raw_compact_text(sanitized_answer, 260),
                "raw_evidence_preview_escaped": escaped_preview(raw_evidence_preview),
                "sanitized_evidence_preview": raw_compact_text(sanitized_evidence_preview, 260),
                "raw_answer": raw_answer,
                "sanitized_answer": sanitized_answer,
                "latency_sec": time.perf_counter() - started,
            }
        )
    return outputs


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def noise_free(row: dict[str, Any], field: str) -> bool:
    counts = row.get(field, {})
    return not any(int(value) for value in counts.values())


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    latencies = [float(row["latency_sec"]) for row in rows]
    categories: dict[str, dict[str, Any]] = {}
    for category in sorted({str(row["audit_category"]) for row in rows}):
        subset = [row for row in rows if row["audit_category"] == category]
        categories[category] = {
            "row_count": len(subset),
            "sanitized_presentation_ready_rate": rate(subset, "sanitized_presentation_ready"),
            "failed_ids": [str(row["id"]) for row in subset if not row["sanitized_presentation_ready"]],
        }
    raw_noise_free_rate = sum(1 for row in rows if noise_free(row, "raw_display_noise_counts")) / len(rows)
    sanitized_noise_free_rate = sum(
        1 for row in rows if noise_free(row, "sanitized_display_noise_counts")
    ) / len(rows)
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "raw_demo_ready_rate": rate(rows, "raw_demo_ready"),
        "sanitized_demo_ready_rate": rate(rows, "sanitized_demo_ready"),
        "raw_presentation_ready_rate": rate(rows, "raw_presentation_ready"),
        "sanitized_presentation_ready_rate": rate(rows, "sanitized_presentation_ready"),
        "raw_display_noise_free_rate": raw_noise_free_rate,
        "sanitized_display_noise_free_rate": sanitized_noise_free_rate,
        "answerable_evidence_support_rate": rate(answerable, "evidence_package_supported"),
        "answerable_top1_support_rate": rate(answerable, "top1_supported"),
        "answer_term_present_rate": rate(answerable, "answer_terms_present"),
        "unsupported_empty_selection_rate": sum(1 for row in unsupported if not row["selected_chunk_ids"]) / len(unsupported)
        if unsupported
        else 0.0,
        "avg_latency_sec": statistics.mean(latencies) if latencies else 0.0,
        "max_latency_sec": max(latencies) if latencies else 0.0,
        "raw_presentation_failed_ids": [str(row["id"]) for row in rows if not row["raw_presentation_ready"]],
        "sanitized_presentation_failed_ids": [
            str(row["id"]) for row in rows if not row["sanitized_presentation_ready"]
        ],
        "display_noise_repaired_ids": [
            str(row["id"])
            for row in rows
            if not noise_free(row, "raw_display_noise_counts")
            and noise_free(row, "sanitized_display_noise_counts")
        ],
        "raw_reason_counts": dict(Counter(reason for row in rows for reason in row["raw_presentation_reasons"])),
        "sanitized_reason_counts": dict(
            Counter(reason for row in rows for reason in row["sanitized_presentation_reasons"])
        ),
        "category_summaries": categories,
    }


def pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "sanitized_presentation_ready_is_one": abs(
            float(summary["sanitized_presentation_ready_rate"]) - 1.0
        )
        < 1e-9,
        "sanitized_display_noise_free_is_one": abs(
            float(summary["sanitized_display_noise_free_rate"]) - 1.0
        )
        < 1e-9,
        "display_noise_improved": float(summary["sanitized_display_noise_free_rate"])
        > float(summary["raw_display_noise_free_rate"]),
        "answerable_evidence_support_is_one": abs(
            float(summary["answerable_evidence_support_rate"]) - 1.0
        )
        < 1e-9,
        "unsupported_empty_selection_is_one": abs(
            float(summary["unsupported_empty_selection_rate"]) - 1.0
        )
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
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Raw presentation-ready | {summary['raw_presentation_ready_rate']:.3f} |",
        f"| Sanitized presentation-ready | {summary['sanitized_presentation_ready_rate']:.3f} |",
        f"| Raw display-noise-free | {summary['raw_display_noise_free_rate']:.3f} |",
        f"| Sanitized display-noise-free | {summary['sanitized_display_noise_free_rate']:.3f} |",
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
            "| Category | Rows | Sanitized presentation-ready | Failed IDs |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for category, row in summary["category_summaries"].items():
        lines.append(
            f"| {category} | {row['row_count']} | {row['sanitized_presentation_ready_rate']:.3f} | {row['failed_ids']} |"
        )
    repaired = [row for row in experiment["rows"] if str(row["id"]) in summary["display_noise_repaired_ids"]]
    lines.extend(
        [
            "",
            "## Display Noise Repairs",
            "",
            "| ID | Category | Raw noise | Sanitized noise | Raw escaped preview | Sanitized preview |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in repaired[:12]:
        lines.append(
            "| {id} | {audit_category} | {raw_noise} | {sanitized_noise} | `{raw}` | {sanitized} |".format(
                id=row["id"],
                audit_category=row["audit_category"],
                raw_noise=row["raw_display_noise_counts"],
                sanitized_noise=row["sanitized_display_noise_counts"],
                raw=row["raw_answer_preview_escaped"],
                sanitized=row["sanitized_answer_preview"].replace("|", "\\|"),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v66 keeps the v65 production root and evidence selector fixed, then audits whether the visible answer/evidence text is presentation-safe.",
            "- Raw parser text contains PDF control glyphs in some formula/matrix snippets even when evidence support is correct.",
            "- The production display sanitizer removes those glyphs without changing selected evidence, citations, or refusal behavior.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit final web answer presentation quality.")
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v66_web_presentation_audit")
    parser.add_argument("--experiment-id", default="linear_axiom_v66_web_presentation_audit")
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
