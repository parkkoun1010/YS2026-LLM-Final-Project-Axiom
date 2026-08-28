from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import section_matches
from axiom.io import read_jsonl, write_jsonl
from axiom.localized_alias_induction_experiment import (
    metadata_from_concepts,
    query_signal_concepts,
    refine_concepts_for_question,
)
from axiom.metadata_ablation_experiment import evidence_package_verdict
from axiom.targeted_broad_retry_experiment import strict_citation_error
from axiom.web_app import (
    DEFAULT_PROCESSED_ROOT,
    DEFAULT_SEARCH_INDEX,
    build_chunk_concept_registry,
    extract_semantic_block_target,
    extractive_answer,
    get_retriever,
    get_seeded_registry,
    runtime_row_for_question,
    select_web_evidence,
)


DEFAULT_EVAL_SET = "axiom/data/eval_sets/linear_algebra_v84_broad_concept_bridge_v0.jsonl"
STRATEGIES = ("query_signal_only", "broad_chunk_bridge")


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
    if len(line) < 40 and not any(ord(char) > 127 for char in line):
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


def baseline_runtime_for_question(
    question: str,
    retrieved: list[dict[str, Any]],
    *,
    processed_root: str,
) -> dict[str, Any]:
    base = {
        "id": "interactive",
        "task": "qa",
        "intent": "interactive",
        "answerable": True,
        "question": question,
        "evidence": retrieved,
        "selected_evidence": [],
        "v13_answer": "",
    }
    concepts = refine_concepts_for_question(query_signal_concepts(question), question)
    runtime = metadata_from_concepts(
        base,
        concepts=concepts,
        seeded_registry=get_seeded_registry(processed_root),
    )
    semantic_target = extract_semantic_block_target(question)
    if semantic_target:
        runtime["expected_semantic_block"] = semantic_target
    runtime["id"] = "interactive"
    runtime["task"] = "qa"
    runtime["intent"] = "interactive"
    runtime["answerable"] = True
    runtime["question"] = question
    runtime["evidence"] = retrieved
    runtime["selected_evidence"] = []
    runtime["v13_answer"] = ""
    runtime["metadata_mode"] = "query_signal_only"
    return runtime


def runtime_for_strategy(
    *,
    strategy: str,
    question: str,
    retrieved: list[dict[str, Any]],
    processed_root: str,
    alias_dtype: str,
) -> dict[str, Any]:
    if strategy == "query_signal_only":
        return baseline_runtime_for_question(question, retrieved, processed_root=processed_root)
    if strategy == "broad_chunk_bridge":
        return runtime_row_for_question(
            question,
            "query_signal_guard",
            retrieved,
            processed_root=processed_root,
            alias_dtype=alias_dtype,
        )
    raise ValueError(f"Unknown strategy: {strategy}")


def run_strategy(
    *,
    rows: list[dict[str, Any]],
    strategy: str,
    processed_root: str,
    index_name: str,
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
        runtime = runtime_for_strategy(
            strategy=strategy,
            question=question,
            retrieved=retrieved,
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
        answerable = bool(row.get("answerable", True))
        package_supported, package_missing = evidence_package_verdict(row, selected)
        lead_ok, lead_reasons = explanatory_first_line(row, answer)
        citation_error = strict_citation_error(answer, selected)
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
                "strategy": strategy,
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


def summarize_strategy(rows: list[dict[str, Any]]) -> dict[str, Any]:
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
        "answerable_selected_rate": sum(1 for row in answerable if row["selected_chunk_ids"]) / len(answerable)
        if answerable
        else 0.0,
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
        "answerable_refused_ids": [
            str(row["id"]) for row in answerable if "no_selected_evidence" in row["demo_readiness_reasons"]
        ],
        "reason_counts": dict(Counter(reason for row in rows for reason in row["demo_readiness_reasons"])),
    }


def summarize_by_strategy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for strategy in STRATEGIES:
        output[strategy] = summarize_strategy([row for row in rows if row["strategy"] == strategy])
    return output


def paired_improvements(rows: list[dict[str, Any]]) -> dict[str, Any]:
    paired: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        paired[str(row["id"])][str(row["strategy"])] = row
    recovered_selection: list[str] = []
    recovered_demo: list[str] = []
    changed_top1: list[dict[str, Any]] = []
    for row_id, by_strategy in paired.items():
        baseline = by_strategy.get("query_signal_only")
        bridge = by_strategy.get("broad_chunk_bridge")
        if not baseline or not bridge or not bridge.get("answerable"):
            continue
        if not baseline.get("selected_chunk_ids") and bridge.get("selected_chunk_ids"):
            recovered_selection.append(row_id)
        if not baseline.get("demo_ready") and bridge.get("demo_ready"):
            recovered_demo.append(row_id)
        if baseline.get("top1_section") != bridge.get("top1_section"):
            changed_top1.append(
                {
                    "id": row_id,
                    "baseline_top1": baseline.get("top1_section"),
                    "bridge_top1": bridge.get("top1_section"),
                }
            )
    return {
        "recovered_selection_ids": recovered_selection,
        "recovered_demo_ready_ids": recovered_demo,
        "changed_top1_sections": changed_top1,
    }


def category_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for strategy in STRATEGIES:
        strategy_rows = [row for row in rows if row["strategy"] == strategy]
        for category in sorted({str(row["audit_category"]) for row in strategy_rows}):
            subset = [row for row in strategy_rows if row["audit_category"] == category]
            answerable = [row for row in subset if row["answerable"]]
            output[f"{strategy}:{category}"] = {
                "row_count": len(subset),
                "demo_ready_rate": rate(subset, "demo_ready"),
                "selected_rate": sum(1 for row in answerable if row["selected_chunk_ids"]) / len(answerable)
                if answerable
                else 0.0,
                "evidence_support_rate": rate(answerable, "evidence_package_supported"),
                "failed_ids": [str(row["id"]) for row in subset if not row["demo_ready"]],
            }
    return output


def build_pass_summary(summaries: dict[str, Any], improvements: dict[str, Any]) -> dict[str, Any]:
    baseline = summaries["query_signal_only"]
    bridge = summaries["broad_chunk_bridge"]
    checks = {
        "bridge_answerable_selected_is_one": bridge["answerable_selected_rate"] == 1.0,
        "bridge_evidence_support_is_one": bridge["answerable_evidence_support_rate"] == 1.0,
        "bridge_explanatory_first_line_is_one": bridge["answerable_explanatory_first_line_rate"] == 1.0,
        "bridge_unsupported_empty_is_one": bridge["unsupported_empty_selection_rate"] == 1.0,
        "bridge_citation_clean_is_one": bridge["citation_clean_rate"] == 1.0,
        "bridge_improves_selection_over_baseline": bridge["answerable_selected_rate"]
        > baseline["answerable_selected_rate"],
        "bridge_recovers_at_least_four_refused_queries": len(improvements["recovered_selection_ids"]) >= 4,
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    summaries = experiment["strategy_summaries"]
    improvements = experiment["paired_improvements"]
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Broad chunk registry concepts: `{experiment['broad_chunk_registry_concept_count']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        "",
        "## Strategy Summary",
        "",
        "| Strategy | selected | evidence | lead | top1 section | unsupported empty | demo-ready | warm latency | failed ids |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for strategy in STRATEGIES:
        summary = summaries[strategy]
        lines.append(
            "| {strategy} | {selected:.3f} | {support:.3f} | {lead:.3f} | {section:.3f} | {unsupported:.3f} | {demo:.3f} | {latency:.2f}s | {failed} |".format(
                strategy=strategy,
                selected=summary["answerable_selected_rate"],
                support=summary["answerable_evidence_support_rate"],
                lead=summary["answerable_explanatory_first_line_rate"],
                section=summary["top1_section_match_rate"],
                unsupported=summary["unsupported_empty_selection_rate"],
                demo=summary["demo_ready_rate"],
                latency=summary["warm_avg_latency_sec"],
                failed=", ".join(summary["failed_ids"]) or "-",
            )
        )
    lines.extend(
        [
            "",
            "## Pairwise Recovery",
            "",
            f"- Selection recovered: `{len(improvements['recovered_selection_ids'])}` rows",
            f"- Demo-ready recovered: `{len(improvements['recovered_demo_ready_ids'])}` rows",
            f"- Recovered selection ids: `{', '.join(improvements['recovered_selection_ids']) or '-'}`",
            "",
            "## Bridge Rows",
            "",
            "| ID | category | concepts | top1 | first line | reasons |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    bridge_rows = [row for row in experiment["rows"] if row["strategy"] == "broad_chunk_bridge"]
    for row in bridge_rows:
        lines.append(
            "| {id} | {category} | {concepts} | {top1} | {first} | {reasons} |".format(
                id=row["id"],
                category=row["audit_category"],
                concepts=", ".join(str(item) for item in row["runtime_concepts"]) or "-",
                top1=row["top1_section"] or "-",
                first=str(row["first_line"]).replace("|", "\\|")[:240],
                reasons=row["demo_readiness_reasons"] or "-",
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v84 isolates a query-to-structure coverage bottleneck: the old query-signal path refused ordinary concept questions whose concepts were already present in chunk-level structure metadata.",
            "- The broad bridge promotes chunk-level concepts such as rank, linear operator, inner product, span, and orthonormal into the runtime query registry.",
            "- This is a structure improvement, not a generator swap: the answer path remains citation-grounded and local.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare query-signal-only QA with broad chunk concept bridge QA.")
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=24)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1600)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v84_broad_concept_bridge")
    parser.add_argument("--experiment-id", default="linear_axiom_v84_broad_concept_bridge")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_rows: list[dict[str, Any]] = []
    rows = read_jsonl(args.eval_set)
    for strategy in STRATEGIES:
        all_rows.extend(
            run_strategy(
                rows=rows,
                strategy=strategy,
                processed_root=args.processed_root,
                index_name=args.index_name,
                alias_dtype=args.alias_dtype,
                top_k=args.top_k,
                selected_k=args.selected_k,
                max_chars_per_candidate=args.max_chars_per_candidate,
            )
        )
    strategy_summaries = summarize_by_strategy(all_rows)
    improvements = paired_improvements(all_rows)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "broad_chunk_registry_concept_count": len(build_chunk_concept_registry(args.processed_root)),
        "strategy_summaries": strategy_summaries,
        "paired_improvements": improvements,
        "category_summaries": category_summary(all_rows),
        "pass_summary": build_pass_summary(strategy_summaries, improvements),
        "rows": all_rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    print(markdown_summary(experiment))
    if not args.allow_fail and not experiment["pass_summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
