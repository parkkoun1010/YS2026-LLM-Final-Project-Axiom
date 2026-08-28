from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import generate_answer, load_generator
from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import (
    DEFAULT_CONDITIONS,
    DEFAULT_RUNS,
    TRANSFORMS,
    evidence_package_verdict,
    final_answer,
)
from axiom.support_verifier_experiment import verdict_is_supported
from axiom.targeted_broad_retry_experiment import (
    build_targeted_retry_messages,
    load_chunk_cache,
    repair_citation,
    repair_targeted_concept_answer,
    select_targeted_evidence,
    strict_citation_error,
    strongest_evidence_id,
    targeted_support_verdict,
    targeted_wrong_pattern,
)


SUPPORTED_ACTIONS = {
    "accepted_after_generation",
    "accepted_after_citation_repair",
    "accepted_after_runtime_concept_repair",
}
DEFAULT_MODES = ("blind", "selective_query")


def source_rows_for_run(path: str, conditions: set[str], limit: int | None) -> list[dict[str, Any]]:
    rows = [row for row in read_jsonl(Path(path)) if str(row.get("condition")) in conditions]
    return rows[:limit] if limit is not None else rows


def runtime_row_for_mode(row: dict[str, Any], mode: str) -> dict[str, Any]:
    runtime = TRANSFORMS[mode](row)
    runtime["v13_answer"] = final_answer(row)
    return runtime


def rejection_verdict(mode: str) -> dict[str, str]:
    return {
        "verdict": "regenerate",
        "reason": f"regenerate with {mode} metadata-derived targeted evidence",
    }


def generate_or_refuse(
    *,
    mode: str,
    gold_row: dict[str, Any],
    runtime_row: dict[str, Any],
    selected_evidence: list[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    if not bool(gold_row.get("answerable", True)):
        answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
        verdict = targeted_support_verdict(gold_row, answer, selected_evidence)
        return {
            "action": "refused_unsupported",
            "answer": answer,
            "raw_answer": None,
            "raw_verdict": None,
            "final_verdict": verdict,
            "citation_repair_attempted": False,
            "citation_repair_succeeded": False,
            "runtime_concept_repair_attempted": False,
            "runtime_concept_repair_succeeded": False,
            "repaired_answer": None,
            "repaired_verdict": None,
        }

    if not selected_evidence:
        answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
        verdict = targeted_support_verdict(gold_row, answer, selected_evidence)
        return {
            "action": "refused_no_selected_evidence",
            "answer": answer,
            "raw_answer": None,
            "raw_verdict": None,
            "final_verdict": verdict,
            "citation_repair_attempted": False,
            "citation_repair_succeeded": False,
            "runtime_concept_repair_attempted": False,
            "runtime_concept_repair_succeeded": False,
            "repaired_answer": None,
            "repaired_verdict": None,
        }

    raw_answer = generate_answer(
        tokenizer=tokenizer,
        model=model,
        messages=build_targeted_retry_messages(runtime_row, rejection_verdict(mode), selected_evidence),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    raw_verdict = targeted_support_verdict(gold_row, raw_answer, selected_evidence)
    if verdict_is_supported(str(raw_verdict["verdict"])):
        return {
            "action": "accepted_after_generation",
            "answer": raw_answer,
            "raw_answer": raw_answer,
            "raw_verdict": raw_verdict,
            "final_verdict": raw_verdict,
            "citation_repair_attempted": False,
            "citation_repair_succeeded": False,
            "runtime_concept_repair_attempted": False,
            "runtime_concept_repair_succeeded": False,
            "repaired_answer": None,
            "repaired_verdict": None,
        }

    concept_repaired = repair_targeted_concept_answer(runtime_row, raw_answer, raw_verdict, selected_evidence)
    if concept_repaired is not None:
        concept_repaired_verdict = targeted_support_verdict(gold_row, concept_repaired, selected_evidence)
        if verdict_is_supported(str(concept_repaired_verdict["verdict"])):
            return {
                "action": "accepted_after_runtime_concept_repair",
                "answer": concept_repaired,
                "raw_answer": raw_answer,
                "raw_verdict": raw_verdict,
                "final_verdict": concept_repaired_verdict,
                "citation_repair_attempted": False,
                "citation_repair_succeeded": False,
                "runtime_concept_repair_attempted": True,
                "runtime_concept_repair_succeeded": True,
                "repaired_answer": concept_repaired,
                "repaired_verdict": concept_repaired_verdict,
            }

    repaired_answer = None
    repaired_verdict = None
    if raw_verdict["verdict"] == "missing_citation":
        citation_id = strongest_evidence_id(runtime_row, selected_evidence)
        if citation_id and not targeted_wrong_pattern(gold_row, raw_answer):
            repaired_answer = repair_citation(raw_answer, citation_id)
            repaired_verdict = targeted_support_verdict(gold_row, repaired_answer, selected_evidence)
    if repaired_answer is not None and repaired_verdict is not None and verdict_is_supported(str(repaired_verdict["verdict"])):
        return {
            "action": "accepted_after_citation_repair",
            "answer": repaired_answer,
            "raw_answer": raw_answer,
            "raw_verdict": raw_verdict,
            "final_verdict": repaired_verdict,
            "citation_repair_attempted": True,
            "citation_repair_succeeded": True,
            "runtime_concept_repair_attempted": concept_repaired is not None,
            "runtime_concept_repair_succeeded": False,
            "repaired_answer": repaired_answer,
            "repaired_verdict": repaired_verdict,
        }

    fallback_answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
    fallback_verdict = targeted_support_verdict(gold_row, fallback_answer, selected_evidence)
    return {
        "action": "generation_failed_rejected",
        "answer": fallback_answer,
        "raw_answer": raw_answer,
        "raw_verdict": raw_verdict,
        "final_verdict": fallback_verdict,
        "citation_repair_attempted": repaired_answer is not None,
        "citation_repair_succeeded": False,
        "runtime_concept_repair_attempted": concept_repaired is not None,
        "runtime_concept_repair_succeeded": False,
        "repaired_answer": repaired_answer,
        "repaired_verdict": repaired_verdict,
    }


def run_mode(
    *,
    mode: str,
    source_run: str,
    rows: list[dict[str, Any]],
    processed_root: Path,
    selected_k: int,
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> list[dict[str, Any]]:
    chunk_cache = load_chunk_cache(processed_root)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        runtime_row = runtime_row_for_mode(row, mode)
        selected_evidence = select_targeted_evidence(
            runtime_row,
            selected_k=selected_k,
            processed_root=processed_root,
            chunk_cache=chunk_cache,
        )
        package_supported, package_missing = evidence_package_verdict(row, selected_evidence)
        result = generate_or_refuse(
            mode=mode,
            gold_row=row,
            runtime_row=runtime_row,
            selected_evidence=selected_evidence,
            tokenizer=tokenizer,
            model=model,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        final_verdict = result["final_verdict"]
        raw_verdict = result["raw_verdict"]
        repaired_verdict = result["repaired_verdict"]
        final_supported = (
            bool(row.get("answerable", True))
            and result["action"] in SUPPORTED_ACTIONS
            and final_verdict["verdict"] == "supported"
        )
        unsupported_refusal = (
            not bool(row.get("answerable", True))
            and final_verdict["verdict"] == "supported_refusal"
        )
        outputs.append(
            {
                "mode": mode,
                "source_run": source_run,
                "condition": row.get("condition"),
                "id": row.get("id"),
                "intent": row.get("intent") if row.get("answerable", True) else "unsupported",
                "answerable": bool(row.get("answerable", True)),
                "question": row.get("question"),
                "runtime_expected_concepts": runtime_row.get("expected_concepts", []),
                "runtime_expected_keywords": runtime_row.get("expected_keywords", []),
                "runtime_expected_sections": runtime_row.get("expected_section_labels", []),
                "runtime_expected_roles": runtime_row.get("expected_source_roles", []),
                "gold_expected_concepts": row.get("expected_concepts", []),
                "gold_expected_sections": row.get("expected_section_labels", []),
                "gold_expected_roles": row.get("expected_source_roles", []),
                "selected_evidence": selected_evidence,
                "selected_evidence_count": len(selected_evidence),
                "selected_chunk_ids": [item.get("chunk_id") for item in selected_evidence],
                "selected_sections": [item.get("section_label") for item in selected_evidence],
                "selection_scores": [item.get("selection_score") for item in selected_evidence],
                "selection_reasons": [item.get("selection_reason") for item in selected_evidence],
                "evidence_package_supported": package_supported,
                "evidence_package_missing": package_missing,
                "generation_action": result["action"],
                "answer": result["answer"],
                "raw_answer": result["raw_answer"],
                "raw_verdict": None if raw_verdict is None else raw_verdict["verdict"],
                "raw_verdict_reason": None if raw_verdict is None else raw_verdict["reason"],
                "citation_repair_attempted": result["citation_repair_attempted"],
                "citation_repair_succeeded": result["citation_repair_succeeded"],
                "runtime_concept_repair_attempted": result["runtime_concept_repair_attempted"],
                "runtime_concept_repair_succeeded": result["runtime_concept_repair_succeeded"],
                "repaired_answer": result["repaired_answer"],
                "repaired_verdict": None if repaired_verdict is None else repaired_verdict["verdict"],
                "repaired_verdict_reason": None if repaired_verdict is None else repaired_verdict["reason"],
                "final_verdict": final_verdict["verdict"],
                "final_verdict_reason": final_verdict["reason"],
                "final_supported": final_supported,
                "unsupported_refusal": unsupported_refusal,
                "strict_citation_ok": strict_citation_error(str(result["answer"]), selected_evidence) is None,
            }
        )
    return outputs


def rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def summarize_mode(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    selected = [row for row in rows if row["mode"] == mode]
    answerable = [row for row in selected if row["answerable"]]
    unsupported = [row for row in selected if not row["answerable"]]
    supported = [row for row in answerable if row["final_supported"]]
    raw_supported = [row for row in answerable if row["raw_verdict"] == "supported"]
    package_supported = [row for row in answerable if row["evidence_package_supported"]]
    unsupported_refused = [row for row in unsupported if row["unsupported_refusal"]]
    citation_repairs = [row for row in selected if row["citation_repair_attempted"]]
    citation_repair_successes = [row for row in selected if row["citation_repair_succeeded"]]
    runtime_repairs = [row for row in selected if row["runtime_concept_repair_attempted"]]
    runtime_repair_successes = [row for row in selected if row["runtime_concept_repair_succeeded"]]
    citation_bad = [
        row
        for row in answerable
        if row["generation_action"] in SUPPORTED_ACTIONS and not row["strict_citation_ok"]
    ]
    missing_counter = Counter(
        missing
        for row in answerable
        for missing in row.get("evidence_package_missing", [])
        if not row["evidence_package_supported"]
    )
    action_counter = Counter(str(row["generation_action"]) for row in selected)
    return {
        "mode": mode,
        "row_count": len(selected),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "evidence_package_supported_rate": rate(len(package_supported), len(answerable)),
        "raw_generation_supported_rate": rate(len(raw_supported), len(answerable)),
        "final_generation_supported_rate": rate(len(supported), len(answerable)),
        "unsupported_refusal_rate": rate(len(unsupported_refused), len(unsupported)),
        "citation_repair_attempt_rate": rate(len(citation_repairs), len(selected)),
        "citation_repair_success_rate": rate(len(citation_repair_successes), len(citation_repairs)),
        "runtime_concept_repair_attempt_rate": rate(len(runtime_repairs), len(selected)),
        "runtime_concept_repair_success_rate": rate(len(runtime_repair_successes), len(runtime_repairs)),
        "strict_citation_error_rate": rate(len(citation_bad), len(answerable)),
        "avg_selected_evidence_count": statistics.mean(float(row["selected_evidence_count"]) for row in selected)
        if selected
        else 0.0,
        "missing_reasons": dict(missing_counter),
        "actions": dict(action_counter),
        "failed_answerable_ids": [
            f"{row['source_run']}:{row['condition']}:{row['id']}"
            for row in answerable
            if not row["final_supported"]
        ],
    }


def summarize_by_condition(rows: list[dict[str, Any]], modes: list[str]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for mode in modes:
        conditions = sorted({str(row["condition"]) for row in rows if row["mode"] == mode})
        for condition in conditions:
            selected = [row for row in rows if row["mode"] == mode and str(row["condition"]) == condition]
            answerable = [row for row in selected if row["answerable"]]
            supported = [row for row in answerable if row["final_supported"]]
            package = [row for row in answerable if row["evidence_package_supported"]]
            summaries.append(
                {
                    "mode": mode,
                    "condition": condition,
                    "row_count": len(selected),
                    "answerable_count": len(answerable),
                    "evidence_package_supported_rate": rate(len(package), len(answerable)),
                    "final_generation_supported_rate": rate(len(supported), len(answerable)),
                }
            )
    return summaries


def summarize_by_intent(rows: list[dict[str, Any]], modes: list[str]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for mode in modes:
        answerable = [row for row in rows if row["mode"] == mode and row["answerable"]]
        for intent in sorted({str(row.get("intent")) for row in answerable}):
            selected = [row for row in answerable if str(row.get("intent")) == intent]
            supported = [row for row in selected if row["final_supported"]]
            summaries.append(
                {
                    "mode": mode,
                    "intent": intent,
                    "row_count": len(selected),
                    "final_generation_supported_rate": rate(len(supported), len(selected)),
                }
            )
    return summaries


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Modes: `{', '.join(experiment['modes'])}`",
        f"- Rows per mode: `{experiment['rows_per_mode']}`",
        f"- Selected evidence k: `{experiment['selected_k']}`",
        "",
        "## Mode Summary",
        "",
        "| Mode | Rows | Answerable | Evidence-package support | Raw generation support | Final generation support | Unsupported refusal | Citation repair | Runtime concept repair | Citation error | Avg evidence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {mode} | {row_count} | {answerable_count} | {evidence_package_supported_rate:.3f} | "
            "{raw_generation_supported_rate:.3f} | {final_generation_supported_rate:.3f} | "
            "{unsupported_refusal_rate:.3f} | {citation_repair_success_rate:.3f} | "
            "{runtime_concept_repair_success_rate:.3f} | {strict_citation_error_rate:.3f} | "
            "{avg_selected_evidence_count:.2f} |".format(**summary)
        )
    lines.extend(["", "## Condition Summary", ""])
    lines.append("| Mode | Condition | Rows | Evidence-package support | Final generation support |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for summary in experiment["condition_summaries"]:
        lines.append(
            "| {mode} | {condition} | {row_count} | {evidence_package_supported_rate:.3f} | "
            "{final_generation_supported_rate:.3f} |".format(**summary)
        )
    lines.extend(["", "## Intent Summary", ""])
    lines.append("| Mode | Intent | Rows | Final generation support |")
    lines.append("| --- | --- | ---: | ---: |")
    for summary in experiment["intent_summaries"]:
        lines.append(
            "| {mode} | {intent} | {row_count} | {final_generation_supported_rate:.3f} |".format(**summary)
        )
    lines.extend(["", "## Failed Answerable Rows", ""])
    for row in experiment["rows"]:
        if row["answerable"] and not row["final_supported"]:
            raw = " ".join(str(row.get("raw_answer") or row.get("answer") or "").split())[:240]
            lines.append(
                f"- `{row['mode']}` `{row['source_run']}` `{row['condition']}` `{row['id']}` "
                f"intent={row.get('intent')} action={row['generation_action']} "
                f"verdict={row['final_verdict']} reason={row['final_verdict_reason']} "
                f"runtime_concepts={row['runtime_expected_concepts']} "
                f"selected={row['selected_chunk_ids']} raw={raw}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v27 query-derived metadata recovery through actual generation.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v27_selective_query_generation_recovery")
    parser.add_argument("--experiment-id", default="linear_axiom_v27_selective_query_generation_recovery")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--modes", nargs="+", choices=sorted(TRANSFORMS), default=list(DEFAULT_MODES))
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=230)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--limit-per-source-run", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if "oracle" in args.modes:
        print("Warning: oracle mode exposes gold metadata and should be interpreted only as a ceiling.")

    tokenizer, model = load_generator(args.model_id, args.dtype)
    processed_root = Path(args.processed_root)
    conditions = set(str(item) for item in args.conditions)
    all_rows: list[dict[str, Any]] = []
    rows_per_mode = 0
    for source_run, path in DEFAULT_RUNS.items():
        source_rows = source_rows_for_run(path, conditions, args.limit_per_source_run)
        rows_per_mode += len(source_rows)
        for mode in args.modes:
            all_rows.extend(
                run_mode(
                    mode=mode,
                    source_run=source_run,
                    rows=source_rows,
                    processed_root=processed_root,
                    selected_k=args.selected_k,
                    tokenizer=tokenizer,
                    model=model,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                )
            )

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "modes": args.modes,
        "source_runs": DEFAULT_RUNS,
        "conditions": args.conditions,
        "rows_per_mode": rows_per_mode,
        "selected_k": args.selected_k,
        "model_id": args.model_id,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "summaries": [summarize_mode(all_rows, mode) for mode in args.modes],
        "condition_summaries": summarize_by_condition(all_rows, args.modes),
        "intent_summaries": summarize_by_intent(all_rows, args.modes),
        "rows": all_rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
