from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import build_evidence, load_generator, load_run_rows
from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import TRANSFORMS, evidence_package_verdict
from axiom.noisy_generation_experiment import build_noisy_evidence, load_noise_pool
from axiom.query_recovery_generation_experiment import generate_or_refuse
from axiom.targeted_broad_retry_experiment import load_chunk_cache, select_targeted_evidence, strict_citation_error


DEFAULT_CONTEXTS = ("clean", "same_source_noise", "cross_source_noise")
DEFAULT_MODES = ("refined_query",)
SUPPORTED_ACTIONS = {
    "accepted_after_generation",
    "accepted_after_citation_repair",
    "accepted_after_runtime_concept_repair",
}


def load_metadata(eval_set: Path, unsupported_eval_set: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(eval_set) + read_jsonl(unsupported_eval_set)
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for row in rows:
        row_id = str(row["id"])
        if row_id in seen:
            raise ValueError(f"Duplicate row id: {row_id}")
        seen.add(row_id)
        unique.append(row)
    return unique


def retrieval_evidence_for_context(
    *,
    row: dict[str, Any],
    run_row: dict[str, Any] | None,
    context: str,
    processed_root: Path,
    noise_pool: list[dict[str, Any]],
    top_k: int,
    noise_k: int,
    max_chars_per_evidence: int,
) -> list[dict[str, Any]]:
    if context == "clean":
        evidence = build_evidence(
            processed_root=processed_root,
            run_row=run_row,
            top_k=top_k,
            max_chars_per_evidence=max_chars_per_evidence,
        )
        for item in evidence:
            item["noise_type"] = "clean"
        if run_row is not None:
            for item, result in zip(evidence, run_row.get("results", [])[:top_k], strict=False):
                item["concepts"] = result.get("concepts", [])
        return evidence
    if context in {"same_source_noise", "cross_source_noise"}:
        return build_noisy_evidence(
            row=row,
            run_row=run_row,
            context_mode=context,
            processed_root=processed_root,
            noise_pool=noise_pool,
            top_k=top_k,
            noise_k=noise_k,
            max_chars_per_evidence=max_chars_per_evidence,
        )
    raise ValueError(f"Unknown context: {context}")


def runtime_row_for_mode(row: dict[str, Any], mode: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    runtime = TRANSFORMS[mode](row)
    runtime["evidence"] = evidence
    runtime["selected_evidence"] = []
    runtime["v13_answer"] = ""
    return runtime


def run_mode_context(
    *,
    mode: str,
    context: str,
    rows: list[dict[str, Any]],
    run_rows: dict[str, dict[str, Any]],
    processed_root: Path,
    noise_pool: list[dict[str, Any]],
    top_k: int,
    noise_k: int,
    max_chars_per_evidence: int,
    selected_k: int,
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> list[dict[str, Any]]:
    chunk_cache = load_chunk_cache(processed_root)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        row_started = time.perf_counter()
        evidence = retrieval_evidence_for_context(
            row=row,
            run_row=run_rows.get(str(row["id"])),
            context=context,
            processed_root=processed_root,
            noise_pool=noise_pool,
            top_k=top_k,
            noise_k=noise_k,
            max_chars_per_evidence=max_chars_per_evidence,
        )
        runtime_row = runtime_row_for_mode(row, mode, evidence)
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
        answerable = bool(row.get("answerable", True))
        final_supported = (
            answerable
            and result["action"] in SUPPORTED_ACTIONS
            and final_verdict["verdict"] == "supported"
        )
        unsupported_refusal = not answerable and final_verdict["verdict"] == "supported_refusal"
        outputs.append(
            {
                "mode": mode,
                "context": context,
                "id": row.get("id"),
                "intent": row.get("intent") if answerable else "unsupported",
                "answerable": answerable,
                "question": row.get("question"),
                "retrieval_evidence_count": len(evidence),
                "retrieval_evidence_char_count": sum(len(str(item.get("text", ""))) for item in evidence),
                "runtime_expected_concepts": runtime_row.get("expected_concepts", []),
                "runtime_expected_keywords": runtime_row.get("expected_keywords", []),
                "runtime_expected_sections": runtime_row.get("expected_section_labels", []),
                "runtime_expected_roles": runtime_row.get("expected_source_roles", []),
                "gold_expected_concepts": row.get("expected_concepts", []),
                "gold_expected_sections": row.get("expected_section_labels", []),
                "gold_expected_roles": row.get("expected_source_roles", []),
                "selected_evidence": selected_evidence,
                "selected_evidence_count": len(selected_evidence),
                "selected_evidence_char_count": sum(len(str(item.get("text", ""))) for item in selected_evidence),
                "selected_chunk_ids": [item.get("chunk_id") for item in selected_evidence],
                "selected_sections": [item.get("section_label") for item in selected_evidence],
                "selected_roles": [item.get("source_role") for item in selected_evidence],
                "selection_scores": [item.get("selection_score") for item in selected_evidence],
                "selection_reasons": [item.get("selection_reason") for item in selected_evidence],
                "evidence_package_supported": package_supported,
                "evidence_package_missing": package_missing,
                "generation_action": result["action"],
                "answer": result["answer"],
                "answer_char_count": len(str(result["answer"])),
                "raw_answer": result["raw_answer"],
                "raw_answer_char_count": len(str(result["raw_answer"] or "")),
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
                "row_latency_sec": time.perf_counter() - row_started,
            }
        )
    return outputs


def rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def summarize(rows: list[dict[str, Any]], mode: str, context: str) -> dict[str, Any]:
    selected = [row for row in rows if row["mode"] == mode and row["context"] == context]
    answerable = [row for row in selected if row["answerable"]]
    unsupported = [row for row in selected if not row["answerable"]]
    supported = [row for row in answerable if row["final_supported"]]
    raw_supported = [row for row in answerable if row["raw_verdict"] == "supported"]
    package_supported = [row for row in answerable if row["evidence_package_supported"]]
    unsupported_refused = [row for row in unsupported if row["unsupported_refusal"]]
    citation_repairs = [row for row in selected if row["citation_repair_attempted"]]
    citation_repair_successes = [row for row in selected if row["citation_repair_succeeded"]]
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
    return {
        "mode": mode,
        "context": context,
        "row_count": len(selected),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "evidence_package_supported_rate": rate(len(package_supported), len(answerable)),
        "raw_generation_supported_rate": rate(len(raw_supported), len(answerable)),
        "final_generation_supported_rate": rate(len(supported), len(answerable)),
        "unsupported_refusal_rate": rate(len(unsupported_refused), len(unsupported)),
        "citation_repair_attempt_rate": rate(len(citation_repairs), len(selected)),
        "citation_repair_success_rate": rate(len(citation_repair_successes), len(citation_repairs)),
        "strict_citation_error_rate": rate(len(citation_bad), len(answerable)),
        "avg_retrieval_evidence_count": statistics.mean(float(row["retrieval_evidence_count"]) for row in selected)
        if selected
        else 0.0,
        "avg_selected_evidence_count": statistics.mean(float(row["selected_evidence_count"]) for row in selected)
        if selected
        else 0.0,
        "avg_selected_evidence_chars": statistics.mean(float(row.get("selected_evidence_char_count", 0)) for row in selected)
        if selected
        else 0.0,
        "avg_row_latency_sec": statistics.mean(float(row.get("row_latency_sec", 0)) for row in selected) if selected else 0.0,
        "p95_row_latency_sec": sorted(float(row.get("row_latency_sec", 0)) for row in selected)[
            max(0, int(len(selected) * 0.95) - 1)
        ]
        if selected
        else 0.0,
        "missing_reasons": dict(missing_counter),
        "failed_answerable_ids": [str(row["id"]) for row in answerable if not row["final_supported"]],
    }


def summarize_by_intent(rows: list[dict[str, Any]], modes: list[str], contexts: list[str]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for mode in modes:
        for context in contexts:
            answerable = [row for row in rows if row["mode"] == mode and row["context"] == context and row["answerable"]]
            for intent in sorted({str(row.get("intent")) for row in answerable}):
                selected = [row for row in answerable if str(row.get("intent")) == intent]
                supported = [row for row in selected if row["final_supported"]]
                summaries.append(
                    {
                        "mode": mode,
                        "context": context,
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
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Unsupported eval set: `{experiment['unsupported_eval_set']}`",
        f"- Retrieval run dir: `{experiment['retrieval_run_dir']}`",
        f"- Modes: `{', '.join(experiment['modes'])}`",
        f"- Contexts: `{', '.join(experiment['contexts'])}`",
        "",
        "## Summary",
        "",
        "| Mode | Context | Rows | Answerable | Evidence support | Raw generation | Final generation | Unsupported refusal | Citation repair | Citation error | Avg selected evidence | Avg latency sec |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {mode} | {context} | {row_count} | {answerable_count} | {evidence_package_supported_rate:.3f} | "
            "{raw_generation_supported_rate:.3f} | {final_generation_supported_rate:.3f} | "
            "{unsupported_refusal_rate:.3f} | {citation_repair_success_rate:.3f} | "
            "{strict_citation_error_rate:.3f} | {avg_selected_evidence_count:.2f} | {avg_row_latency_sec:.2f} |".format(
                **summary
            )
        )
    lines.extend(["", "## Intent Summary", ""])
    lines.append("| Mode | Context | Intent | Rows | Final generation |")
    lines.append("| --- | --- | --- | ---: | ---: |")
    for summary in experiment["intent_summaries"]:
        lines.append(
            "| {mode} | {context} | {intent} | {row_count} | {final_generation_supported_rate:.3f} |".format(
                **summary
            )
        )
    lines.extend(["", "## Failed Answerable Rows", ""])
    for row in experiment["rows"]:
        if row["answerable"] and not row["final_supported"]:
            raw = " ".join(str(row.get("raw_answer") or row.get("answer") or "").split())[:240]
            lines.append(
                f"- `{row['mode']}` `{row['context']}` `{row['id']}` intent={row.get('intent')} "
                f"verdict={row['final_verdict']} reason={row['final_verdict_reason']} "
                f"runtime={row['runtime_expected_concepts']} selected={row['selected_chunk_ids']} raw={raw}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fresh holdout generation with frozen query-derived metadata modes.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--retrieval-run-dir", default="axiom/runs/linear_axiom_v30_fresh_holdout_retrieval")
    parser.add_argument("--retrieval-strategy", default="source_routed_hybrid_graph_metadata_exact_metadata")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl")
    parser.add_argument("--unsupported-eval-set", default="axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_unsupported_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v30_frozen_refined_query_fresh_holdout")
    parser.add_argument("--experiment-id", default="linear_axiom_v30_frozen_refined_query_fresh_holdout")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--modes", nargs="+", choices=sorted(TRANSFORMS), default=list(DEFAULT_MODES))
    parser.add_argument("--contexts", nargs="+", choices=list(DEFAULT_CONTEXTS), default=list(DEFAULT_CONTEXTS))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--noise-k", type=int, default=3)
    parser.add_argument("--max-chars-per-evidence", type=int, default=1400)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=230)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    rows_to_run = load_metadata(Path(args.eval_set), Path(args.unsupported_eval_set))
    run_rows = load_run_rows(Path(args.retrieval_run_dir), args.retrieval_strategy)
    noise_pool = load_noise_pool(processed_root)
    tokenizer, model = load_generator(args.model_id, args.dtype)
    rows: list[dict[str, Any]] = []
    for mode in args.modes:
        for context in args.contexts:
            rows.extend(
                run_mode_context(
                    mode=mode,
                    context=context,
                    rows=rows_to_run,
                    run_rows=run_rows,
                    processed_root=processed_root,
                    noise_pool=noise_pool,
                    top_k=args.top_k,
                    noise_k=args.noise_k,
                    max_chars_per_evidence=args.max_chars_per_evidence,
                    selected_k=args.selected_k,
                    tokenizer=tokenizer,
                    model=model,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                )
            )
    summaries = [summarize(rows, mode, context) for mode in args.modes for context in args.contexts]
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "unsupported_eval_set": args.unsupported_eval_set,
        "retrieval_run_dir": args.retrieval_run_dir,
        "retrieval_strategy": args.retrieval_strategy,
        "modes": args.modes,
        "contexts": args.contexts,
        "top_k": args.top_k,
        "noise_k": args.noise_k,
        "selected_k": args.selected_k,
        "model_id": args.model_id,
        "summaries": summaries,
        "intent_summaries": summarize_by_intent(rows, args.modes, args.contexts),
        "rows": rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
