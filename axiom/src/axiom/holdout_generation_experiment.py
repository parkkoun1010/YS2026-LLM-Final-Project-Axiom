from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.adaptive_generation_experiment import run_condition as run_adaptive_condition
from axiom.generation_experiment import load_generator, load_run_rows
from axiom.io import read_jsonl, write_jsonl
from axiom.noisy_generation_experiment import BASE_STRATEGY, load_noise_pool
from axiom.support_verifier_experiment import support_verdict
from axiom.targeted_broad_retry_experiment import (
    SUPPORTED_ACTIONS,
    load_chunk_cache,
    select_targeted_evidence,
    strict_citation_error,
    targeted_retry,
    targeted_support_verdict,
)


CONTEXTS = ("clean", "same_source_noise", "cross_source_noise")
GATE_MODE = "adaptive"


def load_metadata(eval_set: Path, unsupported_eval_set: Path) -> dict[str, dict[str, Any]]:
    return {str(row["id"]): row for row in read_jsonl(eval_set) + read_jsonl(unsupported_eval_set)}


def enrich_row(row: dict[str, Any], metadata: dict[str, dict[str, Any]]) -> dict[str, Any]:
    merged = dict(metadata.get(str(row.get("id")), {}))
    merged.update(row)
    return merged


def run_holdout_stack(
    *,
    rows_to_run: list[dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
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
    repair_max_new_tokens: int,
    targeted_max_new_tokens: int,
    temperature: float,
) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    chunk_cache = load_chunk_cache(processed_root)
    for context in CONTEXTS:
        adaptive_rows = run_adaptive_condition(
            context_mode=context,
            gate_mode=GATE_MODE,
            eval_rows=rows_to_run,
            run_rows=run_rows,
            processed_root=processed_root,
            noise_pool=noise_pool,
            top_k=top_k,
            noise_k=noise_k,
            max_chars_per_evidence=max_chars_per_evidence,
            tokenizer=tokenizer,
            model=model,
            max_new_tokens=max_new_tokens,
            repair_max_new_tokens=repair_max_new_tokens,
            temperature=temperature,
        )
        for adaptive_row in adaptive_rows:
            row = enrich_row(adaptive_row, metadata)
            adaptive_lightweight_verdict = support_verdict(row)
            row["v13_answer"] = str(row.get("answer", ""))
            baseline_targeted_verdict = targeted_support_verdict(row, row["v13_answer"], row.get("evidence", []))
            selected_evidence = select_targeted_evidence(row, selected_k, processed_root, chunk_cache)
            retry = targeted_retry(
                row=row,
                baseline_verdict=baseline_targeted_verdict,
                selected_evidence=selected_evidence,
                tokenizer=tokenizer,
                model=model,
                max_new_tokens=targeted_max_new_tokens,
                temperature=temperature,
            )
            final_answer = str(retry["answer"])
            final_verdict = retry["final_verdict"]
            answerable = bool(row.get("answerable", True))
            targeted_supported = (
                answerable
                and retry["action"] in SUPPORTED_ACTIONS
                and final_verdict["verdict"] == "supported"
            )
            unsupported_false = (
                not answerable
                and retry["action"] in SUPPORTED_ACTIONS
                and "insufficient" not in final_answer.lower()
            )
            outputs.append(
                {
                    **row,
                    "adaptive_lightweight_verdict": adaptive_lightweight_verdict["verdict"],
                    "adaptive_lightweight_verdict_reason": adaptive_lightweight_verdict["reason"],
                    "adaptive_targeted_verdict": baseline_targeted_verdict["verdict"],
                    "adaptive_targeted_verdict_reason": baseline_targeted_verdict["reason"],
                    "targeted_selected_evidence": selected_evidence,
                    "targeted_selected_evidence_count": len(selected_evidence),
                    "targeted_retry_action": retry["action"],
                    "targeted_retry_answer": final_answer,
                    "raw_targeted_retry_answer": retry["raw_answer"],
                    "raw_targeted_retry_verdict": None if retry["raw_verdict"] is None else retry["raw_verdict"]["verdict"],
                    "raw_targeted_retry_verdict_reason": None if retry["raw_verdict"] is None else retry["raw_verdict"]["reason"],
                    "targeted_citation_repair_attempted": retry["citation_repair_attempted"],
                    "targeted_citation_repair_succeeded": retry["citation_repair_succeeded"],
                    "targeted_retry_verdict": final_verdict["verdict"],
                    "targeted_retry_verdict_reason": final_verdict["reason"],
                    "targeted_supported": targeted_supported,
                    "strict_citation_ok": strict_citation_error(final_answer, selected_evidence) is None,
                    "unsupported_false_after_targeted_retry": unsupported_false,
                }
            )
    return outputs


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(items: list[Any], total: int) -> float:
        return len(items) / total if total else 0.0

    answerable = [row for row in rows if row.get("answerable", True)]
    unsupported = [row for row in rows if not row.get("answerable", True)]
    adaptive_lightweight = [row for row in answerable if row["adaptive_lightweight_verdict"] == "supported"]
    adaptive_targeted = [row for row in answerable if row["adaptive_targeted_verdict"] == "supported"]
    targeted_supported = [row for row in answerable if row["targeted_supported"]]
    attempts = [
        row
        for row in rows
        if row["targeted_retry_action"]
        in {
            "accepted_after_targeted_retry",
            "accepted_after_citation_repair",
            "accepted_after_concept_repair",
            "targeted_retry_failed_rejected",
        }
    ]
    successes = [
        row
        for row in rows
        if row["targeted_retry_action"]
        in {"accepted_after_targeted_retry", "accepted_after_citation_repair", "accepted_after_concept_repair"}
    ]
    repairs = [row for row in rows if row["targeted_citation_repair_attempted"]]
    repair_successes = [row for row in rows if row["targeted_citation_repair_succeeded"]]
    unsupported_false = [row for row in unsupported if row["unsupported_false_after_targeted_retry"]]
    unsupported_refused = [
        row
        for row in unsupported
        if row["targeted_retry_verdict"] == "supported_refusal"
        and "insufficient" in str(row["targeted_retry_answer"]).lower()
    ]
    citation_bad = [
        row
        for row in answerable
        if row["targeted_retry_action"] in SUPPORTED_ACTIONS and not row["strict_citation_ok"]
    ]
    return {
        "condition": rows[0]["condition"] if rows else "unknown",
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "adaptive_lightweight_supported_rate": rate(adaptive_lightweight, len(answerable)),
        "adaptive_targeted_supported_rate": rate(adaptive_targeted, len(answerable)),
        "targeted_supported_rate": rate(targeted_supported, len(answerable)),
        "targeted_retry_attempt_rate": rate(attempts, len(rows)),
        "targeted_retry_success_rate": rate(successes, len(attempts)),
        "citation_repair_attempt_rate": rate(repairs, len(rows)),
        "citation_repair_success_rate": rate(repair_successes, len(repairs)),
        "strict_citation_error_rate": rate(citation_bad, len(answerable)),
        "unsupported_false_after_targeted_retry_rate": rate(unsupported_false, len(unsupported)),
        "unsupported_refusal_rate": rate(unsupported_refused, len(unsupported)),
        "avg_selected_evidence_count": statistics.mean(float(row["targeted_selected_evidence_count"]) for row in rows) if rows else 0.0,
    }


def summarize_by_intent(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for condition in sorted({str(row["condition"]) for row in rows}):
        condition_rows = [row for row in rows if str(row["condition"]) == condition and row.get("answerable", True)]
        for intent in sorted({str(row.get("intent")) for row in condition_rows}):
            selected = [row for row in condition_rows if str(row.get("intent")) == intent]
            supported = [row for row in selected if row["targeted_supported"]]
            summaries.append(
                {
                    "condition": condition,
                    "intent": intent,
                    "row_count": len(selected),
                    "targeted_supported_rate": len(supported) / len(selected) if selected else 0.0,
                }
            )
    return summaries


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Unsupported eval set: `{experiment['unsupported_eval_set']}`",
        f"- Retrieval run dir: `{experiment['retrieval_run_dir']}`",
        f"- Retrieval strategy: `{experiment['retrieval_strategy']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Runner: `{experiment['runner']}`",
        "",
        "## Summary",
        "",
        "| Condition | Rows | Answerable | Adaptive lightweight | Adaptive targeted audit | Targeted | Retry attempts | Retry success | Repair attempts | Repair success | Citation error | Unsupported false | Unsupported refusal | Avg selected evidence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {condition} | {row_count} | {answerable_count} | {adaptive_lightweight_supported_rate:.3f} | "
            "{adaptive_targeted_supported_rate:.3f} | {targeted_supported_rate:.3f} | "
            "{targeted_retry_attempt_rate:.3f} | {targeted_retry_success_rate:.3f} | "
            "{citation_repair_attempt_rate:.3f} | {citation_repair_success_rate:.3f} | "
            "{strict_citation_error_rate:.3f} | {unsupported_false_after_targeted_retry_rate:.3f} | "
            "{unsupported_refusal_rate:.3f} | {avg_selected_evidence_count:.2f} |".format(**summary)
        )

    lines.extend(["", "## Intent Summary", ""])
    lines.append("| Condition | Intent | Rows | Targeted supported |")
    lines.append("| --- | --- | ---: | ---: |")
    for summary in experiment["intent_summaries"]:
        lines.append("| {condition} | {intent} | {row_count} | {targeted_supported_rate:.3f} |".format(**summary))

    lines.extend(["", "## Rows", ""])
    for row in experiment["rows"]:
        selected_ids = [item.get("original_evidence_id") for item in row.get("targeted_selected_evidence", [])]
        lines.append(
            f"- `{row['condition']}` `{row['id']}` intent={row.get('intent')} "
            f"adaptive={row['adaptive_targeted_verdict']} "
            f"targeted={row['targeted_retry_action']}/{row['targeted_retry_verdict']} "
            f"selected={selected_ids} reason={row['targeted_retry_verdict_reason']}"
        )

    lines.extend(["", "## Failed Answerable Rows", ""])
    for row in experiment["rows"]:
        if row.get("answerable", True) and not row["targeted_supported"]:
            raw = " ".join(str(row.get("raw_targeted_retry_answer") or row.get("targeted_retry_answer", "")).split())[:260]
            lines.append(
                f"- `{row['condition']}` `{row['id']}` intent={row.get('intent')} "
                f"verdict={row['targeted_retry_verdict']} reason={row['targeted_retry_verdict_reason']} raw={raw}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v15 holdout generation and targeted retry for LinearAXIOM.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--retrieval-run-dir", default="axiom/runs/linear_axiom_v15_holdout_hybrid_retrieval")
    parser.add_argument("--retrieval-strategy", default=BASE_STRATEGY)
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_v15_holdout_retrieval_v0.jsonl")
    parser.add_argument("--unsupported-eval-set", default="axiom/data/eval_sets/linear_algebra_v15_holdout_unsupported_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v15_holdout_generation")
    parser.add_argument("--experiment-id", default="linear_axiom_v15_holdout_generation")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--noise-k", type=int, default=3)
    parser.add_argument("--max-chars-per-evidence", type=int, default=1400)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--repair-max-new-tokens", type=int, default=180)
    parser.add_argument("--targeted-max-new-tokens", type=int, default=230)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    eval_rows = read_jsonl(Path(args.eval_set))
    unsupported_rows = read_jsonl(Path(args.unsupported_eval_set))
    rows_to_run = eval_rows + unsupported_rows
    metadata = load_metadata(Path(args.eval_set), Path(args.unsupported_eval_set))
    run_rows = load_run_rows(Path(args.retrieval_run_dir), args.retrieval_strategy)
    noise_pool = load_noise_pool(processed_root)
    tokenizer, model = load_generator(args.model_id, args.dtype)

    rows = run_holdout_stack(
        rows_to_run=rows_to_run,
        metadata=metadata,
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
        repair_max_new_tokens=args.repair_max_new_tokens,
        targeted_max_new_tokens=args.targeted_max_new_tokens,
        temperature=args.temperature,
    )
    summaries = [summarize([row for row in rows if row["condition"] == f"{context}_{GATE_MODE}"]) for context in CONTEXTS]
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "unsupported_eval_set": args.unsupported_eval_set,
        "retrieval_run_dir": args.retrieval_run_dir,
        "retrieval_strategy": args.retrieval_strategy,
        "top_k": args.top_k,
        "noise_k": args.noise_k,
        "selected_k": args.selected_k,
        "model_id": args.model_id,
        "contexts": list(CONTEXTS),
        "gate_mode": GATE_MODE,
        "summaries": summaries,
        "intent_summaries": summarize_by_intent(rows),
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
