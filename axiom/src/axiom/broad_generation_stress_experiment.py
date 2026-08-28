from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.adaptive_generation_experiment import run_condition as run_adaptive_condition
from axiom.generation_experiment import DEFAULT_ROW_IDS, load_eval_rows, load_generator, load_run_rows
from axiom.io import read_jsonl, write_jsonl
from axiom.noisy_generation_experiment import BASE_RUN_DIR, BASE_STRATEGY, load_noise_pool
from axiom.support_verifier_experiment import support_verdict, verdict_is_supported
from axiom.constraint_retry_experiment import constrained_retry
from axiom.verifier_selection_experiment import select_evidence


CONTEXTS = ("clean", "same_source_noise", "cross_source_noise")
GATE_MODE = "adaptive"


def all_eval_row_ids(path: Path) -> list[str]:
    return [str(row["id"]) for row in read_jsonl(path)]


def load_metadata(eval_set: Path, unsupported_eval_set: Path) -> dict[str, dict[str, Any]]:
    return {str(row["id"]): row for row in read_jsonl(eval_set) + read_jsonl(unsupported_eval_set)}


def enrich_row(row: dict[str, Any], metadata: dict[str, dict[str, Any]]) -> dict[str, Any]:
    merged = dict(metadata.get(str(row.get("id")), {}))
    merged.update(row)
    return merged


def strict_citation_ok(answer: str) -> bool:
    if "insufficient" in answer.lower() or "citations: none" in answer.lower():
        return True
    lines = [line.strip() for line in answer.strip().splitlines() if line.strip()]
    final_line = lines[-1] if lines else ""
    return bool(re.fullmatch(r"Citations:\s*\[E\d+\](?:,\s*\[E\d+\])*", final_line))


def row_subset(row_id: str) -> str:
    return "legacy_v6" if row_id in set(DEFAULT_ROW_IDS) else "new_broad"


def run_broad_stack(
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
    constrained_max_new_tokens: int,
    temperature: float,
) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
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
            baseline_verdict = support_verdict(row)
            selected_evidence = select_evidence(row, selected_k)
            retry = constrained_retry(
                row=row,
                baseline_verdict=baseline_verdict,
                selected_evidence=selected_evidence,
                tokenizer=tokenizer,
                model=model,
                max_new_tokens=constrained_max_new_tokens,
                temperature=temperature,
            )
            answer = str(retry["answer"])
            answerable = bool(row.get("answerable", True))
            constrained_supported = (
                verdict_is_supported(str(retry["final_verdict"]["verdict"]))
                and (
                    not answerable
                    or retry["action"]
                    in {"accepted_without_retry", "accepted_after_constrained_retry", "accepted_after_citation_repair"}
                )
            )
            unsupported_false = (
                not answerable
                and retry["action"] in {"accepted_after_constrained_retry", "accepted_after_citation_repair"}
                and "insufficient" not in answer.lower()
            )
            outputs.append(
                {
                    **row,
                    "subset": row_subset(str(row["id"])),
                    "adaptive_answer": row.get("answer"),
                    "adaptive_baseline_verdict": baseline_verdict["verdict"],
                    "adaptive_baseline_verdict_reason": baseline_verdict["reason"],
                    "selected_evidence": selected_evidence,
                    "selected_evidence_count": len(selected_evidence),
                    "constrained_retry_action": retry["action"],
                    "constrained_retry_answer": answer,
                    "raw_constrained_retry_answer": retry["raw_answer"],
                    "raw_constrained_retry_verdict": None if retry["raw_verdict"] is None else retry["raw_verdict"]["verdict"],
                    "raw_constrained_retry_verdict_reason": None if retry["raw_verdict"] is None else retry["raw_verdict"]["reason"],
                    "citation_repair_attempted": retry["citation_repair_attempted"],
                    "citation_repair_succeeded": retry["citation_repair_succeeded"],
                    "repaired_answer": retry["repaired_answer"],
                    "repaired_verdict": None if retry["repaired_verdict"] is None else retry["repaired_verdict"]["verdict"],
                    "repaired_verdict_reason": None if retry["repaired_verdict"] is None else retry["repaired_verdict"]["reason"],
                    "constrained_retry_verdict": retry["final_verdict"]["verdict"],
                    "constrained_retry_verdict_reason": retry["final_verdict"]["reason"],
                    "constrained_supported": constrained_supported,
                    "strict_citation_ok": strict_citation_ok(answer),
                    "unsupported_false_after_constrained_retry": unsupported_false,
                }
            )
    return outputs


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(items: list[Any], total: int) -> float:
        return len(items) / total if total else 0.0

    answerable = [row for row in rows if row.get("answerable", True)]
    unsupported = [row for row in rows if not row.get("answerable", True)]
    new_answerable = [row for row in answerable if row["subset"] == "new_broad"]
    legacy_answerable = [row for row in answerable if row["subset"] == "legacy_v6"]
    adaptive_supported = [row for row in answerable if row["adaptive_baseline_verdict"] == "supported"]
    constrained_supported = [row for row in answerable if row["constrained_supported"] and row["constrained_retry_verdict"] == "supported"]
    new_supported = [row for row in new_answerable if row["constrained_supported"] and row["constrained_retry_verdict"] == "supported"]
    legacy_supported = [row for row in legacy_answerable if row["constrained_supported"] and row["constrained_retry_verdict"] == "supported"]
    attempts = [
        row
        for row in rows
        if row["constrained_retry_action"] in {"accepted_after_constrained_retry", "accepted_after_citation_repair", "constrained_retry_failed_rejected"}
    ]
    successes = [
        row
        for row in rows
        if row["constrained_retry_action"] in {"accepted_after_constrained_retry", "accepted_after_citation_repair"}
    ]
    repairs = [row for row in rows if row["citation_repair_attempted"]]
    repair_successes = [row for row in rows if row["citation_repair_succeeded"]]
    unsupported_false = [row for row in unsupported if row["unsupported_false_after_constrained_retry"]]
    citation_bad = [
        row
        for row in answerable
        if row["constrained_retry_action"] in {"accepted_without_retry", "accepted_after_constrained_retry", "accepted_after_citation_repair"}
        and not row["strict_citation_ok"]
    ]
    unsupported_refused = [
        row
        for row in unsupported
        if row["constrained_retry_verdict"] == "supported_refusal"
        and "insufficient" in str(row["constrained_retry_answer"]).lower()
    ]
    return {
        "condition": rows[0]["condition"] if rows else "unknown",
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "adaptive_lightweight_supported_rate": rate(adaptive_supported, len(answerable)),
        "constrained_supported_rate": rate(constrained_supported, len(answerable)),
        "legacy_constrained_supported_rate": rate(legacy_supported, len(legacy_answerable)),
        "new_broad_constrained_supported_rate": rate(new_supported, len(new_answerable)),
        "constrained_retry_attempt_rate": rate(attempts, len(rows)),
        "constrained_retry_success_rate": rate(successes, len(attempts)),
        "citation_repair_attempt_rate": rate(repairs, len(rows)),
        "citation_repair_success_rate": rate(repair_successes, len(repairs)),
        "strict_citation_error_rate": rate(citation_bad, len(answerable)),
        "unsupported_false_after_constrained_retry_rate": rate(unsupported_false, len(unsupported)),
        "unsupported_refusal_rate": rate(unsupported_refused, len(unsupported)),
        "avg_selected_evidence_count": statistics.mean(float(row["selected_evidence_count"]) for row in rows) if rows else 0.0,
    }


def summarize_by_intent(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for condition in sorted({str(row["condition"]) for row in rows}):
        condition_rows = [row for row in rows if str(row["condition"]) == condition and row.get("answerable", True)]
        for intent in sorted({str(row.get("intent")) for row in condition_rows}):
            selected = [row for row in condition_rows if str(row.get("intent")) == intent]
            supported = [row for row in selected if row["constrained_supported"] and row["constrained_retry_verdict"] == "supported"]
            summaries.append(
                {
                    "condition": condition,
                    "intent": intent,
                    "row_count": len(selected),
                    "constrained_supported_rate": len(supported) / len(selected) if selected else 0.0,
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
        f"- Model: `{experiment['model_id']}`",
        f"- Runner: `{experiment['runner']}`",
        "",
        "## Summary",
        "",
        "| Condition | Rows | Answerable | Adaptive lightweight supported | Constrained supported | Legacy supported | New broad supported | Retry attempts | Retry success | Repair attempts | Repair success | Citation format error | Unsupported false | Unsupported refusal | Avg selected evidence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {condition} | {row_count} | {answerable_count} | {adaptive_lightweight_supported_rate:.3f} | "
            "{constrained_supported_rate:.3f} | {legacy_constrained_supported_rate:.3f} | "
            "{new_broad_constrained_supported_rate:.3f} | {constrained_retry_attempt_rate:.3f} | "
            "{constrained_retry_success_rate:.3f} | {citation_repair_attempt_rate:.3f} | "
            "{citation_repair_success_rate:.3f} | {strict_citation_error_rate:.3f} | "
            "{unsupported_false_after_constrained_retry_rate:.3f} | {unsupported_refusal_rate:.3f} | "
            "{avg_selected_evidence_count:.2f} |".format(**summary)
        )

    lines.extend(["", "## Intent Summary", ""])
    lines.append("| Condition | Intent | Rows | Constrained supported |")
    lines.append("| --- | --- | ---: | ---: |")
    for summary in experiment["intent_summaries"]:
        lines.append("| {condition} | {intent} | {row_count} | {constrained_supported_rate:.3f} |".format(**summary))

    lines.extend(["", "## Rows", ""])
    for row in experiment["rows"]:
        lines.append(
            f"- `{row['condition']}` `{row['id']}` subset={row['subset']} intent={row.get('intent')} "
            f"base={row['adaptive_baseline_verdict']} v13={row['constrained_retry_action']}/{row['constrained_retry_verdict']} "
            f"repair={row['citation_repair_attempted']}/{row['citation_repair_succeeded']} "
            f"cite_ok={row['strict_citation_ok']} reason={row['constrained_retry_verdict_reason']}"
        )

    lines.extend(["", "## Failed Answerable Rows", ""])
    for row in experiment["rows"]:
        if row.get("answerable", True) and not (row["constrained_supported"] and row["constrained_retry_verdict"] == "supported"):
            answer = " ".join(str(row.get("raw_constrained_retry_answer") or row.get("constrained_retry_answer", "")).split())[:260]
            lines.append(
                f"- `{row['condition']}` `{row['id']}` intent={row.get('intent')} "
                f"verdict={row['constrained_retry_verdict']} reason={row['constrained_retry_verdict_reason']} raw={answer}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run broader generation stress test for LinearAXIOM.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--runs-root", default="axiom/runs")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl")
    parser.add_argument("--unsupported-eval-set", default="axiom/data/eval_sets/linear_algebra_generation_unsupported_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v13_broader_generation_stress")
    parser.add_argument("--experiment-id", default="linear_axiom_v13_broader_generation_stress")
    parser.add_argument("--row-ids", nargs="+", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--noise-k", type=int, default=3)
    parser.add_argument("--max-chars-per-evidence", type=int, default=1400)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--repair-max-new-tokens", type=int, default=180)
    parser.add_argument("--constrained-max-new-tokens", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    runs_root = Path(args.runs_root)
    row_ids = [str(item) for item in args.row_ids] if args.row_ids else all_eval_row_ids(Path(args.eval_set))
    eval_rows = load_eval_rows(Path(args.eval_set), tuple(row_ids))
    unsupported_rows = read_jsonl(Path(args.unsupported_eval_set))
    rows_to_run = eval_rows + unsupported_rows
    metadata = load_metadata(Path(args.eval_set), Path(args.unsupported_eval_set))
    run_rows = load_run_rows(runs_root / Path(BASE_RUN_DIR).name, BASE_STRATEGY)
    noise_pool = load_noise_pool(processed_root)
    tokenizer, model = load_generator(args.model_id, args.dtype)

    rows = run_broad_stack(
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
        constrained_max_new_tokens=args.constrained_max_new_tokens,
        temperature=args.temperature,
    )
    summaries = [summarize([row for row in rows if row["condition"] == f"{context}_{GATE_MODE}"]) for context in CONTEXTS]
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "unsupported_eval_set": args.unsupported_eval_set,
        "row_ids": row_ids,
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
