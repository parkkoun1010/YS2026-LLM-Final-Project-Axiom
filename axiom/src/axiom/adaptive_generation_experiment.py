from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import (
    DEFAULT_ROW_IDS,
    build_messages,
    cited_evidence_ids,
    evaluate_answer,
    format_evidence,
    generate_answer,
    load_eval_rows,
    load_generator,
    load_run_rows,
    section_matches,
)
from axiom.io import read_jsonl, write_jsonl
from axiom.noisy_generation_experiment import (
    BASE_RUN_DIR,
    BASE_STRATEGY,
    apply_pre_generation_gate,
    build_noisy_evidence,
    enforce_post_generation_gate,
    evaluate_v7_answer,
    load_noise_pool,
)


CONTEXTS = ("none", "clean", "same_source_noise", "cross_source_noise")
GATE_MODES = ("hard", "adaptive")


def build_repair_messages(row: dict[str, Any], evidence: list[dict[str, Any]], draft_answer: str) -> list[dict[str, str]]:
    system = (
        "You are LinearAXIOM, a citation repair controller. "
        "Your job is to rewrite or reject a draft answer using only eligible evidence. "
        "Do not introduce new facts."
    )
    user = (
        "Question:\n"
        f"{row['question']}\n\n"
        "Eligible evidence:\n"
        f"{format_evidence(evidence)}\n\n"
        "Draft answer:\n"
        f"{draft_answer}\n\n"
        "Repair requirements:\n"
        "- If the eligible evidence supports an answer, rewrite the answer concisely and cite evidence ids like [E1].\n"
        "- If the eligible evidence does not support the answer, write exactly: "
        "`Insufficient retrieved evidence to answer with citation-grounded support.`\n"
        "- End with a final line exactly like `Citations: [E1]` or `Citations: none`.\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def strip_invalid_citations(answer: str, evidence: list[dict[str, Any]]) -> str:
    valid_ids = {str(item["evidence_id"]) for item in evidence}
    for cited_id in cited_evidence_ids(answer):
        if cited_id in valid_ids:
            continue
        answer = re.sub(rf"\s*\[{re.escape(cited_id)}\]", "", answer)
        answer = re.sub(rf"\b{re.escape(cited_id)}\b,?\s*", "", answer)
    return answer


def has_valid_citation(answer: str, evidence: list[dict[str, Any]]) -> bool:
    valid_ids = {str(item["evidence_id"]) for item in evidence}
    return any(cited_id in valid_ids for cited_id in cited_evidence_ids(answer))


def finalize_adaptive_answer(
    *,
    row: dict[str, Any],
    evidence: list[dict[str, Any]],
    raw_answer: str,
    gate_action: str,
    tokenizer: Any,
    model: Any,
    repair_max_new_tokens: int,
    temperature: float,
) -> tuple[str, str, str | None, bool, bool]:
    if not evidence:
        return (
            "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none",
            f"{gate_action}+refused_no_valid_evidence",
            None,
            False,
            False,
        )
    if row.get("answerable", True) is False:
        return (
            "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none",
            f"{gate_action}+refused_unsupported",
            None,
            False,
            False,
        )

    checked_answer, checked_action = enforce_post_generation_gate(raw_answer, evidence, gate_action)
    checked_metrics = evaluate_answer(answer=checked_answer, row=row, evidence=evidence)
    if checked_metrics["valid_citation_rate"] > 0:
        return checked_answer, checked_action, None, False, False

    repair_messages = build_repair_messages(row, evidence, raw_answer)
    repair_answer = generate_answer(
        tokenizer=tokenizer,
        model=model,
        messages=repair_messages,
        max_new_tokens=repair_max_new_tokens,
        temperature=temperature,
    )
    repaired = strip_invalid_citations(repair_answer, evidence)
    repaired_checked, repaired_action = enforce_post_generation_gate(repaired, evidence, f"{gate_action}+repair")
    repair_success = has_valid_citation(repaired_checked, evidence) and "insufficient" not in repaired_checked.lower()
    return repaired_checked, repaired_action, repair_answer, True, repair_success


def expected_location_present(row: dict[str, Any], evidence: list[dict[str, Any]]) -> bool:
    expected_exercises = [str(item) for item in row.get("expected_exercise_labels", [])]
    if expected_exercises:
        return any(str(item.get("exercise_label")) in expected_exercises for item in evidence)
    expected_sections = [str(item) for item in row.get("expected_section_labels", [])]
    if expected_sections:
        return any(
            item.get("section_label") is not None
            and any(section_matches(item.get("section_label"), expected) for expected in expected_sections)
            for item in evidence
        )
    return False


def expected_source_present(row: dict[str, Any], evidence: list[dict[str, Any]]) -> bool:
    expected_roles = [str(item) for item in row.get("expected_source_roles", [])]
    return any(str(item.get("source_role")) in expected_roles for item in evidence) if expected_roles else False


def max_expected_term_overlap(row: dict[str, Any], evidence: list[dict[str, Any]]) -> int:
    terms = [
        str(item).lower()
        for key in ("expected_keywords", "expected_concepts")
        for item in row.get(key, [])
        if str(item).strip()
    ]
    max_overlap = 0
    for item in evidence:
        haystack = " ".join(
            [
                str(item.get("text", "")).lower(),
                " ".join(str(concept).lower() for concept in item.get("concepts", [])),
            ]
        )
        max_overlap = max(max_overlap, sum(1 for term in terms if term in haystack))
    return max_overlap


def run_condition(
    *,
    context_mode: str,
    gate_mode: str,
    eval_rows: list[dict[str, Any]],
    run_rows: dict[str, dict[str, Any]],
    processed_root: Path,
    noise_pool: list[dict[str, Any]],
    top_k: int,
    noise_k: int,
    max_chars_per_evidence: int,
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    repair_max_new_tokens: int,
    temperature: float,
) -> list[dict[str, Any]]:
    outputs = []
    condition_name = f"{context_mode}_{gate_mode}"
    for row in eval_rows:
        run_row = run_rows.get(str(row["id"]))
        original_evidence = build_noisy_evidence(
            row=row,
            run_row=run_row,
            context_mode=context_mode,
            processed_root=processed_root,
            noise_pool=noise_pool,
            top_k=top_k,
            noise_k=noise_k,
            max_chars_per_evidence=max_chars_per_evidence,
        )
        evidence, gate_action = apply_pre_generation_gate(row, original_evidence)
        raw_answer = generate_answer(
            tokenizer=tokenizer,
            model=model,
            messages=build_messages(row, evidence),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

        repair_answer = None
        repair_attempted = False
        repair_success = False
        if gate_mode == "hard":
            answer, gate_action = enforce_post_generation_gate(raw_answer, evidence, gate_action)
        elif gate_mode == "adaptive":
            answer, gate_action, repair_answer, repair_attempted, repair_success = finalize_adaptive_answer(
                row=row,
                evidence=evidence,
                raw_answer=raw_answer,
                gate_action=gate_action,
                tokenizer=tokenizer,
                model=model,
                repair_max_new_tokens=repair_max_new_tokens,
                temperature=temperature,
            )
        else:
            raise ValueError(f"Unknown gate mode: {gate_mode}")

        metrics = evaluate_v7_answer(answer=answer, row=row, evidence=evidence, raw_answer=raw_answer)
        outputs.append(
            {
                "condition": condition_name,
                "context_mode": context_mode,
                "gate_mode": gate_mode,
                "gate_action": gate_action,
                "id": row["id"],
                "intent": row.get("intent"),
                "answerable": row.get("answerable", True) is not False,
                "question": row["question"],
                "original_evidence_count": len(original_evidence),
                "eligible_evidence_count": len(evidence),
                "dropped_evidence_count": len(original_evidence) - len(evidence),
                "expected_source_present": expected_source_present(row, evidence),
                "expected_location_present": expected_location_present(row, evidence),
                "max_expected_term_overlap": max_expected_term_overlap(row, evidence),
                "repair_attempted": repair_attempted,
                "repair_success": repair_success,
                "evidence": evidence,
                "raw_answer": raw_answer,
                "repair_answer": repair_answer,
                "answer": answer,
                **metrics,
            }
        )
    return outputs


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key: str, subset: list[dict[str, Any]] | None = None) -> float:
        selected = rows if subset is None else subset
        return statistics.mean(float(row[key]) for row in selected) if selected else 0.0

    answerable_rows = [row for row in rows if row["answerable"]]
    unsupported_rows = [row for row in rows if not row["answerable"]]
    exercise_rows = [row for row in rows if row["intent"] == "exercise_solution"]
    repaired_rows = [row for row in rows if row["repair_attempted"]]
    return {
        "condition": rows[0]["condition"] if rows else "unknown",
        "row_count": len(rows),
        "answerable_count": len(answerable_rows),
        "unsupported_count": len(unsupported_rows),
        "avg_eligible_evidence_count": mean("eligible_evidence_count"),
        "avg_dropped_evidence_count": mean("dropped_evidence_count"),
        "expected_source_present_rate": mean("expected_source_present", answerable_rows),
        "expected_location_present_rate": mean("expected_location_present", answerable_rows),
        "citation_coverage": mean("citation_coverage"),
        "valid_citation_rate": mean("valid_citation_rate"),
        "fake_citation_rate": mean("fake_citation_rate"),
        "keyword_recall": mean("keyword_recall", answerable_rows),
        "source_role_mrr_from_citations": mean("source_role_rr", answerable_rows),
        "cited_expected_section_rate": mean("cited_expected_section", answerable_rows),
        "cited_expected_exercise_rate": mean("cited_expected_exercise", exercise_rows),
        "insufficient_answer_rate": mean("insufficient_answer"),
        "unsupported_refusal_rate": mean("unsupported_refusal", unsupported_rows),
        "unsupported_false_answer_rate": mean("unsupported_false_answer", unsupported_rows),
        "valid_grounded_answer_rate": mean("valid_grounded_answer", answerable_rows),
        "repair_attempt_rate": mean("repair_attempted"),
        "repair_success_rate": mean("repair_success", repaired_rows),
    }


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
        "| Condition | Rows | Avg eligible evidence | Avg dropped | Expected source present | Expected location present | Valid grounded answer | Insufficient | Unsupported false answer | Fake citation | Keyword recall | Repair attempts | Repair success |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {condition} | {row_count} | {avg_eligible_evidence_count:.2f} | {avg_dropped_evidence_count:.2f} | "
            "{expected_source_present_rate:.3f} | {expected_location_present_rate:.3f} | "
            "{valid_grounded_answer_rate:.3f} | {insufficient_answer_rate:.3f} | "
            "{unsupported_false_answer_rate:.3f} | {fake_citation_rate:.3f} | {keyword_recall:.3f} | "
            "{repair_attempt_rate:.3f} | {repair_success_rate:.3f} |".format(**summary)
        )

    lines.extend(["", "## Gate Actions", ""])
    for row in experiment["rows"]:
        lines.append(
            f"- `{row['condition']}` `{row['id']}` gate={row['gate_action']} "
            f"eligible={row['eligible_evidence_count']}/{row['original_evidence_count']} "
            f"repair={row['repair_attempted']}/{row['repair_success']} "
            f"citations={row['cited_ids']} valid={row['valid_cited_ids']}"
        )

    lines.extend(["", "## Answers", ""])
    for row in experiment["rows"]:
        first_line = " ".join(row["answer"].split())[:220]
        lines.append(f"- `{row['condition']}` `{row['id']}` answer={first_line}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run adaptive citation-gate generation for LinearAXIOM.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--runs-root", default="axiom/runs")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl")
    parser.add_argument("--unsupported-eval-set", default="axiom/data/eval_sets/linear_algebra_generation_unsupported_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v8_adaptive_citation_gate")
    parser.add_argument("--experiment-id", default="linear_axiom_v8_adaptive_citation_gate")
    parser.add_argument("--row-ids", nargs="+", default=list(DEFAULT_ROW_IDS))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--noise-k", type=int, default=3)
    parser.add_argument("--max-chars-per-evidence", type=int, default=1400)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--repair-max-new-tokens", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    runs_root = Path(args.runs_root)
    eval_rows = load_eval_rows(Path(args.eval_set), tuple(str(item) for item in args.row_ids))
    unsupported_rows = read_jsonl(Path(args.unsupported_eval_set))
    rows_to_run = eval_rows + unsupported_rows
    run_rows = load_run_rows(runs_root / Path(BASE_RUN_DIR).name, BASE_STRATEGY)
    noise_pool = load_noise_pool(processed_root)
    tokenizer, model = load_generator(args.model_id, args.dtype)

    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for context_mode in CONTEXTS:
        for gate_mode in GATE_MODES:
            condition_rows = run_condition(
                context_mode=context_mode,
                gate_mode=gate_mode,
                eval_rows=rows_to_run,
                run_rows=run_rows,
                processed_root=processed_root,
                noise_pool=noise_pool,
                top_k=args.top_k,
                noise_k=args.noise_k,
                max_chars_per_evidence=args.max_chars_per_evidence,
                tokenizer=tokenizer,
                model=model,
                max_new_tokens=args.max_new_tokens,
                repair_max_new_tokens=args.repair_max_new_tokens,
                temperature=args.temperature,
            )
            rows.extend(condition_rows)
            summaries.append(summarize(condition_rows))

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "unsupported_eval_set": args.unsupported_eval_set,
        "row_ids": list(args.row_ids),
        "top_k": args.top_k,
        "noise_k": args.noise_k,
        "model_id": args.model_id,
        "contexts": list(CONTEXTS),
        "gate_modes": list(GATE_MODES),
        "summaries": summaries,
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
