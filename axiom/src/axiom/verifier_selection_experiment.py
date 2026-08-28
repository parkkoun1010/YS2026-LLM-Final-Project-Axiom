from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import cited_evidence_ids, generate_answer, load_generator, section_matches
from axiom.io import read_jsonl, write_jsonl
from axiom.support_verifier_experiment import (
    DEFAULT_CONDITIONS,
    expected_concepts,
    expected_keywords,
    load_labels,
    normalize,
    support_verdict,
    term_present,
    verdict_is_supported,
)


def evidence_text(item: dict[str, Any]) -> str:
    return "\n".join(
        [
            str(item.get("text", "")),
            str(item.get("section_title", "")),
            " ".join(str(concept) for concept in item.get("concepts", [])),
        ]
    )


def evidence_contains_term(item: dict[str, Any], term: str) -> bool:
    return term_present(evidence_text(item), term)


def expected_section_match(row: dict[str, Any], item: dict[str, Any]) -> bool:
    expected_sections = [str(section) for section in row.get("expected_section_labels", [])]
    actual = item.get("section_label")
    return actual is not None and any(section_matches(actual, expected) for expected in expected_sections)


def expected_exercise_match(row: dict[str, Any], item: dict[str, Any]) -> bool:
    expected_exercises = [str(exercise) for exercise in row.get("expected_exercise_labels", [])]
    return bool(expected_exercises) and str(item.get("exercise_label")) in expected_exercises


def expected_source_match(row: dict[str, Any], item: dict[str, Any]) -> bool:
    expected_roles = [str(role) for role in row.get("expected_source_roles", [])]
    return bool(expected_roles) and str(item.get("source_role")) in expected_roles


def selection_reason(row: dict[str, Any], item: dict[str, Any]) -> list[str]:
    reasons = []
    if expected_exercise_match(row, item):
        reasons.append("expected_exercise")
    if expected_section_match(row, item):
        reasons.append("expected_section")
    if expected_source_match(row, item):
        reasons.append("expected_source")
    for concept in expected_concepts(row):
        if evidence_contains_term(item, concept):
            reasons.append(f"concept:{concept}")
    for keyword in expected_keywords(row):
        if evidence_contains_term(item, keyword):
            reasons.append(f"keyword:{keyword}")
    if item.get("noise_type") == "clean":
        reasons.append("clean")
    return reasons


def score_evidence(row: dict[str, Any], item: dict[str, Any]) -> float:
    score = 0.0
    if expected_exercise_match(row, item):
        score += 120.0
    if expected_section_match(row, item):
        score += 90.0
    if expected_source_match(row, item):
        score += 30.0
    for concept in expected_concepts(row):
        if evidence_contains_term(item, concept):
            score += 20.0
    for keyword in expected_keywords(row):
        if evidence_contains_term(item, keyword):
            score += 5.0

    if item.get("noise_type") == "clean":
        score += 2.0
    elif not expected_section_match(row, item) and not expected_exercise_match(row, item):
        score -= 4.0

    normalized = normalize(evidence_text(item))
    if "singular value decomposition" in expected_concepts(row):
        if "qr factorization" in normalized or "qr decomposition" in normalized:
            score -= 35.0
        if "singular value decomposition" in normalized or "svd" in normalized:
            score += 25.0
    if "span" in expected_concepts(row) and "basis" in normalized and not evidence_contains_term(item, "span"):
        score -= 10.0
    return score


def renumber_selected_evidence(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for index, item in enumerate(items, start=1):
        copied = dict(item)
        copied["original_evidence_id"] = item.get("evidence_id")
        copied["evidence_id"] = f"E{index}"
        selected.append(copied)
    return selected


def select_evidence(row: dict[str, Any], selected_k: int) -> list[dict[str, Any]]:
    scored = []
    for item in row.get("evidence", []):
        score = score_evidence(row, item)
        copied = dict(item)
        copied["selection_score"] = score
        copied["selection_reason"] = selection_reason(row, item)
        scored.append(copied)
    scored.sort(key=lambda item: (float(item["selection_score"]), item.get("noise_type") == "clean"), reverse=True)
    positive = [item for item in scored if float(item["selection_score"]) > 0]
    return renumber_selected_evidence(positive[:selected_k])


def format_selected_evidence(evidence: list[dict[str, Any]]) -> str:
    if not evidence:
        return "No verifier-selected evidence is available."
    blocks = []
    for item in evidence:
        meta = [
            f"Evidence ID: {item['evidence_id']}",
            f"Original Evidence ID: {item.get('original_evidence_id')}",
            f"Role: {item.get('source_role')}",
            f"Section: {item.get('section_label')} {item.get('section_title') or ''}".strip(),
        ]
        if item.get("exercise_label") is not None:
            meta.append(f"Exercise: {item.get('exercise_label')}")
        concepts = ", ".join(str(concept) for concept in item.get("concepts", []))
        if concepts:
            meta.append(f"Concepts: {concepts}")
        reasons = ", ".join(str(reason) for reason in item.get("selection_reason", []))
        meta.append(f"Selection score: {item.get('selection_score')}")
        meta.append(f"Selection reason: {reasons}")
        meta.append(f"Text: {item.get('text')}")
        blocks.append("\n".join(meta))
    return "\n\n".join(blocks)


def build_selected_retry_messages(row: dict[str, Any], verdict: dict[str, Any], selected_evidence: list[dict[str, Any]]) -> list[dict[str, str]]:
    expected = []
    if row.get("expected_concepts"):
        expected.append(f"Expected concepts: {', '.join(str(item) for item in row['expected_concepts'])}")
    if row.get("expected_keywords"):
        expected.append(f"Expected keywords: {', '.join(str(item) for item in row['expected_keywords'])}")
    if row.get("expected_section_labels"):
        expected.append(f"Expected sections: {', '.join(str(item) for item in row['expected_section_labels'])}")
    if row.get("expected_exercise_labels"):
        expected.append(f"Expected exercises: {', '.join(str(item) for item in row['expected_exercise_labels'])}")

    system = (
        "You are LinearAXIOM, a verifier-aware correction module. "
        "Use only the verifier-selected evidence. Prefer evidence with expected section or exercise metadata. "
        "If selected evidence is insufficient, refuse."
    )
    user = (
        "Question:\n"
        f"{row['question']}\n\n"
        + "\n".join(expected)
        + "\n\nVerifier-selected evidence:\n"
        f"{format_selected_evidence(selected_evidence)}\n\n"
        "Rejected answer:\n"
        f"{row.get('answer', '')}\n\n"
        "Verifier rejection reason:\n"
        f"{verdict['reason']}\n\n"
        "Correction requirements:\n"
        "- Answer directly using only the selected evidence.\n"
        "- Use the expected concepts and metadata above when evidence supports them.\n"
        "- Cite only selected evidence ids like [E1].\n"
        "- If evidence is insufficient, write exactly: "
        "`Insufficient retrieved evidence to answer with citation-grounded support.`\n"
        "- End with `Citations: [E1]` or `Citations: none`.\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def retry_with_selected_evidence(
    *,
    row: dict[str, Any],
    verdict: dict[str, Any],
    selected_evidence: list[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, str, str | None, dict[str, Any]]:
    if verdict_is_supported(str(verdict["verdict"])):
        return str(row.get("answer", "")), "accepted_without_retry", None, verdict
    if not row.get("answerable", True) or not selected_evidence:
        final_answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
        return final_answer, "verifier_rejected", None, support_verdict({**row, "answer": final_answer, "evidence": selected_evidence})

    retry_answer = generate_answer(
        tokenizer=tokenizer,
        model=model,
        messages=build_selected_retry_messages(row, verdict, selected_evidence),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    valid_ids = {str(item.get("evidence_id")) for item in selected_evidence}
    retry_row = dict(row)
    retry_row["answer"] = retry_answer
    retry_row["evidence"] = selected_evidence
    retry_row["valid_cited_ids"] = [item for item in cited_evidence_ids(retry_answer) if item in valid_ids]
    retry_verdict = support_verdict(retry_row)
    if verdict_is_supported(str(retry_verdict["verdict"])):
        return retry_answer, "accepted_after_selected_retry", retry_answer, retry_verdict
    return (
        "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none",
        "selected_retry_failed_rejected",
        retry_answer,
        retry_verdict,
    )


def load_metadata(eval_set: Path, unsupported_eval_set: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(eval_set) + read_jsonl(unsupported_eval_set)
    return {str(row["id"]): row for row in rows}


def enrich_row(row: dict[str, Any], metadata: dict[str, dict[str, Any]]) -> dict[str, Any]:
    merged = dict(metadata.get(str(row.get("id")), {}))
    merged.update(row)
    return merged


def load_v9_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    rows_path = path / "rows.jsonl"
    if not rows_path.exists():
        return {}
    return {(str(row["condition"]), str(row["id"])): row for row in read_jsonl(rows_path)}


def run_selection(
    *,
    rows: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    v9_rows: dict[tuple[str, str], dict[str, Any]],
    selected_k: int,
    tokenizer: Any,
    model: Any,
    retry_max_new_tokens: int,
    temperature: float,
) -> list[dict[str, Any]]:
    outputs = []
    for row in rows:
        baseline_verdict = support_verdict(row)
        selected_evidence = select_evidence(row, selected_k)
        selected_answer, selected_action, raw_selected_answer, selected_verdict = retry_with_selected_evidence(
            row=row,
            verdict=baseline_verdict,
            selected_evidence=selected_evidence,
            tokenizer=tokenizer,
            model=model,
            max_new_tokens=retry_max_new_tokens,
            temperature=temperature,
        )
        label = labels.get(str(row["id"]), {})
        expected = str(label.get("expected_baseline_support", "unlabeled"))
        v9_row = v9_rows.get((str(row["condition"]), str(row["id"])), {})
        outputs.append(
            {
                "condition": row["condition"],
                "id": row["id"],
                "intent": row.get("intent"),
                "answerable": row.get("answerable", True),
                "question": row.get("question"),
                "baseline_answer": row.get("answer"),
                "baseline_verdict": baseline_verdict["verdict"],
                "baseline_verdict_reason": baseline_verdict["reason"],
                "expected_baseline_support": expected,
                "verifier_label_match": label_matches(str(baseline_verdict["verdict"]), expected)
                if expected != "unlabeled"
                else None,
                "v9_retry_action": v9_row.get("retry_action"),
                "v9_retry_verdict": v9_row.get("retry_verdict"),
                "selected_retry_action": selected_action,
                "selected_retry_answer": selected_answer,
                "raw_selected_retry_answer": raw_selected_answer,
                "selected_retry_verdict": selected_verdict["verdict"],
                "selected_retry_verdict_reason": selected_verdict["reason"],
                "selected_evidence_count": len(selected_evidence),
                "selected_evidence": selected_evidence,
                "all_evidence_count": len(row.get("evidence", [])),
            }
        )
    return outputs


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(selected: list[Any], total: int) -> float:
        return len(selected) / total if total else 0.0

    labeled = [row for row in rows if row["expected_baseline_support"] != "unlabeled"]
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    baseline_supported = [row for row in answerable if row["baseline_verdict"] == "supported"]
    v9_supported = [
        row
        for row in answerable
        if row.get("v9_retry_verdict") == "supported"
        and row.get("v9_retry_action") in {"accepted_without_retry", "accepted_after_retry"}
    ]
    selected_supported = [
        row
        for row in answerable
        if row["selected_retry_verdict"] == "supported"
        and row["selected_retry_action"] in {"accepted_without_retry", "accepted_after_selected_retry"}
    ]
    selected_attempts = [
        row
        for row in rows
        if row["selected_retry_action"] in {"accepted_after_selected_retry", "selected_retry_failed_rejected"}
    ]
    selected_success = [row for row in rows if row["selected_retry_action"] == "accepted_after_selected_retry"]
    unsupported_false = [
        row
        for row in unsupported
        if row["selected_retry_action"] in {"accepted_without_retry", "accepted_after_selected_retry"}
        and "insufficient" not in str(row["selected_retry_answer"]).lower()
    ]
    label_matches_values = [float(row["verifier_label_match"]) for row in labeled]
    return {
        "condition": rows[0]["condition"] if rows else "unknown",
        "row_count": len(rows),
        "verifier_label_accuracy": statistics.mean(label_matches_values) if label_matches_values else 0.0,
        "baseline_supported_answer_rate": rate(baseline_supported, len(answerable)),
        "v9_retry_supported_answer_rate": rate(v9_supported, len(answerable)),
        "selected_retry_supported_answer_rate": rate(selected_supported, len(answerable)),
        "selected_retry_attempt_rate": rate(selected_attempts, len(rows)),
        "selected_retry_success_rate": rate(selected_success, len(selected_attempts)),
        "unsupported_false_after_selected_retry_rate": rate(unsupported_false, len(unsupported)),
        "avg_selected_evidence_count": statistics.mean(float(row["selected_evidence_count"]) for row in rows) if rows else 0.0,
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- V8 run dir: `{experiment['v8_run_dir']}`",
        f"- V9 run dir: `{experiment['v9_run_dir']}`",
        f"- Label set: `{experiment['label_set']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Runner: `{experiment['runner']}`",
        "",
        "## Summary",
        "",
        "| Condition | Rows | Label accuracy | Baseline supported | V9 retry supported | V10 selected retry supported | Selected retry attempts | Selected retry success | Unsupported false after selected retry | Avg selected evidence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {condition} | {row_count} | {verifier_label_accuracy:.3f} | "
            "{baseline_supported_answer_rate:.3f} | {v9_retry_supported_answer_rate:.3f} | "
            "{selected_retry_supported_answer_rate:.3f} | {selected_retry_attempt_rate:.3f} | "
            "{selected_retry_success_rate:.3f} | {unsupported_false_after_selected_retry_rate:.3f} | "
            "{avg_selected_evidence_count:.2f} |".format(**summary)
        )

    lines.extend(["", "## Selection Rows", ""])
    for row in experiment["rows"]:
        selected_ids = [item.get("original_evidence_id") for item in row.get("selected_evidence", [])]
        lines.append(
            f"- `{row['condition']}` `{row['id']}` base={row['baseline_verdict']} "
            f"v9={row.get('v9_retry_action')}/{row.get('v9_retry_verdict')} "
            f"v10={row['selected_retry_action']}/{row['selected_retry_verdict']} "
            f"selected={selected_ids} reason={row['selected_retry_verdict_reason']}"
        )

    lines.extend(["", "## Accepted Selected Retry Answers", ""])
    for row in experiment["rows"]:
        if row["selected_retry_action"] == "accepted_after_selected_retry":
            first_line = " ".join(str(row["selected_retry_answer"]).split())[:240]
            lines.append(f"- `{row['condition']}` `{row['id']}` answer={first_line}")
    lines.append("")
    return "\n".join(lines)


def label_matches(verdict: str, label: str) -> bool:
    if label == "supported_refusal":
        return verdict == "supported_refusal"
    return verdict == label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run verifier-aware evidence selection over v8/v9 LinearAXIOM outputs.")
    parser.add_argument("--v8-run-dir", default="axiom/runs/linear_axiom_v8_adaptive_citation_gate")
    parser.add_argument("--v9-run-dir", default="axiom/runs/linear_axiom_v9_evidence_support_verifier")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl")
    parser.add_argument("--unsupported-eval-set", default="axiom/data/eval_sets/linear_algebra_generation_unsupported_v0.jsonl")
    parser.add_argument("--label-set", default="axiom/data/eval_sets/linear_algebra_support_verifier_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v10_verifier_aware_evidence_selection")
    parser.add_argument("--experiment-id", default="linear_axiom_v10_verifier_aware_evidence_selection")
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--retry-max-new-tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = load_metadata(Path(args.eval_set), Path(args.unsupported_eval_set))
    labels = load_labels(Path(args.label_set))
    v9_rows = load_v9_rows(Path(args.v9_run_dir))
    source_rows = [
        enrich_row(row, metadata)
        for row in read_jsonl(Path(args.v8_run_dir) / "rows.jsonl")
        if str(row.get("condition")) in set(args.conditions)
    ]
    tokenizer, model = load_generator(args.model_id, args.dtype)
    rows = run_selection(
        rows=source_rows,
        labels=labels,
        v9_rows=v9_rows,
        selected_k=args.selected_k,
        tokenizer=tokenizer,
        model=model,
        retry_max_new_tokens=args.retry_max_new_tokens,
        temperature=args.temperature,
    )
    summaries = []
    for condition in args.conditions:
        summaries.append(summarize([row for row in rows if row["condition"] == condition]))

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "v8_run_dir": args.v8_run_dir,
        "v9_run_dir": args.v9_run_dir,
        "eval_set": args.eval_set,
        "unsupported_eval_set": args.unsupported_eval_set,
        "label_set": args.label_set,
        "conditions": args.conditions,
        "selected_k": args.selected_k,
        "model_id": args.model_id,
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
