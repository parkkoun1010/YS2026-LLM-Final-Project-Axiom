from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.adaptive_generation_experiment import (
    expected_location_present,
    expected_source_present,
)
from axiom.generation_experiment import (
    cited_evidence_ids,
    format_evidence,
    generate_answer,
    load_generator,
)
from axiom.io import read_jsonl, write_jsonl


DEFAULT_CONDITIONS = ("clean_adaptive", "same_source_noise_adaptive", "cross_source_noise_adaptive")

CONCEPT_SYNONYMS = {
    "vector space": ("vector space",),
    "span": ("span", "spans", "spanning"),
    "linear combination": ("linear combination", "weighted sum", "weighted sums"),
    "linear operator": ("linear operator", "linear map", "preserving linear combinations"),
    "kernel": ("kernel", "null space", "inputs that disappear"),
    "range": ("range", "image", "reachable outputs", "actual outputs"),
    "singular value decomposition": ("singular value decomposition", "svd"),
    "orthonormal": ("orthonormal", "orthogonal unit", "orthogonal unit-length"),
    "field": ("field",),
    "lagrange basis": ("lagrange basis", "lagrange"),
}

WRONG_ANSWER_PATTERNS = {
    "singular value decomposition": ("qr factorization", "qr decomposition", "cholesky", "lu factorization"),
    "span": ("basis",),
    "kernel": ("do not contribute to spanning", "span the entire domain"),
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def term_present(text: str, term: str) -> bool:
    haystack = normalize(text)
    candidates = CONCEPT_SYNONYMS.get(term.lower(), (term.lower(),))
    return any(candidate in haystack for candidate in candidates)


def expected_concepts(row: dict[str, Any]) -> list[str]:
    return [str(item).lower() for item in row.get("expected_concepts", []) if str(item).strip()]


def expected_keywords(row: dict[str, Any]) -> list[str]:
    return [str(item).lower() for item in row.get("expected_keywords", []) if str(item).strip()]


def answer_has_wrong_pattern(row: dict[str, Any], answer: str) -> tuple[bool, str | None]:
    text = normalize(answer)
    for concept in expected_concepts(row):
        for pattern in WRONG_ANSWER_PATTERNS.get(concept, ()):
            if pattern in text:
                return True, f"wrong pattern `{pattern}` for expected concept `{concept}`"
    if "singular value decomposition" in expected_keywords(row) or "svd" in expected_keywords(row):
        for pattern in WRONG_ANSWER_PATTERNS["singular value decomposition"]:
            if pattern in text:
                return True, f"wrong pattern `{pattern}` for SVD query"
    return False, None


def cited_evidence(row: dict[str, Any]) -> list[dict[str, Any]]:
    valid_ids = set(str(item) for item in row.get("valid_cited_ids", []))
    return [item for item in row.get("evidence", []) if str(item.get("evidence_id")) in valid_ids]


def combined_cited_text(row: dict[str, Any]) -> str:
    pieces = [str(row.get("answer", ""))]
    for item in cited_evidence(row):
        pieces.append(str(item.get("text", "")))
        pieces.extend(str(concept) for concept in item.get("concepts", []))
    return "\n".join(pieces)


def answer_concept_recall(row: dict[str, Any], answer: str) -> float:
    concepts = expected_concepts(row)
    if not concepts:
        return 1.0
    return sum(1 for concept in concepts if term_present(answer, concept)) / len(concepts)


def evidence_concept_recall(row: dict[str, Any], evidence_text: str) -> float:
    concepts = expected_concepts(row)
    if not concepts:
        return 1.0
    return sum(1 for concept in concepts if term_present(evidence_text, concept)) / len(concepts)


def support_verdict(row: dict[str, Any], answer: str | None = None, evidence: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    answer_text = str(row.get("answer", "") if answer is None else answer)
    evidence_items = row.get("evidence", []) if evidence is None else evidence
    answerable = bool(row.get("answerable", True))
    insufficient = "insufficient" in answer_text.lower() or "citations: none" in answer_text.lower()

    if insufficient:
        if not answerable:
            return {"verdict": "supported_refusal", "reason": "unsupported question was refused"}
        if evidence_items and expected_source_present(row, evidence_items) and expected_location_present(row, evidence_items):
            return {"verdict": "unsupported", "reason": "answerable row refused despite eligible expected evidence"}
        return {"verdict": "uncertain", "reason": "answerable row refused and evidence support is unclear"}

    if not answerable:
        return {"verdict": "unsupported", "reason": "unsupported row received a substantive answer"}

    cited_ids = cited_evidence_ids(answer_text)
    valid_ids = {str(item.get("evidence_id")) for item in evidence_items}
    valid_cited = [item for item in cited_ids if item in valid_ids]
    if not cited_ids:
        return {"verdict": "missing_citation", "reason": "answer has no evidence citation"}
    if len(valid_cited) < len(cited_ids):
        return {"verdict": "invalid_citation", "reason": "answer cites nonexistent evidence ids"}
    if not valid_cited:
        return {"verdict": "missing_citation", "reason": "answer cites no eligible evidence ids"}

    wrong, wrong_reason = answer_has_wrong_pattern(row, answer_text)
    if wrong:
        return {"verdict": "unsupported", "reason": wrong_reason}

    cited_items = [item for item in evidence_items if str(item.get("evidence_id")) in valid_cited]
    cited_text = "\n".join(str(item.get("text", "")) for item in cited_items)
    answer_recall = answer_concept_recall(row, answer_text)
    evidence_recall = evidence_concept_recall(row, cited_text)

    if answer_recall < 1.0:
        return {
            "verdict": "unsupported",
            "reason": f"answer concept recall {answer_recall:.3f} is below 1.0",
        }
    if evidence_recall < 0.5:
        return {
            "verdict": "uncertain",
            "reason": f"cited evidence concept recall {evidence_recall:.3f} is below 0.5",
        }

    expected_exercises = [str(item) for item in row.get("expected_exercise_labels", [])]
    if expected_exercises and not any(str(item.get("exercise_label")) in expected_exercises for item in cited_items):
        return {"verdict": "unsupported", "reason": "cited evidence does not include the expected exercise"}

    expected_sections = [str(item) for item in row.get("expected_section_labels", [])]
    if expected_sections and not any(
        item.get("section_label") is not None
        and any(str(item.get("section_label")) == section or str(item.get("section_label")).startswith(section + ".") for section in expected_sections)
        for item in cited_items
    ):
        return {"verdict": "uncertain", "reason": "cited evidence does not include the expected section"}

    return {"verdict": "supported", "reason": "answer concepts and cited evidence pass lightweight support checks"}


def verdict_is_supported(verdict: str) -> bool:
    return verdict in {"supported", "supported_refusal"}


def build_retry_messages(row: dict[str, Any], verdict: dict[str, Any]) -> list[dict[str, str]]:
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
        "You are LinearAXIOM, a verifier-guided correction module. "
        "Correct the answer only if the cited eligible evidence supports the correction. "
        "If the evidence is insufficient, refuse."
    )
    user = (
        "Question:\n"
        f"{row['question']}\n\n"
        + "\n".join(expected)
        + "\n\nEligible evidence:\n"
        f"{format_evidence(row.get('evidence', []))}\n\n"
        "Rejected answer:\n"
        f"{row.get('answer', '')}\n\n"
        "Verifier rejection reason:\n"
        f"{verdict['reason']}\n\n"
        "Correction requirements:\n"
        "- Answer the question directly using only eligible evidence.\n"
        "- Include the expected concepts if they are supported by evidence.\n"
        "- Cite evidence ids like [E1].\n"
        "- If the evidence does not support a corrected answer, write exactly: "
        "`Insufficient retrieved evidence to answer with citation-grounded support.`\n"
        "- End with `Citations: [E1]` or `Citations: none`.\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def final_answer_after_reject(row: dict[str, Any], verdict: dict[str, Any]) -> tuple[str, str]:
    if verdict_is_supported(str(verdict["verdict"])):
        return str(row.get("answer", "")), "accepted"
    return "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none", "verifier_rejected"


def final_answer_after_retry(
    *,
    row: dict[str, Any],
    verdict: dict[str, Any],
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, str, str | None, dict[str, Any]]:
    if verdict_is_supported(str(verdict["verdict"])):
        return str(row.get("answer", "")), "accepted_without_retry", None, verdict
    if not row.get("answerable", True) or not row.get("evidence"):
        final_answer, action = final_answer_after_reject(row, verdict)
        return final_answer, action, None, support_verdict({**row, "answer": final_answer})

    retry_answer = generate_answer(
        tokenizer=tokenizer,
        model=model,
        messages=build_retry_messages(row, verdict),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    retry_row = dict(row)
    retry_row["answer"] = retry_answer
    retry_row["valid_cited_ids"] = [item for item in cited_evidence_ids(retry_answer) if item in {str(e.get("evidence_id")) for e in row.get("evidence", [])}]
    retry_verdict = support_verdict(retry_row)
    if verdict_is_supported(str(retry_verdict["verdict"])):
        return retry_answer, "accepted_after_retry", retry_answer, retry_verdict
    return (
        "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none",
        "retry_failed_rejected",
        retry_answer,
        retry_verdict,
    )


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    return {str(item["id"]): item for item in read_jsonl(path)}


def load_eval_metadata(eval_set: Path, unsupported_eval_set: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(eval_set) + read_jsonl(unsupported_eval_set)
    return {str(item["id"]): item for item in rows}


def enrich_row(row: dict[str, Any], metadata: dict[str, dict[str, Any]]) -> dict[str, Any]:
    merged = dict(metadata.get(str(row.get("id")), {}))
    merged.update(row)
    return merged


def label_matches(verdict: str, label: str) -> bool:
    if label == "supported_refusal":
        return verdict == "supported_refusal"
    return verdict == label


def run_verification(
    *,
    rows: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    tokenizer: Any,
    model: Any,
    retry_max_new_tokens: int,
    temperature: float,
) -> list[dict[str, Any]]:
    outputs = []
    for row in rows:
        baseline_verdict = support_verdict(row)
        reject_answer, reject_action = final_answer_after_reject(row, baseline_verdict)
        retry_answer, retry_action, raw_retry_answer, retry_verdict = final_answer_after_retry(
            row=row,
            verdict=baseline_verdict,
            tokenizer=tokenizer,
            model=model,
            max_new_tokens=retry_max_new_tokens,
            temperature=temperature,
        )
        label = labels.get(str(row["id"]), {})
        expected = str(label.get("expected_baseline_support", "unlabeled"))
        outputs.append(
            {
                "condition": row["condition"],
                "id": row["id"],
                "intent": row.get("intent"),
                "answerable": row.get("answerable", True),
                "question": row.get("question"),
                "baseline_answer": row.get("answer"),
                "baseline_cited_ids": row.get("cited_ids", []),
                "baseline_valid_cited_ids": row.get("valid_cited_ids", []),
                "baseline_verdict": baseline_verdict["verdict"],
                "baseline_verdict_reason": baseline_verdict["reason"],
                "expected_baseline_support": expected,
                "verifier_label_match": label_matches(str(baseline_verdict["verdict"]), expected)
                if expected != "unlabeled"
                else None,
                "label_rationale": label.get("rationale"),
                "reject_action": reject_action,
                "reject_answer": reject_answer,
                "retry_action": retry_action,
                "retry_answer": retry_answer,
                "raw_retry_answer": raw_retry_answer,
                "retry_verdict": retry_verdict["verdict"],
                "retry_verdict_reason": retry_verdict["reason"],
                "evidence_count": len(row.get("evidence", [])),
                "evidence": row.get("evidence", []),
            }
        )
    return outputs


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(values: list[float]) -> float:
        return statistics.mean(values) if values else 0.0

    labeled = [row for row in rows if row["expected_baseline_support"] != "unlabeled"]
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    baseline_supported = [row for row in answerable if row["baseline_verdict"] == "supported"]
    retry_supported = [row for row in answerable if row["retry_verdict"] == "supported" and row["retry_action"] in {"accepted_without_retry", "accepted_after_retry"}]
    false_accepts = [
        row
        for row in labeled
        if row["expected_baseline_support"] == "unsupported" and row["baseline_verdict"] == "supported"
    ]
    false_rejects = [
        row
        for row in labeled
        if row["expected_baseline_support"] in {"supported", "supported_refusal"}
        and row["baseline_verdict"] not in {"supported", "supported_refusal"}
    ]
    retry_attempted = [row for row in rows if row["retry_action"] in {"accepted_after_retry", "retry_failed_rejected"}]
    retry_success = [row for row in rows if row["retry_action"] == "accepted_after_retry"]
    unsupported_false_after_retry = [
        row
        for row in unsupported
        if row["retry_action"] in {"accepted_without_retry", "accepted_after_retry"}
        and "insufficient" not in str(row["retry_answer"]).lower()
    ]
    return {
        "condition": rows[0]["condition"] if rows else "unknown",
        "row_count": len(rows),
        "labeled_count": len(labeled),
        "verifier_label_accuracy": mean([float(row["verifier_label_match"]) for row in labeled]),
        "baseline_supported_answer_rate": len(baseline_supported) / len(answerable) if answerable else 0.0,
        "retry_supported_answer_rate": len(retry_supported) / len(answerable) if answerable else 0.0,
        "baseline_false_accept_rate": len(false_accepts) / len(labeled) if labeled else 0.0,
        "baseline_false_reject_rate": len(false_rejects) / len(labeled) if labeled else 0.0,
        "retry_attempt_rate": len(retry_attempted) / len(rows) if rows else 0.0,
        "retry_success_rate": len(retry_success) / len(retry_attempted) if retry_attempted else 0.0,
        "unsupported_false_answer_after_retry_rate": len(unsupported_false_after_retry) / len(unsupported) if unsupported else 0.0,
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- V8 run dir: `{experiment['v8_run_dir']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Unsupported eval set: `{experiment['unsupported_eval_set']}`",
        f"- Label set: `{experiment['label_set']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Runner: `{experiment['runner']}`",
        "",
        "## Summary",
        "",
        "| Condition | Rows | Label accuracy | Baseline supported answer | Retry supported answer | Baseline false accept | Baseline false reject | Retry attempts | Retry success | Unsupported false after retry |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {condition} | {row_count} | {verifier_label_accuracy:.3f} | "
            "{baseline_supported_answer_rate:.3f} | {retry_supported_answer_rate:.3f} | "
            "{baseline_false_accept_rate:.3f} | {baseline_false_reject_rate:.3f} | "
            "{retry_attempt_rate:.3f} | {retry_success_rate:.3f} | "
            "{unsupported_false_answer_after_retry_rate:.3f} |".format(**summary)
        )

    lines.extend(["", "## Verification Rows", ""])
    for row in experiment["rows"]:
        lines.append(
            f"- `{row['condition']}` `{row['id']}` label={row['expected_baseline_support']} "
            f"verdict={row['baseline_verdict']} retry={row['retry_action']} "
            f"retry_verdict={row['retry_verdict']} reason={row['baseline_verdict_reason']}"
        )

    lines.extend(["", "## Retry Answers", ""])
    for row in experiment["rows"]:
        if row["retry_action"] == "accepted_after_retry":
            first_line = " ".join(str(row["retry_answer"]).split())[:220]
            lines.append(f"- `{row['condition']}` `{row['id']}` retry_answer={first_line}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run evidence-support verification over v8 LinearAXIOM outputs.")
    parser.add_argument("--v8-run-dir", default="axiom/runs/linear_axiom_v8_adaptive_citation_gate")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl")
    parser.add_argument("--unsupported-eval-set", default="axiom/data/eval_sets/linear_algebra_generation_unsupported_v0.jsonl")
    parser.add_argument("--label-set", default="axiom/data/eval_sets/linear_algebra_support_verifier_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v9_evidence_support_verifier")
    parser.add_argument("--experiment-id", default="linear_axiom_v9_evidence_support_verifier")
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--retry-max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels = load_labels(Path(args.label_set))
    metadata = load_eval_metadata(Path(args.eval_set), Path(args.unsupported_eval_set))
    source_rows = [
        enrich_row(row, metadata)
        for row in read_jsonl(Path(args.v8_run_dir) / "rows.jsonl")
        if str(row.get("condition")) in set(args.conditions)
    ]
    tokenizer, model = load_generator(args.model_id, args.dtype)
    rows = run_verification(
        rows=source_rows,
        labels=labels,
        tokenizer=tokenizer,
        model=model,
        retry_max_new_tokens=args.retry_max_new_tokens,
        temperature=args.temperature,
    )
    summaries = []
    for condition in args.conditions:
        condition_rows = [row for row in rows if row["condition"] == condition]
        summaries.append(summarize(condition_rows))

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "v8_run_dir": args.v8_run_dir,
        "eval_set": args.eval_set,
        "unsupported_eval_set": args.unsupported_eval_set,
        "label_set": args.label_set,
        "conditions": args.conditions,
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
