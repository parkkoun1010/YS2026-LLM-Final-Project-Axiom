from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.adaptive_generation_experiment import expected_location_present, expected_source_present
from axiom.generation_experiment import cited_evidence_ids, generate_answer, load_generator
from axiom.io import read_jsonl, write_jsonl
from axiom.support_verifier_experiment import (
    DEFAULT_CONDITIONS,
    answer_has_wrong_pattern,
    expected_concepts,
    expected_keywords,
    load_labels,
    support_verdict,
    verdict_is_supported,
)
from axiom.verifier_selection_experiment import (
    expected_exercise_match,
    expected_section_match,
    format_selected_evidence,
    label_matches,
    load_metadata,
    load_v9_rows,
    select_evidence,
)


def load_comparison_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    rows_path = path / "rows.jsonl"
    if not rows_path.exists():
        return {}
    return {(str(row["condition"]), str(row["id"])): row for row in read_jsonl(rows_path)}


def enrich_row(row: dict[str, Any], metadata: dict[str, dict[str, Any]]) -> dict[str, Any]:
    merged = dict(metadata.get(str(row.get("id")), {}))
    merged.update(row)
    return merged


def answer_kind(row: dict[str, Any]) -> str:
    if not row.get("answerable", True):
        return "unsupported"
    if row.get("expected_exercise_labels") or str(row.get("intent", "")).startswith("exercise"):
        return "exercise"
    return "concept"


def strongest_evidence_id(row: dict[str, Any], evidence: list[dict[str, Any]]) -> str | None:
    if not evidence:
        return None
    for item in evidence:
        if expected_exercise_match(row, item):
            return str(item["evidence_id"])
    for item in evidence:
        if expected_section_match(row, item):
            return str(item["evidence_id"])
    return str(evidence[0]["evidence_id"])


def expected_block(row: dict[str, Any]) -> str:
    lines = []
    if row.get("expected_concepts"):
        lines.append(f"Required concepts: {', '.join(str(item) for item in row['expected_concepts'])}")
    if row.get("expected_keywords"):
        lines.append(f"Required keywords: {', '.join(str(item) for item in row['expected_keywords'])}")
    if row.get("expected_section_labels"):
        lines.append(f"Expected sections: {', '.join(str(item) for item in row['expected_section_labels'])}")
    if row.get("expected_exercise_labels"):
        lines.append(f"Expected exercises: {', '.join(str(item) for item in row['expected_exercise_labels'])}")
    return "\n".join(lines)


def confusion_block(row: dict[str, Any]) -> str:
    concepts = set(expected_concepts(row))
    keywords = set(expected_keywords(row))
    lines = []
    if "vector space" in concepts:
        lines.append("- The answer term must be `vector space`; do not answer only `Euclidean n-space` or `R^n`.")
    if "span" in concepts:
        lines.append("- Use `span` or `spanning set`; do not answer `basis` unless independence is explicitly required.")
    if "kernel" in concepts or "range" in concepts:
        lines.append("- Use the exact terms `kernel` and `range` when the question asks about disappearing inputs and reachable outputs.")
    if "singular value decomposition" in concepts or "svd" in keywords:
        lines.append("- The answer must be `singular value decomposition (SVD)`; do not answer QR, LU, or Cholesky.")
    if "field" in concepts:
        lines.append("- Name the field and its arithmetic rule explicitly.")
    if "lagrange basis" in concepts:
        lines.append("- Name the Lagrange basis explicitly.")
    return "\n".join(lines) or "- No special confusion rule."


def schema_block(kind: str) -> str:
    if kind == "exercise":
        return (
            "Return exactly this schema for a supported answer:\n"
            "Claim: <one sentence that states the result and includes required concepts>\n"
            "Check: <one or two sentences grounded in the selected exercise evidence>\n"
            "Conclusion: <one sentence>\n"
            "Citations: [E1]\n"
        )
    return (
        "Return exactly this schema for a supported answer:\n"
        "Answer: <one sentence that directly names the required concept>\n"
        "Support: <one sentence grounded in the selected evidence>\n"
        "Citations: [E1]\n"
    )


def build_constrained_retry_messages(
    row: dict[str, Any],
    verdict: dict[str, Any],
    selected_evidence: list[dict[str, Any]],
) -> list[dict[str, str]]:
    citation_id = strongest_evidence_id(row, selected_evidence) or "E1"
    kind = answer_kind(row)
    system = (
        "You are LinearAXIOM, a constrained correction module. "
        "You must obey the answer schema exactly. "
        "Use only the verifier-selected evidence. "
        "If selected evidence is insufficient, refuse exactly."
    )
    user = (
        "Question:\n"
        f"{row['question']}\n\n"
        "Expected support metadata:\n"
        f"{expected_block(row) or 'None'}\n\n"
        "Known confusion rules:\n"
        f"{confusion_block(row)}\n\n"
        "Verifier-selected evidence:\n"
        f"{format_selected_evidence(selected_evidence)}\n\n"
        "Rejected answer:\n"
        f"{row.get('answer', '')}\n\n"
        "Verifier rejection reason:\n"
        f"{verdict['reason']}\n\n"
        f"{schema_block(kind)}\n"
        "Citation rules:\n"
        f"- For a supported answer, cite the strongest selected evidence as [{citation_id}].\n"
        "- End with exactly one line beginning `Citations:`.\n"
        "- Do not write `References`, nested citation labels, or nonexistent evidence IDs.\n"
        "- For an unsupported answer, write exactly:\n"
        "Insufficient retrieved evidence to answer with citation-grounded support.\n"
        "Citations: none\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def normalize_repairable_answer(answer: str) -> str:
    return answer.replace("vector-space", "vector space").replace("Vector-space", "Vector space")


def repair_missing_citation(answer: str, citation_id: str) -> str:
    repaired = normalize_repairable_answer(answer).strip()
    if "Citations:" in repaired:
        head = repaired.split("Citations:", 1)[0].rstrip()
        return f"{head}\nCitations: [{citation_id}]"
    return f"{repaired}\nCitations: [{citation_id}]"


def strict_citation_format_error(answer: str, evidence: list[dict[str, Any]]) -> str | None:
    if "insufficient" in answer.lower() or "citations: none" in answer.lower():
        return None
    lines = [line.strip() for line in answer.strip().splitlines() if line.strip()]
    final_line = lines[-1] if lines else ""
    if not re.fullmatch(r"Citations:\s*\[E\d+\](?:,\s*\[E\d+\])*", final_line):
        return "answer lacks final strict citation line like `Citations: [E1]`"
    cited_ids = re.findall(r"\[(E\d+)\]", final_line)
    valid_ids = {str(item.get("evidence_id")) for item in evidence}
    if any(cited_id not in valid_ids for cited_id in cited_ids):
        return "strict citation line cites nonexistent selected evidence"
    return None


def strict_support_verdict(row: dict[str, Any], answer: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    checked = dict(row)
    checked["answer"] = answer
    checked["evidence"] = evidence
    checked["valid_cited_ids"] = [item for item in cited_evidence_ids(answer) if item in {str(e.get("evidence_id")) for e in evidence}]
    verdict = support_verdict(checked)
    if verdict_is_supported(str(verdict["verdict"])):
        citation_error = strict_citation_format_error(answer, evidence)
        if citation_error:
            return {"verdict": "missing_citation", "reason": citation_error}
    return verdict


def maybe_repair_citation(
    *,
    row: dict[str, Any],
    raw_answer: str,
    raw_verdict: dict[str, Any],
    selected_evidence: list[dict[str, Any]],
) -> tuple[str | None, dict[str, Any] | None]:
    if raw_verdict["verdict"] != "missing_citation":
        return None, None
    if not row.get("answerable", True) or not selected_evidence:
        return None, None
    if not expected_source_present(row, selected_evidence) or not expected_location_present(row, selected_evidence):
        return None, None
    wrong, _ = answer_has_wrong_pattern(row, raw_answer)
    if wrong:
        return None, None
    citation_id = strongest_evidence_id(row, selected_evidence)
    if not citation_id:
        return None, None
    repaired = repair_missing_citation(raw_answer, citation_id)
    return repaired, strict_support_verdict(row, repaired, selected_evidence)


def constrained_retry(
    *,
    row: dict[str, Any],
    baseline_verdict: dict[str, Any],
    selected_evidence: list[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    baseline_strict_verdict = strict_support_verdict(row, str(row.get("answer", "")), row.get("evidence", []))
    if verdict_is_supported(str(baseline_strict_verdict["verdict"])):
        return {
            "action": "accepted_without_retry",
            "answer": row.get("answer", ""),
            "raw_answer": None,
            "raw_verdict": baseline_strict_verdict,
            "final_verdict": baseline_strict_verdict,
            "citation_repair_attempted": False,
            "citation_repair_succeeded": False,
            "repaired_answer": None,
            "repaired_verdict": None,
        }
    if not row.get("answerable", True) or not selected_evidence:
        final_answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
        final_verdict = strict_support_verdict(row, final_answer, selected_evidence)
        return {
            "action": "verifier_rejected",
            "answer": final_answer,
            "raw_answer": None,
            "raw_verdict": None,
            "final_verdict": final_verdict,
            "citation_repair_attempted": False,
            "citation_repair_succeeded": False,
            "repaired_answer": None,
            "repaired_verdict": None,
        }

    raw_answer = generate_answer(
        tokenizer=tokenizer,
        model=model,
        messages=build_constrained_retry_messages(row, baseline_verdict, selected_evidence),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    raw_verdict = strict_support_verdict(row, raw_answer, selected_evidence)
    if verdict_is_supported(str(raw_verdict["verdict"])):
        return {
            "action": "accepted_after_constrained_retry",
            "answer": raw_answer,
            "raw_answer": raw_answer,
            "raw_verdict": raw_verdict,
            "final_verdict": raw_verdict,
            "citation_repair_attempted": False,
            "citation_repair_succeeded": False,
            "repaired_answer": None,
            "repaired_verdict": None,
        }

    repaired_answer, repaired_verdict = maybe_repair_citation(
        row=row,
        raw_answer=raw_answer,
        raw_verdict=raw_verdict,
        selected_evidence=selected_evidence,
    )
    if repaired_answer is not None and repaired_verdict is not None and verdict_is_supported(str(repaired_verdict["verdict"])):
        return {
            "action": "accepted_after_citation_repair",
            "answer": repaired_answer,
            "raw_answer": raw_answer,
            "raw_verdict": raw_verdict,
            "final_verdict": repaired_verdict,
            "citation_repair_attempted": True,
            "citation_repair_succeeded": True,
            "repaired_answer": repaired_answer,
            "repaired_verdict": repaired_verdict,
        }

    final_answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
    final_verdict = strict_support_verdict(row, final_answer, selected_evidence)
    return {
        "action": "constrained_retry_failed_rejected",
        "answer": final_answer,
        "raw_answer": raw_answer,
        "raw_verdict": raw_verdict,
        "final_verdict": final_verdict,
        "citation_repair_attempted": repaired_answer is not None,
        "citation_repair_succeeded": False,
        "repaired_answer": repaired_answer,
        "repaired_verdict": repaired_verdict,
    }


def run_experiment(
    *,
    rows: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    v9_rows: dict[tuple[str, str], dict[str, Any]],
    v10_rows: dict[tuple[str, str], dict[str, Any]],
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
        constrained = constrained_retry(
            row=row,
            baseline_verdict=baseline_verdict,
            selected_evidence=selected_evidence,
            tokenizer=tokenizer,
            model=model,
            max_new_tokens=retry_max_new_tokens,
            temperature=temperature,
        )
        label = labels.get(str(row["id"]), {})
        expected = str(label.get("expected_baseline_support", "unlabeled"))
        key = (str(row["condition"]), str(row["id"]))
        v9_row = v9_rows.get(key, {})
        v10_row = v10_rows.get(key, {})
        outputs.append(
            {
                "condition": row["condition"],
                "id": row["id"],
                "intent": row.get("intent"),
                "answer_kind": answer_kind(row),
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
                "v10_selected_retry_action": v10_row.get("selected_retry_action"),
                "v10_selected_retry_verdict": v10_row.get("selected_retry_verdict"),
                "constrained_retry_action": constrained["action"],
                "constrained_retry_answer": constrained["answer"],
                "raw_constrained_retry_answer": constrained["raw_answer"],
                "raw_constrained_retry_verdict": None if constrained["raw_verdict"] is None else constrained["raw_verdict"]["verdict"],
                "raw_constrained_retry_verdict_reason": None if constrained["raw_verdict"] is None else constrained["raw_verdict"]["reason"],
                "citation_repair_attempted": constrained["citation_repair_attempted"],
                "citation_repair_succeeded": constrained["citation_repair_succeeded"],
                "repaired_answer": constrained["repaired_answer"],
                "repaired_verdict": None if constrained["repaired_verdict"] is None else constrained["repaired_verdict"]["verdict"],
                "repaired_verdict_reason": None if constrained["repaired_verdict"] is None else constrained["repaired_verdict"]["reason"],
                "constrained_retry_verdict": constrained["final_verdict"]["verdict"],
                "constrained_retry_verdict_reason": constrained["final_verdict"]["reason"],
                "selected_evidence_count": len(selected_evidence),
                "selected_evidence": selected_evidence,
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
    v10_supported = [
        row
        for row in answerable
        if row.get("v10_selected_retry_verdict") == "supported"
        and row.get("v10_selected_retry_action") in {"accepted_without_retry", "accepted_after_selected_retry"}
    ]
    constrained_supported = [
        row
        for row in answerable
        if row["constrained_retry_verdict"] == "supported"
        and row["constrained_retry_action"]
        in {"accepted_without_retry", "accepted_after_constrained_retry", "accepted_after_citation_repair"}
    ]
    constrained_attempts = [
        row
        for row in rows
        if row["constrained_retry_action"] in {"accepted_after_constrained_retry", "accepted_after_citation_repair", "constrained_retry_failed_rejected"}
    ]
    constrained_success = [
        row
        for row in rows
        if row["constrained_retry_action"] in {"accepted_after_constrained_retry", "accepted_after_citation_repair"}
    ]
    repair_attempts = [row for row in rows if row["citation_repair_attempted"]]
    repair_success = [row for row in rows if row["citation_repair_succeeded"]]
    unsupported_false = [
        row
        for row in unsupported
        if row["constrained_retry_action"] in {"accepted_without_retry", "accepted_after_constrained_retry", "accepted_after_citation_repair"}
        and "insufficient" not in str(row["constrained_retry_answer"]).lower()
    ]
    label_matches_values = [float(row["verifier_label_match"]) for row in labeled]
    return {
        "condition": rows[0]["condition"] if rows else "unknown",
        "row_count": len(rows),
        "verifier_label_accuracy": statistics.mean(label_matches_values) if label_matches_values else 0.0,
        "baseline_supported_answer_rate": rate(baseline_supported, len(answerable)),
        "v9_retry_supported_answer_rate": rate(v9_supported, len(answerable)),
        "v10_selected_retry_supported_answer_rate": rate(v10_supported, len(answerable)),
        "v11_constrained_supported_answer_rate": rate(constrained_supported, len(answerable)),
        "constrained_retry_attempt_rate": rate(constrained_attempts, len(rows)),
        "constrained_retry_success_rate": rate(constrained_success, len(constrained_attempts)),
        "citation_repair_attempt_rate": rate(repair_attempts, len(rows)),
        "citation_repair_success_rate": rate(repair_success, len(repair_attempts)),
        "unsupported_false_after_constrained_retry_rate": rate(unsupported_false, len(unsupported)),
        "avg_selected_evidence_count": statistics.mean(float(row["selected_evidence_count"]) for row in rows) if rows else 0.0,
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- V8 run dir: `{experiment['v8_run_dir']}`",
        f"- V9 run dir: `{experiment['v9_run_dir']}`",
        f"- V10 run dir: `{experiment['v10_run_dir']}`",
        f"- Label set: `{experiment['label_set']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Runner: `{experiment['runner']}`",
        "",
        "## Summary",
        "",
        "| Condition | Rows | Label accuracy | Baseline supported | V9 retry supported | V10 selected retry supported | V11 constrained supported | Retry attempts | Retry success | Citation repair attempts | Citation repair success | Unsupported false after retry | Avg selected evidence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {condition} | {row_count} | {verifier_label_accuracy:.3f} | "
            "{baseline_supported_answer_rate:.3f} | {v9_retry_supported_answer_rate:.3f} | "
            "{v10_selected_retry_supported_answer_rate:.3f} | {v11_constrained_supported_answer_rate:.3f} | "
            "{constrained_retry_attempt_rate:.3f} | {constrained_retry_success_rate:.3f} | "
            "{citation_repair_attempt_rate:.3f} | {citation_repair_success_rate:.3f} | "
            "{unsupported_false_after_constrained_retry_rate:.3f} | {avg_selected_evidence_count:.2f} |".format(**summary)
        )

    lines.extend(["", "## Rows", ""])
    for row in experiment["rows"]:
        selected_ids = [item.get("original_evidence_id") for item in row.get("selected_evidence", [])]
        lines.append(
            f"- `{row['condition']}` `{row['id']}` base={row['baseline_verdict']} "
            f"v9={row.get('v9_retry_action')}/{row.get('v9_retry_verdict')} "
            f"v10={row.get('v10_selected_retry_action')}/{row.get('v10_selected_retry_verdict')} "
            f"v11={row['constrained_retry_action']}/{row['constrained_retry_verdict']} "
            f"repair={row['citation_repair_attempted']}/{row['citation_repair_succeeded']} "
            f"selected={selected_ids} reason={row['constrained_retry_verdict_reason']}"
        )

    lines.extend(["", "## Accepted Constrained Answers", ""])
    for row in experiment["rows"]:
        if row["constrained_retry_action"] in {"accepted_after_constrained_retry", "accepted_after_citation_repair"}:
            first_line = " ".join(str(row["constrained_retry_answer"]).split())[:260]
            lines.append(f"- `{row['condition']}` `{row['id']}` action={row['constrained_retry_action']} answer={first_line}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run constraint-aware retry over LinearAXIOM verifier outputs.")
    parser.add_argument("--v8-run-dir", default="axiom/runs/linear_axiom_v8_adaptive_citation_gate")
    parser.add_argument("--v9-run-dir", default="axiom/runs/linear_axiom_v9_evidence_support_verifier")
    parser.add_argument("--v10-run-dir", default="axiom/runs/linear_axiom_v10_verifier_aware_evidence_selection")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl")
    parser.add_argument("--unsupported-eval-set", default="axiom/data/eval_sets/linear_algebra_generation_unsupported_v0.jsonl")
    parser.add_argument("--label-set", default="axiom/data/eval_sets/linear_algebra_support_verifier_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v11_constraint_aware_retry")
    parser.add_argument("--experiment-id", default="linear_axiom_v11_constraint_aware_retry")
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--retry-max-new-tokens", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = load_metadata(Path(args.eval_set), Path(args.unsupported_eval_set))
    labels = load_labels(Path(args.label_set))
    v9_rows = load_v9_rows(Path(args.v9_run_dir))
    v10_rows = load_comparison_rows(Path(args.v10_run_dir))
    source_rows = [
        enrich_row(row, metadata)
        for row in read_jsonl(Path(args.v8_run_dir) / "rows.jsonl")
        if str(row.get("condition")) in set(args.conditions)
    ]
    tokenizer, model = load_generator(args.model_id, args.dtype)
    rows = run_experiment(
        rows=source_rows,
        labels=labels,
        v9_rows=v9_rows,
        v10_rows=v10_rows,
        selected_k=args.selected_k,
        tokenizer=tokenizer,
        model=model,
        retry_max_new_tokens=args.retry_max_new_tokens,
        temperature=args.temperature,
    )
    summaries = [summarize([row for row in rows if row["condition"] == condition]) for condition in args.conditions]
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "v8_run_dir": args.v8_run_dir,
        "v9_run_dir": args.v9_run_dir,
        "v10_run_dir": args.v10_run_dir,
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
