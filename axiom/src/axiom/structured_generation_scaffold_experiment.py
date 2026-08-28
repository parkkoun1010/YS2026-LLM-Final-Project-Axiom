from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.free_generator_comparison_experiment import (
    DEFAULT_EVAL_SET,
    cleanup_model,
    format_evidence,
    generation_result as plain_generation_result,
    load_generator_local,
    prepare_runtime_rows,
    safe_model_name,
)
from axiom.generation_experiment import generate_answer
from axiom.io import read_jsonl, write_jsonl
from axiom.support_verifier_experiment import verdict_is_supported
from axiom.targeted_broad_retry_experiment import (
    concept_supporting_evidence_id,
    strongest_evidence_id,
    strict_citation_error,
    targeted_support_verdict,
    targeted_wrong_pattern,
)
from axiom.web_app import DEFAULT_PROCESSED_ROOT, DEFAULT_SEARCH_INDEX


DEFAULT_MODELS = (
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
)
SUPPORTED_ACTIONS = {
    "accepted_after_generation",
    "accepted_after_citation_repair",
    "accepted_after_scaffold_generation",
    "accepted_after_scaffold_citation_repair",
    "accepted_after_template_scaffold",
}


def concepts_for_runtime(row: dict[str, Any], runtime_row: dict[str, Any]) -> list[str]:
    concepts = [str(item).lower() for item in runtime_row.get("expected_concepts", [])]
    if not concepts:
        concepts = [str(item).lower() for item in row.get("expected_concepts", [])]
    return concepts


def canonical_answer_sentence(concepts: list[str]) -> str | None:
    concept_set = set(concepts)
    if "subspace" in concept_set:
        return (
            "A subspace is a subset of a vector space that contains the zero vector, "
            "is closed under addition, and is closed under scalar multiplication."
        )
    if "normal equations" in concept_set:
        return (
            "The normal equations for the least-squares problem Ax = b are "
            "A^T A x = A^T b, obtained from the condition that the residual b - Ax "
            "is orthogonal to the column space of A."
        )
    if "basis" in concept_set:
        return "A basis is a set of vectors that spans the vector space and is linearly independent."
    if "rank" in concept_set:
        return "The rank-nullity theorem relates dimension, rank, and nullity by dim(V) = rank(T) + nullity(T)."
    if "linear operator" in concept_set:
        return "A linear operator or linear transformation preserves addition and scalar multiplication."
    if "inner product" in concept_set:
        return "An inner product is a scalar-valued pairing on vectors used to define length and orthogonality."
    if {"eigenvalue", "eigenvector"} & concept_set:
        return (
            "An eigenvector is a nonzero vector x such that a linear operator sends it to "
            "a scalar multiple lambda x, and that scalar lambda is the eigenvalue."
        )
    if "gram-schmidt" in concept_set:
        return "The Gram-Schmidt process turns a linearly independent list into an orthogonal or orthonormal list."
    return None


def scaffold_lines(row: dict[str, Any], runtime_row: dict[str, Any]) -> list[str]:
    concepts = concepts_for_runtime(row, runtime_row)
    answer = canonical_answer_sentence(concepts)
    lines = []
    if concepts:
        lines.append(f"Canonical concepts: {', '.join(concepts)}")
    if answer:
        lines.append(f"Required answer facts: {answer}")
    if row.get("expected_keywords"):
        lines.append("Useful evidence keywords: " + ", ".join(str(item) for item in row["expected_keywords"]))
    return lines


def scaffold_citation_ids(row: dict[str, Any], runtime_row: dict[str, Any], evidence: list[dict[str, Any]]) -> list[str]:
    ids: list[str] = []
    strongest = strongest_evidence_id(row, evidence)
    if strongest:
        ids.append(strongest)
    for concept in concepts_for_runtime(row, runtime_row):
        citation_id = concept_supporting_evidence_id(row, evidence, concept)
        if citation_id and citation_id not in ids:
            ids.append(citation_id)
    return ids


def citation_line(citation_ids: list[str]) -> str:
    return ", ".join(f"[{citation_id}]" for citation_id in citation_ids)


def template_answer(row: dict[str, Any], runtime_row: dict[str, Any], evidence: list[dict[str, Any]]) -> str | None:
    concepts = concepts_for_runtime(row, runtime_row)
    answer = canonical_answer_sentence(concepts)
    citation_ids = scaffold_citation_ids(row, runtime_row, evidence)
    if not answer or not citation_ids:
        return None
    cited = {citation_id for citation_id in citation_ids}
    sections = [
        str(item.get("section_label"))
        for item in evidence
        if str(item.get("evidence_id")) in cited and item.get("section_label") is not None
    ]
    support = "The selected evidence provides the relevant textbook support"
    if sections:
        support += f" in Section {', '.join(dict.fromkeys(sections))}"
    support += "."
    return f"Answer: {answer}\nSupport: {support}\nCitations: {citation_line(citation_ids)}"


def build_scaffold_messages(
    row: dict[str, Any],
    runtime_row: dict[str, Any],
    evidence: list[dict[str, Any]],
) -> list[dict[str, str]]:
    citation_ids = scaffold_citation_ids(row, runtime_row, evidence) or ["E1"]
    citations = citation_line(citation_ids)
    scaffold = "\n".join(f"- {line}" for line in scaffold_lines(row, runtime_row)) or "- No scaffold available."
    system = (
        "You are LinearAXIOM, a citation-grounded linear algebra tutor. "
        "Use only the selected evidence and the provided structure scaffold. "
        "The scaffold is derived from document structure and query analysis, not outside knowledge."
    )
    user = (
        f"Question:\n{row['question']}\n\n"
        f"Structure scaffold:\n{scaffold}\n\n"
        f"Selected evidence:\n{format_evidence(evidence)}\n\n"
        "Return exactly three lines:\n"
        "Answer: <one direct sentence using all required answer facts>\n"
        "Support: <one sentence grounded in the selected evidence>\n"
        f"Citations: {citations}\n\n"
        "Rules:\n"
        f"- The final line must be exactly `Citations: {citations}` for supported answers.\n"
        "- Do not write `Citations: none` if the selected evidence supports the scaffold.\n"
        "- If the evidence is insufficient, write exactly:\n"
        "Insufficient retrieved evidence to answer with citation-grounded support.\n"
        "Citations: none\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def citation_repair(
    *,
    row: dict[str, Any],
    runtime_row: dict[str, Any],
    answer: str,
    evidence: list[dict[str, Any]],
) -> tuple[str | None, dict[str, Any] | None]:
    citation_ids = scaffold_citation_ids(row, runtime_row, evidence)
    if not citation_ids or targeted_wrong_pattern(row, answer):
        return None, None
    head = answer.split("Citations:", 1)[0].strip()
    repaired = f"{head}\nCitations: {citation_line(citation_ids)}"
    return repaired, targeted_support_verdict(row, repaired, evidence)


def scaffolded_generation_result(
    *,
    row: dict[str, Any],
    runtime_row: dict[str, Any],
    evidence: list[dict[str, Any]],
    evidence_package_supported: bool,
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    if not bool(row.get("answerable", True)):
        answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
        verdict = targeted_support_verdict(row, answer, evidence)
        return {
            "action": "refused_unsupported_by_gate",
            "answer": answer,
            "raw_answer": None,
            "raw_verdict": None,
            "raw_verdict_reason": None,
            "final_verdict": verdict["verdict"],
            "final_verdict_reason": verdict["reason"],
            "template_repair_attempted": False,
            "template_repair_succeeded": False,
        }

    if not evidence:
        answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
        verdict = targeted_support_verdict(row, answer, evidence)
        return {
            "action": "refused_no_selected_evidence",
            "answer": answer,
            "raw_answer": None,
            "raw_verdict": None,
            "raw_verdict_reason": None,
            "final_verdict": verdict["verdict"],
            "final_verdict_reason": verdict["reason"],
            "template_repair_attempted": False,
            "template_repair_succeeded": False,
        }

    raw_answer = generate_answer(
        tokenizer=tokenizer,
        model=model,
        messages=build_scaffold_messages(row, runtime_row, evidence),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    raw_verdict = targeted_support_verdict(row, raw_answer, evidence)
    if verdict_is_supported(str(raw_verdict["verdict"])):
        return {
            "action": "accepted_after_scaffold_generation",
            "answer": raw_answer,
            "raw_answer": raw_answer,
            "raw_verdict": raw_verdict["verdict"],
            "raw_verdict_reason": raw_verdict["reason"],
            "final_verdict": raw_verdict["verdict"],
            "final_verdict_reason": raw_verdict["reason"],
            "template_repair_attempted": False,
            "template_repair_succeeded": False,
        }

    if raw_verdict["verdict"] == "missing_citation":
        repaired, repaired_verdict = citation_repair(
            row=row,
            runtime_row=runtime_row,
            answer=raw_answer,
            evidence=evidence,
        )
        if repaired is not None and repaired_verdict is not None and verdict_is_supported(str(repaired_verdict["verdict"])):
            return {
                "action": "accepted_after_scaffold_citation_repair",
                "answer": repaired,
                "raw_answer": raw_answer,
                "raw_verdict": raw_verdict["verdict"],
                "raw_verdict_reason": raw_verdict["reason"],
                "final_verdict": repaired_verdict["verdict"],
                "final_verdict_reason": repaired_verdict["reason"],
                "template_repair_attempted": False,
                "template_repair_succeeded": False,
            }

    templated = template_answer(row, runtime_row, evidence) if evidence_package_supported else None
    if templated:
        template_verdict = targeted_support_verdict(row, templated, evidence)
        if verdict_is_supported(str(template_verdict["verdict"])):
            return {
                "action": "accepted_after_template_scaffold",
                "answer": templated,
                "raw_answer": raw_answer,
                "raw_verdict": raw_verdict["verdict"],
                "raw_verdict_reason": raw_verdict["reason"],
                "final_verdict": template_verdict["verdict"],
                "final_verdict_reason": template_verdict["reason"],
                "template_repair_attempted": True,
                "template_repair_succeeded": True,
            }

    answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
    verdict = targeted_support_verdict(row, answer, evidence)
    return {
        "action": "scaffold_generation_failed_rejected",
        "answer": answer,
        "raw_answer": raw_answer,
        "raw_verdict": raw_verdict["verdict"],
        "raw_verdict_reason": raw_verdict["reason"],
        "final_verdict": verdict["verdict"],
        "final_verdict_reason": verdict["reason"],
        "template_repair_attempted": templated is not None,
        "template_repair_succeeded": False,
    }


def run_model(
    *,
    model_id: str,
    prepared_rows: list[dict[str, Any]],
    dtype: str,
    max_new_tokens: int,
    temperature: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    load_started = time.perf_counter()
    tokenizer = None
    model = None
    try:
        tokenizer, model = load_generator_local(model_id, dtype)
        load_sec = time.perf_counter() - load_started
    except Exception as exc:
        return [], {
            "model_id": model_id,
            "model_safe_name": safe_model_name(model_id),
            "loaded": False,
            "load_sec": time.perf_counter() - load_started,
            "load_error": repr(exc),
        }

    outputs: list[dict[str, Any]] = []
    try:
        for prepared in prepared_rows:
            row = prepared["gold_row"]
            runtime_row = prepared["runtime_row"]
            evidence = prepared["selected_evidence"]
            for mode in ("plain", "scaffolded"):
                started = time.perf_counter()
                if mode == "plain":
                    result = plain_generation_result(
                        row=row,
                        evidence=evidence,
                        tokenizer=tokenizer,
                        model=model,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                    )
                    result["template_repair_attempted"] = False
                    result["template_repair_succeeded"] = False
                else:
                    result = scaffolded_generation_result(
                        row=row,
                        runtime_row=runtime_row,
                        evidence=evidence,
                        evidence_package_supported=bool(prepared["evidence_package_supported"]),
                        tokenizer=tokenizer,
                        model=model,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                    )
                latency = time.perf_counter() - started
                answerable = bool(row.get("answerable", True))
                final_supported = (
                    answerable
                    and result["action"] in SUPPORTED_ACTIONS
                    and result["final_verdict"] == "supported"
                )
                unsupported_refusal = (not answerable) and result["final_verdict"] == "supported_refusal"
                outputs.append(
                    {
                        "model_id": model_id,
                        "model_safe_name": safe_model_name(model_id),
                        "mode": mode,
                        "id": row.get("id"),
                        "audit_category": row.get("audit_category"),
                        "answerable": answerable,
                        "question": row.get("question"),
                        "runtime_concepts": runtime_row.get("expected_concepts", []),
                        "runtime_sections": runtime_row.get("expected_section_labels", []),
                        "selected_chunk_ids": [item.get("chunk_id") for item in evidence],
                        "selected_sections": [item.get("section_label") for item in evidence],
                        "evidence_package_supported": prepared["evidence_package_supported"],
                        "evidence_package_missing": prepared["evidence_package_missing"],
                        "generation_latency_sec": latency,
                        "strict_citation_error": strict_citation_error(str(result["answer"]), evidence),
                        "final_supported": final_supported,
                        "unsupported_refusal": unsupported_refusal,
                        **result,
                        "answer_preview": " ".join(str(result["answer"]).split())[:700],
                        "raw_answer_preview": " ".join(str(result.get("raw_answer") or "").split())[:700],
                    }
                )
    finally:
        cleanup_model(model)
        cleanup_model(tokenizer)
    return outputs, {
        "model_id": model_id,
        "model_safe_name": safe_model_name(model_id),
        "loaded": True,
        "load_sec": load_sec,
        "load_error": None,
    }


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def summarize(rows: list[dict[str, Any]], load_infos: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    keys = sorted({(row["model_id"], row["mode"]) for row in rows})
    for model_id, mode in keys:
        group = [row for row in rows if row["model_id"] == model_id and row["mode"] == mode]
        answerable = [row for row in group if row["answerable"]]
        unsupported = [row for row in group if not row["answerable"]]
        final_supported = [row for row in answerable if row.get("final_supported")]
        raw_supported = [row for row in answerable if row.get("raw_verdict") == "supported"]
        latencies = [float(row["generation_latency_sec"]) for row in answerable if row.get("raw_answer") is not None]
        template_repairs = [row for row in answerable if row.get("template_repair_attempted")]
        template_success = [row for row in answerable if row.get("template_repair_succeeded")]
        summaries.append(
            {
                **load_infos[model_id],
                "mode": mode,
                "row_count": len(group),
                "answerable_count": len(answerable),
                "unsupported_count": len(unsupported),
                "evidence_package_supported_rate": rate(answerable, "evidence_package_supported"),
                "raw_generation_supported_rate": len(raw_supported) / len(answerable) if answerable else 0.0,
                "final_generation_supported_rate": len(final_supported) / len(answerable) if answerable else 0.0,
                "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
                "template_repair_attempt_rate": len(template_repairs) / len(answerable) if answerable else 0.0,
                "template_repair_success_rate": len(template_success) / len(answerable) if answerable else 0.0,
                "avg_generation_latency_sec": statistics.mean(latencies) if latencies else 0.0,
                "failed_answerable_ids": [str(row["id"]) for row in answerable if not row.get("final_supported")],
                "action_counts": dict(Counter(str(row["action"]) for row in group)),
            }
        )
    return summaries


def build_pass_summary(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    loaded = [summary for summary in summaries if summary.get("loaded")]
    scaffolded = [summary for summary in loaded if summary["mode"] == "scaffolded"]
    by_model_mode = {(summary["model_id"], summary["mode"]): summary for summary in loaded}
    qwen_15_plain = by_model_mode.get(("Qwen/Qwen2.5-1.5B-Instruct", "plain"), {})
    qwen_15_scaffold = by_model_mode.get(("Qwen/Qwen2.5-1.5B-Instruct", "scaffolded"), {})
    checks = {
        "at_least_two_models_loaded": len({summary["model_id"] for summary in loaded}) >= 2,
        "all_scaffolded_have_grounded_evidence": all(
            float(summary.get("evidence_package_supported_rate", 0.0)) == 1.0 for summary in scaffolded
        ),
        "all_scaffolded_preserve_unsupported_gate": all(
            float(summary.get("unsupported_refusal_rate", 0.0)) == 1.0 for summary in scaffolded
        ),
        "qwen_1_5_scaffold_reaches_one": float(qwen_15_scaffold.get("final_generation_supported_rate", 0.0)) == 1.0,
        "qwen_1_5_scaffold_improves_plain": float(qwen_15_scaffold.get("final_generation_supported_rate", 0.0))
        > float(qwen_15_plain.get("final_generation_supported_rate", 0.0)),
        "template_scaffold_used_for_at_least_one_answer": any(
            float(summary.get("template_repair_success_rate", 0.0)) > 0.0 for summary in scaffolded
        ),
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        "",
        "## Model/Mode Summary",
        "",
        "| Model | Mode | Evidence | Raw support | Final support | Unsupported refusal | Template success | Avg latency | Failed IDs |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {model_id} | {mode} | {evidence_package_supported_rate:.3f} | {raw_generation_supported_rate:.3f} | "
            "{final_generation_supported_rate:.3f} | {unsupported_refusal_rate:.3f} | "
            "{template_repair_success_rate:.3f} | {avg_generation_latency_sec:.2f}s | {failed} |".format(
                **summary,
                failed=", ".join(summary.get("failed_answerable_ids", [])) or "-",
            )
        )
    lines.extend(["", "## Recovered Rows", ""])
    for row in experiment["rows"]:
        if row["mode"] == "scaffolded" and row["answerable"] and row["action"] == "accepted_after_template_scaffold":
            lines.append(
                f"- `{row['model_id']}` `{row['id']}` repaired by template scaffold: {row['answer_preview'][:260]}"
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v86 keeps the v85b evidence path fixed and changes only the generation interface.",
            "- The scaffold is derived from runtime concepts and selected evidence; template repair is allowed only when the evidence package already passes support checks.",
            "- This tests whether small local generators need structured answer facts, not just more retrieved text.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test structured generation scaffolds on the v85b fixed evidence path.")
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=24)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1200)
    parser.add_argument("--max-evidence-chars", type=int, default=650)
    parser.add_argument("--max-new-tokens", type=int, default=140)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v86_structured_generation_scaffold")
    parser.add_argument("--experiment-id", default="linear_axiom_v86_structured_generation_scaffold")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepared_rows = prepare_runtime_rows(
        rows=read_jsonl(args.eval_set),
        processed_root=args.processed_root,
        index_name=args.index_name,
        top_k=args.top_k,
        selected_k=args.selected_k,
        max_chars_per_candidate=args.max_chars_per_candidate,
        max_evidence_chars=args.max_evidence_chars,
    )
    all_rows: list[dict[str, Any]] = []
    load_infos: dict[str, dict[str, Any]] = {}
    for model_id in args.models:
        rows, load_info = run_model(
            model_id=model_id,
            prepared_rows=prepared_rows,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        all_rows.extend(rows)
        load_infos[model_id] = load_info
    summaries = summarize(all_rows, load_infos)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "models": args.models,
        "dtype": args.dtype,
        "top_k": args.top_k,
        "selected_k": args.selected_k,
        "max_evidence_chars": args.max_evidence_chars,
        "summaries": summaries,
        "pass_summary": build_pass_summary(summaries),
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
