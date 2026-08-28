from __future__ import annotations

import argparse
import gc
import json
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import generate_answer
from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import evidence_package_verdict
from axiom.support_verifier_experiment import verdict_is_supported
from axiom.targeted_broad_retry_experiment import (
    strongest_evidence_id,
    strict_citation_error,
    targeted_support_verdict,
    targeted_wrong_pattern,
)
from axiom.web_app import (
    DEFAULT_PROCESSED_ROOT,
    DEFAULT_SEARCH_INDEX,
    get_retriever,
    runtime_row_for_question,
    select_web_evidence,
)


DEFAULT_EVAL_SET = "axiom/data/eval_sets/linear_algebra_v85_free_generator_comparison_v0.jsonl"
DEFAULT_MODELS = (
    "gpt2",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
)
SUPPORTED_GENERATION_ACTIONS = {
    "accepted_after_generation",
    "accepted_after_citation_repair",
}


def safe_model_name(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", model_id).strip("_")


def truncate_evidence(evidence: list[dict[str, Any]], max_chars: int) -> list[dict[str, Any]]:
    truncated: list[dict[str, Any]] = []
    for item in evidence:
        copied = dict(item)
        text = " ".join(str(copied.get("text", "")).split())
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "..."
        copied["text"] = text
        truncated.append(copied)
    return truncated


def format_evidence(evidence: list[dict[str, Any]]) -> str:
    if not evidence:
        return "No evidence was selected."
    blocks: list[str] = []
    for item in evidence:
        meta = [
            f"Evidence ID: {item.get('evidence_id')}",
            f"Role: {item.get('source_role')}",
            f"Section: {item.get('section_label')} {item.get('section_title') or ''}".strip(),
        ]
        if item.get("exercise_label") is not None:
            meta.append(f"Exercise: {item.get('exercise_label')}")
        meta.append(f"Text: {item.get('text')}")
        blocks.append("\n".join(meta))
    return "\n\n".join(blocks)


def build_messages(row: dict[str, Any], evidence: list[dict[str, Any]]) -> list[dict[str, str]]:
    concepts = ", ".join(str(item) for item in row.get("expected_concepts", [])) or "None"
    keywords = ", ".join(str(item) for item in row.get("expected_keywords", [])) or "None"
    citation_id = strongest_evidence_id(row, evidence) or "E1"
    system = (
        "You are LinearAXIOM, a citation-grounded linear algebra tutor. "
        "Use only the selected evidence. Do not use outside knowledge. "
        "If the evidence is insufficient, refuse with `Citations: none`."
    )
    user = (
        f"Question:\n{row['question']}\n\n"
        f"Required concepts: {concepts}\n"
        f"Useful keywords: {keywords}\n\n"
        f"Selected evidence:\n{format_evidence(evidence)}\n\n"
        "Return exactly this schema for supported answers:\n"
        "Answer: <one direct sentence that names the required concept>\n"
        "Support: <one sentence grounded in the evidence>\n"
        f"Citations: [{citation_id}]\n\n"
        "Rules:\n"
        f"- Cite the strongest evidence as [{citation_id}] for supported answers.\n"
        "- Do not cite nonexistent evidence IDs.\n"
        "- For unsupported answers, write exactly:\n"
        "Insufficient retrieved evidence to answer with citation-grounded support.\n"
        "Citations: none\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def load_generator_local(model_id: str, dtype: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        torch_dtype=dtype_map[dtype],
        device_map="auto",
    )
    return tokenizer, model


def cleanup_model(model: Any | None) -> None:
    try:
        del model
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def generation_result(
    *,
    row: dict[str, Any],
    evidence: list[dict[str, Any]],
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
            "citation_repair_attempted": False,
            "citation_repair_succeeded": False,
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
            "citation_repair_attempted": False,
            "citation_repair_succeeded": False,
        }

    raw_answer = generate_answer(
        tokenizer=tokenizer,
        model=model,
        messages=build_messages(row, evidence),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    raw_verdict = targeted_support_verdict(row, raw_answer, evidence)
    if verdict_is_supported(str(raw_verdict["verdict"])):
        return {
            "action": "accepted_after_generation",
            "answer": raw_answer,
            "raw_answer": raw_answer,
            "raw_verdict": raw_verdict["verdict"],
            "raw_verdict_reason": raw_verdict["reason"],
            "final_verdict": raw_verdict["verdict"],
            "final_verdict_reason": raw_verdict["reason"],
            "citation_repair_attempted": False,
            "citation_repair_succeeded": False,
        }

    repaired_answer = None
    repaired_verdict = None
    if raw_verdict["verdict"] == "missing_citation":
        citation_id = strongest_evidence_id(row, evidence)
        if citation_id and not targeted_wrong_pattern(row, raw_answer):
            head = raw_answer.split("Citations:", 1)[0].strip()
            repaired_answer = f"{head}\nCitations: [{citation_id}]"
            repaired_verdict = targeted_support_verdict(row, repaired_answer, evidence)
    if repaired_answer is not None and repaired_verdict is not None and verdict_is_supported(str(repaired_verdict["verdict"])):
        return {
            "action": "accepted_after_citation_repair",
            "answer": repaired_answer,
            "raw_answer": raw_answer,
            "raw_verdict": raw_verdict["verdict"],
            "raw_verdict_reason": raw_verdict["reason"],
            "final_verdict": repaired_verdict["verdict"],
            "final_verdict_reason": repaired_verdict["reason"],
            "citation_repair_attempted": True,
            "citation_repair_succeeded": True,
        }

    answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
    verdict = targeted_support_verdict(row, answer, evidence)
    return {
        "action": "generation_failed_rejected",
        "answer": answer,
        "raw_answer": raw_answer,
        "raw_verdict": raw_verdict["verdict"],
        "raw_verdict_reason": raw_verdict["reason"],
        "final_verdict": verdict["verdict"],
        "final_verdict_reason": verdict["reason"],
        "citation_repair_attempted": repaired_answer is not None,
        "citation_repair_succeeded": False,
    }


def prepare_runtime_rows(
    *,
    rows: list[dict[str, Any]],
    processed_root: str,
    index_name: str,
    top_k: int,
    selected_k: int,
    max_chars_per_candidate: int,
    max_evidence_chars: int,
) -> list[dict[str, Any]]:
    retriever = get_retriever(processed_root, index_name)
    prepared: list[dict[str, Any]] = []
    for row in rows:
        question = str(row["question"])
        retrieved = retriever.search(question, top_k=top_k, max_chars=max_chars_per_candidate)
        runtime = runtime_row_for_question(
            question,
            "query_signal_guard",
            retrieved,
            processed_root=processed_root,
            alias_dtype="auto",
        )
        selected = select_web_evidence(
            runtime,
            selected_k=selected_k,
            processed_root=processed_root,
            safety_gate=True,
            formula_aware=True,
        )
        selected = truncate_evidence(selected, max_evidence_chars)
        package_supported, package_missing = evidence_package_verdict(row, selected)
        prepared.append(
            {
                "gold_row": row,
                "runtime_row": runtime,
                "selected_evidence": selected,
                "evidence_package_supported": package_supported,
                "evidence_package_missing": package_missing,
            }
        )
    return prepared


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
    except Exception as exc:  # model availability is part of the experiment.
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
            started = time.perf_counter()
            result = generation_result(
                row=row,
                evidence=prepared["selected_evidence"],
                tokenizer=tokenizer,
                model=model,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            latency = time.perf_counter() - started
            answerable = bool(row.get("answerable", True))
            final_supported = (
                answerable
                and result["action"] in SUPPORTED_GENERATION_ACTIONS
                and result["final_verdict"] == "supported"
            )
            unsupported_refusal = (not answerable) and result["final_verdict"] == "supported_refusal"
            outputs.append(
                {
                    "model_id": model_id,
                    "model_safe_name": safe_model_name(model_id),
                    "id": row.get("id"),
                    "audit_category": row.get("audit_category"),
                    "answerable": answerable,
                    "question": row.get("question"),
                    "runtime_concepts": prepared["runtime_row"].get("expected_concepts", []),
                    "runtime_sections": prepared["runtime_row"].get("expected_section_labels", []),
                    "selected_chunk_ids": [item.get("chunk_id") for item in prepared["selected_evidence"]],
                    "selected_sections": [item.get("section_label") for item in prepared["selected_evidence"]],
                    "evidence_package_supported": prepared["evidence_package_supported"],
                    "evidence_package_missing": prepared["evidence_package_missing"],
                    "generation_latency_sec": latency,
                    "strict_citation_error": strict_citation_error(str(result["answer"]), prepared["selected_evidence"]),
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


def summarize_model(rows: list[dict[str, Any]], load_info: dict[str, Any]) -> dict[str, Any]:
    if not load_info.get("loaded"):
        return {
            **load_info,
            "row_count": 0,
            "answerable_count": 0,
            "unsupported_count": 0,
            "evidence_package_supported_rate": 0.0,
            "raw_generation_supported_rate": 0.0,
            "final_generation_supported_rate": 0.0,
            "unsupported_refusal_rate": 0.0,
            "strict_citation_error_rate": 0.0,
            "avg_generation_latency_sec": 0.0,
            "failed_answerable_ids": [],
            "action_counts": {},
        }
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    raw_supported = [row for row in answerable if row.get("raw_verdict") == "supported"]
    final_supported = [row for row in answerable if row.get("final_supported")]
    citation_errors = [row for row in answerable if row.get("strict_citation_error")]
    latencies = [float(row["generation_latency_sec"]) for row in answerable if row.get("raw_answer") is not None]
    return {
        **load_info,
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "evidence_package_supported_rate": rate(answerable, "evidence_package_supported"),
        "raw_generation_supported_rate": len(raw_supported) / len(answerable) if answerable else 0.0,
        "final_generation_supported_rate": len(final_supported) / len(answerable) if answerable else 0.0,
        "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
        "strict_citation_error_rate": len(citation_errors) / len(answerable) if answerable else 0.0,
        "avg_generation_latency_sec": statistics.mean(latencies) if latencies else 0.0,
        "p95_generation_latency_sec": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else 0.0,
        "failed_answerable_ids": [str(row["id"]) for row in answerable if not row.get("final_supported")],
        "action_counts": dict(Counter(str(row["action"]) for row in rows)),
    }


def build_pass_summary(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    loaded = [summary for summary in summaries if summary.get("loaded")]
    final_rates = [float(summary.get("final_generation_supported_rate", 0.0)) for summary in loaded]
    checks = {
        "at_least_two_models_loaded": len(loaded) >= 2,
        "all_loaded_models_have_grounded_evidence": all(
            float(summary.get("evidence_package_supported_rate", 0.0)) == 1.0 for summary in loaded
        ),
        "all_loaded_models_preserve_unsupported_gate": all(
            float(summary.get("unsupported_refusal_rate", 0.0)) == 1.0 for summary in loaded
        ),
        "best_model_final_support_at_least_0_75": max(final_rates) >= 0.75 if final_rates else False,
        "model_quality_spread_visible": (max(final_rates) - min(final_rates) >= 0.25) if len(final_rates) >= 2 else False,
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        "",
        "## Model Summary",
        "",
        "| Model | Loaded | Load sec | Evidence | Raw support | Final support | Unsupported refusal | Citation error | Avg latency | Failed IDs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for summary in experiment["model_summaries"]:
        lines.append(
            "| {model_id} | {loaded} | {load_sec:.2f} | {evidence_package_supported_rate:.3f} | "
            "{raw_generation_supported_rate:.3f} | {final_generation_supported_rate:.3f} | "
            "{unsupported_refusal_rate:.3f} | {strict_citation_error_rate:.3f} | "
            "{avg_generation_latency_sec:.2f}s | {failed} |".format(
                **summary,
                failed=", ".join(summary.get("failed_answerable_ids", [])) or "-",
            )
        )
    lines.extend(["", "## Representative Rows", ""])
    for row in experiment["rows"]:
        if row["answerable"] and (not row["final_supported"] or row["id"] in {"v85_model_001", "v85_model_004"}):
            lines.append(
                "- `{model}` `{id}` action={action} final={verdict} reason={reason} raw={raw}".format(
                    model=row["model_id"],
                    id=row["id"],
                    action=row["action"],
                    verdict=row["final_verdict"],
                    reason=row["final_verdict_reason"],
                    raw=row["raw_answer_preview"][:300],
                )
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v85 fixes the retrieval/structure path at v84 broad_chunk_bridge and changes only the free/open-weight generator.",
            "- Unsupported rows are refused by the same system safety gate for every model; the model comparison focuses on grounded answer writing over selected evidence.",
            "- A non-instruct model such as GPT-2 is included only as a negative control, not as a serious tutoring candidate.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare free/open-weight generators on the fixed v84 evidence path.")
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=24)
    parser.add_argument("--selected-k", type=int, default=1)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1200)
    parser.add_argument("--max-evidence-chars", type=int, default=650)
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v85_free_generator_comparison")
    parser.add_argument("--experiment-id", default="linear_axiom_v85_free_generator_comparison")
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
    summaries: list[dict[str, Any]] = []
    for model_id in args.models:
        rows, load_info = run_model(
            model_id=model_id,
            prepared_rows=prepared_rows,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        all_rows.extend(rows)
        summaries.append(summarize_model(rows, load_info))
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
        "model_summaries": summaries,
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
