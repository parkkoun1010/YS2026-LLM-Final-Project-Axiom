from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import evidence_package_verdict
from axiom.support_verifier_experiment import verdict_is_supported
from axiom.targeted_broad_retry_experiment import strict_citation_error, targeted_support_verdict
from axiom.web_app import (
    DEFAULT_ALIAS_MODE,
    DEFAULT_PROCESSED_ROOT,
    DEFAULT_SEARCH_INDEX,
    answer_question,
    get_retriever,
    runtime_row_for_question,
    select_web_evidence,
)


DEFAULT_EVAL_SET = "axiom/data/eval_sets/linear_algebra_v85_free_generator_comparison_v0.jsonl"
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def selected_for_question(
    *,
    question: str,
    metadata_mode: str,
    processed_root: str,
    index_name: str,
    dtype: str,
    top_k: int,
    selected_k: int,
    max_chars_per_candidate: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    retriever = get_retriever(processed_root, index_name)
    retrieved = retriever.search(question, top_k=top_k, max_chars=max_chars_per_candidate)
    runtime = runtime_row_for_question(
        question,
        metadata_mode,
        retrieved,
        processed_root=processed_root,
        alias_dtype=dtype,
    )
    selected = select_web_evidence(
        runtime,
        selected_k=selected_k,
        processed_root=processed_root,
        safety_gate=True,
        formula_aware=True,
    )
    return runtime, selected


def parse_status(status: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in status.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            parsed[key.strip()] = value.strip()
    return parsed


def run_rows(
    *,
    rows: list[dict[str, Any]],
    model_id: str,
    dtype: str,
    metadata_mode: str,
    top_k: int,
    selected_k: int,
    max_chars_per_candidate: int,
    max_new_tokens: int,
    temperature: float,
    processed_root: str,
    index_name: str,
) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for row in rows:
        question = str(row["question"])
        started = time.perf_counter()
        answer, _evidence_md, _metadata_md, status = answer_question(
            question,
            "Local model",
            metadata_mode,
            model_id,
            dtype,
            top_k,
            selected_k,
            max_chars_per_candidate,
            max_new_tokens,
            temperature,
            processed_root,
            index_name,
        )
        latency = time.perf_counter() - started
        runtime, selected = selected_for_question(
            question=question,
            metadata_mode=metadata_mode,
            processed_root=processed_root,
            index_name=index_name,
            dtype=dtype,
            top_k=top_k,
            selected_k=selected_k,
            max_chars_per_candidate=max_chars_per_candidate,
        )
        answerable = bool(row.get("answerable", True))
        evidence_supported, evidence_missing = evidence_package_verdict(row, selected)
        verdict = targeted_support_verdict(row, answer, selected)
        final_supported = answerable and verdict_is_supported(str(verdict["verdict"]))
        unsupported_refusal = (not answerable) and verdict["verdict"] == "supported_refusal"
        status_parts = parse_status(status)
        outputs.append(
            {
                "id": row.get("id"),
                "audit_category": row.get("audit_category"),
                "answerable": answerable,
                "question": question,
                "model_id": model_id,
                "metadata_mode": metadata_mode,
                "runtime_concepts": runtime.get("expected_concepts", []),
                "runtime_sections": runtime.get("expected_section_labels", []),
                "selected_chunk_ids": [item.get("chunk_id") for item in selected],
                "selected_sections": [item.get("section_label") for item in selected],
                "web_refusal_reason": runtime.get("web_refusal_reason", ""),
                "status_action": status_parts.get("status", ""),
                "status_verdict": status_parts.get("verdict", ""),
                "evidence_package_supported": evidence_supported,
                "evidence_package_missing": evidence_missing,
                "final_verdict": verdict["verdict"],
                "final_verdict_reason": verdict["reason"],
                "final_supported": final_supported,
                "unsupported_refusal": unsupported_refusal,
                "citation_error": strict_citation_error(answer, selected),
                "latency_sec": latency,
                "answer_preview": " ".join(answer.split())[:700],
            }
        )
    return outputs


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "evidence_package_supported_rate": rate(answerable, "evidence_package_supported"),
        "final_generation_supported_rate": rate(answerable, "final_supported"),
        "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
        "citation_clean_rate": sum(1 for row in rows if not row["citation_error"]) / len(rows) if rows else 0.0,
        "avg_latency_sec": sum(float(row["latency_sec"]) for row in rows) / len(rows) if rows else 0.0,
        "failed_answerable_ids": [str(row["id"]) for row in answerable if not row["final_supported"]],
        "failed_unsupported_ids": [str(row["id"]) for row in unsupported if not row["unsupported_refusal"]],
    }


def pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "answerable_evidence_support_is_one": float(summary["evidence_package_supported_rate"]) == 1.0,
        "answerable_final_support_is_one": float(summary["final_generation_supported_rate"]) == 1.0,
        "unsupported_refusal_is_one": float(summary["unsupported_refusal_rate"]) == 1.0,
        "citation_clean_is_one": float(summary["citation_clean_rate"]) == 1.0,
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    summary = experiment["summary"]
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Metadata mode: `{experiment['metadata_mode']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| rows | {summary['row_count']} |",
        f"| evidence support | {summary['evidence_package_supported_rate']:.3f} |",
        f"| final generation support | {summary['final_generation_supported_rate']:.3f} |",
        f"| unsupported refusal | {summary['unsupported_refusal_rate']:.3f} |",
        f"| citation clean | {summary['citation_clean_rate']:.3f} |",
        f"| avg latency sec | {summary['avg_latency_sec']:.2f} |",
        "",
        "## Rows",
        "",
    ]
    for row in experiment["rows"]:
        lines.append(
            "- `{id}` action={action} verdict={verdict} supported={supported} refusal={refusal} preview={preview}".format(
                id=row["id"],
                action=row["status_action"],
                verdict=row["final_verdict"],
                supported=row["final_supported"],
                refusal=row["unsupported_refusal"],
                preview=row["answer_preview"][:220],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v87 validates that the v86 structured generation scaffold is now active in the user-facing `Local model` web path.",
            "- The audit calls `answer_question()` rather than only the offline generator experiment, then re-checks the selected evidence and final answer with the verifier.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit scaffolded local-model answers through the web answer path.")
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v87_web_local_model_scaffold_audit")
    parser.add_argument("--experiment-id", default="linear_axiom_v87_web_local_model_scaffold_audit")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.eval_set)
    outputs = run_rows(
        rows=rows,
        model_id=args.model_id,
        dtype=args.dtype,
        metadata_mode=args.metadata_mode,
        top_k=args.top_k,
        selected_k=args.selected_k,
        max_chars_per_candidate=args.max_chars_per_candidate,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        processed_root=args.processed_root,
        index_name=args.index_name,
    )
    summary = summarize(outputs)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eval_set": args.eval_set,
        "model_id": args.model_id,
        "dtype": args.dtype,
        "metadata_mode": args.metadata_mode,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "summary": summary,
        "pass_summary": pass_summary(summary),
        "rows": outputs,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", outputs)
    print(markdown_summary(experiment))
    if not args.allow_fail and not experiment["pass_summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
