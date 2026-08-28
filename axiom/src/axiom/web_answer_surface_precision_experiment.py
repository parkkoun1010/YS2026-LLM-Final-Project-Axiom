from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl, write_jsonl
from axiom.support_verifier_experiment import verdict_is_supported
from axiom.targeted_broad_retry_experiment import strict_citation_error, targeted_support_verdict
from axiom.web_app import (
    DEFAULT_ALIAS_MODE,
    DEFAULT_PROCESSED_ROOT,
    DEFAULT_SEARCH_INDEX,
    answer_question,
    local_model_surface_precise,
    local_model_surface_requirements_for_row,
)
from axiom.web_broad_local_model_audit_experiment import load_dataset_rows
from axiom.web_local_model_scaffold_audit_experiment import parse_status, selected_for_question


DEFAULT_EVAL_SETS = (
    "axiom/data/eval_sets/linear_algebra_v83_general_concept_qa_v0.jsonl",
    "axiom/data/eval_sets/linear_algebra_v84_broad_concept_bridge_v0.jsonl",
    "axiom/data/eval_sets/linear_algebra_v68_natural_web_queries_v0.jsonl",
)
DEFAULT_BASELINE_ROWS = "axiom/runs/linear_axiom_v89_web_broad_local_model_audit/rows.jsonl"
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def has_surface_requirements(concepts: list[str], question: str = "") -> bool:
    return bool(local_model_surface_requirements_for_row({"expected_concepts": concepts, "question": question}))


def baseline_surface_rows(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in read_jsonl(path):
        concepts = [str(item) for item in row.get("runtime_concepts", [])]
        answerable = bool(row.get("answerable", True))
        question = str(row.get("question", ""))
        requires_surface = answerable and has_surface_requirements(concepts, question)
        surface_precise = (
            local_model_surface_precise(
                {"expected_concepts": concepts, "question": question},
                str(row.get("answer_preview", "")),
            )
            if requires_surface
            else True
        )
        rows.append(
            {
                "id": row.get("id"),
                "dataset": row.get("dataset", ""),
                "audit_category": row.get("audit_category", ""),
                "answerable": answerable,
                "source": "baseline_v89_preview",
                "status_action": row.get("status_action", ""),
                "final_supported": bool(row.get("final_supported", False)),
                "unsupported_refusal": bool(row.get("unsupported_refusal", False)),
                "runtime_concepts": concepts,
                "requires_surface_precision": requires_surface,
                "surface_precise": surface_precise,
                "answer_preview": str(row.get("answer_preview", "")),
            }
        )
    return rows


def run_repaired_rows(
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
        verdict = targeted_support_verdict(row, answer, selected)
        final_supported = answerable and verdict_is_supported(str(verdict["verdict"]))
        unsupported_refusal = (not answerable) and verdict["verdict"] == "supported_refusal"
        status_parts = parse_status(status)
        concepts = [str(item) for item in runtime.get("expected_concepts", [])]
        requires_surface = answerable and has_surface_requirements(concepts, question)
        outputs.append(
            {
                "id": row.get("id"),
                "dataset": row.get("dataset", ""),
                "audit_category": row.get("audit_category", ""),
                "answerable": answerable,
                "question": question,
                "source": "repaired_live_web_path",
                "status_action": status_parts.get("status", ""),
                "final_verdict": verdict["verdict"],
                "final_supported": final_supported,
                "unsupported_refusal": unsupported_refusal,
                "citation_error": strict_citation_error(answer, selected),
                "runtime_concepts": concepts,
                "requires_surface_precision": requires_surface,
                "surface_precise": local_model_surface_precise(runtime, answer) if requires_surface else True,
                "answer_preview": " ".join(answer.split())[:700],
            }
        )
    return outputs


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    surface_rows = [row for row in rows if row.get("requires_surface_precision")]
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "surface_required_count": len(surface_rows),
        "final_supported_rate": rate(answerable, "final_supported"),
        "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
        "surface_precision_rate": rate(surface_rows, "surface_precise"),
        "failed_surface_ids": [str(row["id"]) for row in surface_rows if not row["surface_precise"]],
        "action_counts": dict(Counter(str(row.get("status_action", "")) for row in rows)),
    }


def pass_summary(repaired_summary: dict[str, Any], baseline_summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "repaired_final_support_is_one": float(repaired_summary["final_supported_rate"]) == 1.0,
        "repaired_unsupported_refusal_is_one": float(repaired_summary["unsupported_refusal_rate"]) == 1.0,
        "repaired_surface_precision_is_one": float(repaired_summary["surface_precision_rate"]) == 1.0,
        "baseline_exposes_surface_gap": float(baseline_summary["surface_precision_rate"]) < 1.0,
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    baseline = experiment["baseline_summary"]
    repaired = experiment["repaired_summary"]
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        "",
        "## Summary",
        "",
        "| Condition | Rows | Surface-required | Final support | Unsupported refusal | Surface precision | Failed surface ids |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        "| baseline v89 preview | {rows} | {surface} | {support:.3f} | {refusal:.3f} | {precision:.3f} | {failed} |".format(
            rows=baseline["row_count"],
            surface=baseline["surface_required_count"],
            support=baseline["final_supported_rate"],
            refusal=baseline["unsupported_refusal_rate"],
            precision=baseline["surface_precision_rate"],
            failed=baseline["failed_surface_ids"],
        ),
        "| repaired live web path | {rows} | {surface} | {support:.3f} | {refusal:.3f} | {precision:.3f} | {failed} |".format(
            rows=repaired["row_count"],
            surface=repaired["surface_required_count"],
            support=repaired["final_supported_rate"],
            refusal=repaired["unsupported_refusal_rate"],
            precision=repaired["surface_precision_rate"],
            failed=repaired["failed_surface_ids"],
        ),
        "",
        "## Repaired Action Counts",
        "",
        json.dumps(repaired["action_counts"], ensure_ascii=False, indent=2),
        "",
        "## Surface Failures in Baseline",
        "",
    ]
    failed = [row for row in experiment["baseline_rows"] if row.get("requires_surface_precision") and not row.get("surface_precise")]
    if not failed:
        lines.append("- none")
    for row in failed:
        lines.append(
            "- `{id}` concepts={concepts} action={action} preview={preview}".format(
                id=row["id"],
                concepts=row["runtime_concepts"],
                action=row["status_action"],
                preview=str(row["answer_preview"])[:260],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v89 already proved citation-grounded support, but support metrics alone can accept a model sentence that omits a required canonical fact.",
            "- v90 adds a surface-precision guard over high-risk concept/formula answers and falls back to the canonical structure-derived template only when the generated text misses that surface.",
            "- This keeps the small local model path while making the visible answer safer for demo and report use.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit and repair Local-model answer surface precision.")
    parser.add_argument("--eval-sets", nargs="+", default=list(DEFAULT_EVAL_SETS))
    parser.add_argument("--baseline-rows", default=DEFAULT_BASELINE_ROWS)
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
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v90_web_answer_surface_precision")
    parser.add_argument("--experiment-id", default="linear_axiom_v90_web_answer_surface_precision")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_dataset_rows(args.eval_sets)
    baseline_rows = baseline_surface_rows(args.baseline_rows)
    repaired_rows = run_repaired_rows(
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
    baseline_summary = summarize(baseline_rows)
    repaired_summary = summarize(repaired_rows)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eval_sets": args.eval_sets,
        "baseline_rows_path": args.baseline_rows,
        "model_id": args.model_id,
        "metadata_mode": args.metadata_mode,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "baseline_summary": baseline_summary,
        "repaired_summary": repaired_summary,
        "pass_summary": pass_summary(repaired_summary, baseline_summary),
        "baseline_rows": baseline_rows,
        "repaired_rows": repaired_rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "repaired_rows.jsonl", repaired_rows)
    write_jsonl(output_dir / "rows.jsonl", repaired_rows)
    print(markdown_summary(experiment))
    if not args.allow_fail and not experiment["pass_summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
