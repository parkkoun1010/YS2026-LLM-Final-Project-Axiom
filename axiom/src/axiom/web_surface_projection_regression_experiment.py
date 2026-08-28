from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import write_jsonl
from axiom.web_app import DEFAULT_ALIAS_MODE, DEFAULT_PROCESSED_ROOT, DEFAULT_SEARCH_INDEX, answer_question
from axiom.web_local_model_scaffold_audit_experiment import parse_status


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

CASES: list[dict[str, Any]] = [
    {
        "id": "v91_qr_surface_template",
        "category": "qr_surface_precision",
        "question": "Where is QR factorization used in least squares?",
        "expected_terms": ["QR factorization writes A as QR", "least-squares", "Citations: [E1]"],
        "status_terms": ["verdict: supported"],
        "forbidden_terms": ["Insufficient retrieved evidence", "Citations: none"],
    },
    {
        "id": "v91_normal_equations_surface",
        "category": "normal_equations_surface",
        "question": "What are the normal equations in least squares?",
        "expected_terms": ["A^T A x = A^T b", "orthogonal", "Citations: [E1]"],
        "status_terms": ["verdict: supported"],
        "forbidden_terms": ["Insufficient retrieved evidence", "Citations: none"],
    },
    {
        "id": "v91_projection_surface",
        "category": "projection_surface_precision",
        "question": "How does least squares use projections?",
        "expected_terms": ["residual norm", "column space", "Citations: [E1]"],
        "status_terms": ["verdict: supported"],
        "forbidden_terms": ["Insufficient retrieved evidence", "lower-dimensional", "fit a model"],
    },
    {
        "id": "v91_unsupported_refusal",
        "category": "unsupported_refusal",
        "question": "Use Parseval's theorem to solve a Fourier series problem from Section 99.1.",
        "expected_terms": ["Insufficient retrieved evidence", "Citations: none"],
        "status_terms": ["verdict: refusal", "selected_evidence: 0"],
        "forbidden_terms": ["Citations: [E1]"],
    },
]


def run_case(case: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    answer, _evidence, _metadata, status = answer_question(
        str(case["question"]),
        "Local model",
        args.metadata_mode,
        args.model_id,
        args.dtype,
        args.top_k,
        args.selected_k,
        args.max_chars_per_candidate,
        args.max_new_tokens,
        args.temperature,
        args.processed_root,
        args.index_name,
    )
    elapsed = time.perf_counter() - started
    combined = f"{answer}\n{status}"
    missing = [term for term in case["expected_terms"] if term not in combined]
    missing_status = [term for term in case["status_terms"] if term not in status]
    forbidden = [term for term in case["forbidden_terms"] if term in combined]
    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "latency_sec": elapsed,
        "status_action": parse_status(status).get("status", ""),
        "status_verdict": parse_status(status).get("verdict", ""),
        "missing_terms": missing,
        "missing_status_terms": missing_status,
        "forbidden_terms_present": forbidden,
        "passed": not missing and not missing_status and not forbidden,
        "answer_preview": " ".join(answer.split())[:700],
        "status": status,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "row_count": len(rows),
        "pass_rate": sum(1 for row in rows if row["passed"]) / len(rows) if rows else 0.0,
        "failed_ids": [str(row["id"]) for row in rows if not row["passed"]],
        "avg_latency_sec": sum(float(row["latency_sec"]) for row in rows) / len(rows) if rows else 0.0,
        "actions": {str(row["id"]): row["status_action"] for row in rows},
    }


def pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "all_cases_pass": float(summary["pass_rate"]) == 1.0,
        "projection_case_included": "v91_projection_surface" not in summary["failed_ids"],
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    summary = experiment["summary"]
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| rows | {summary['row_count']} |",
        f"| pass rate | {summary['pass_rate']:.3f} |",
        f"| failed ids | {summary['failed_ids']} |",
        f"| avg latency sec | {summary['avg_latency_sec']:.2f} |",
        "",
        "## Rows",
        "",
        "| ID | Category | Passed | Action | Missing | Forbidden | Preview |",
        "| --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for row in experiment["rows"]:
        lines.append(
            "| {id} | {category} | {passed} | {action} | {missing} | {forbidden} | {preview} |".format(
                id=row["id"],
                category=row["category"],
                passed=row["passed"],
                action=row["status_action"],
                missing=row["missing_terms"] + row["missing_status_terms"],
                forbidden=row["forbidden_terms_present"],
                preview=str(row["answer_preview"]).replace("|", "\\|")[:240],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v91 locks the v90 UI-discovered repair into a small regression set.",
            "- The key case is `How does least squares use projections?`: it must answer with residual/column-space language rather than refusing or drifting into generic model-fitting language.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regression audit for web answer surface precision edge cases.")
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
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v91_web_surface_projection_regression")
    parser.add_argument("--experiment-id", default="linear_axiom_v91_web_surface_projection_regression")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [run_case(case, args) for case in CASES]
    summary = summarize(rows)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "metadata_mode": args.metadata_mode,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "summary": summary,
        "pass_summary": pass_summary(summary),
        "rows": rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", rows)
    print(markdown_summary(experiment))
    if not args.allow_fail and not experiment["pass_summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
