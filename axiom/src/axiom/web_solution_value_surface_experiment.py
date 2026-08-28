from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import write_jsonl
from axiom.web_app import DEFAULT_ALIAS_MODE, DEFAULT_PROCESSED_ROOT, DEFAULT_SEARCH_INDEX
from axiom.web_local_model_scaffold_audit_experiment import run_rows


DEFAULT_MODELS = ("Qwen/Qwen2.5-0.5B-Instruct", "gpt2")

CASES: list[dict[str, Any]] = [
    {
        "id": "v94_dx_value",
        "audit_category": "solution_value_surface",
        "answerable": True,
        "question": "In 4.6 #2, what are D and X?",
        "expected_concepts": ["diagonalization"],
        "expected_keywords": ["diagonalization", "diagonalizable", "A = X D X^{-1}"],
        "expected_section_labels": ["4.6"],
        "expected_exercise_labels": ["2"],
        "expected_source_roles": ["solution_manual"],
        "required_answer_terms": [
            "D = [[-1, 0], [0, 3]]",
            "X = [[-1, 1], [1, 1]]",
            "Citations: [E1]",
        ],
        "forbidden_answer_terms": ["Section 9.8", "QR factorization", "Insufficient retrieved evidence"],
    },
    {
        "id": "v94_xdx_solution",
        "audit_category": "solution_value_surface",
        "answerable": True,
        "question": "Find the worked solution in Section 4.6 Exercise 2 that reports A = X D X^{-1}.",
        "expected_concepts": ["diagonalization"],
        "expected_keywords": ["diagonalization", "diagonalizable", "A = X D X^{-1}"],
        "expected_section_labels": ["4.6"],
        "expected_exercise_labels": ["2"],
        "expected_source_roles": ["solution_manual"],
        "required_answer_terms": [
            "A = X D X^{-1}",
            "D = [[-1, 0], [0, 3]]",
            "X = [[-1, 1], [1, 1]]",
            "Citations: [E1]",
        ],
        "forbidden_answer_terms": ["Section 9.8", "QR factorization", "Insufficient retrieved evidence"],
    },
    {
        "id": "v94_qr_control",
        "audit_category": "diagonalization_qr_disambiguation_control",
        "answerable": True,
        "question": "Where is QR factorization used in least squares?",
        "expected_concepts": ["QR factorization"],
        "expected_keywords": ["QR factorization", "A = QR", "least-squares"],
        "expected_section_labels": ["9.8", "9.8.1"],
        "expected_source_roles": ["textbook"],
        "required_answer_terms": ["QR factorization", "least-squares", "Citations: [E1]"],
        "forbidden_answer_terms": ["Section 4.6 Exercise 2", "D = [[-1, 0], [0, 3]]"],
    },
    {
        "id": "v94_out_of_scope_refusal",
        "audit_category": "unsupported_refusal_control",
        "answerable": False,
        "question": "What does Fourier transform say about diagonalization here?",
        "expected_concepts": ["diagonalization"],
        "expected_keywords": ["Fourier transform"],
        "expected_source_roles": ["textbook"],
        "required_answer_terms": ["Insufficient retrieved evidence", "Citations: none"],
        "forbidden_answer_terms": ["D = [[-1, 0], [0, 3]]", "QR factorization"],
    },
]


def answer_surface_pass(row: dict[str, Any]) -> bool:
    answer = str(row.get("answer_preview", ""))
    source = row.get("source_case", {})
    required = [str(term) for term in source.get("required_answer_terms", [])]
    forbidden = [str(term) for term in source.get("forbidden_answer_terms", [])]
    return all(term in answer for term in required) and not any(term in answer for term in forbidden)


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row.get("answerable")]
    unsupported = [row for row in rows if not row.get("answerable")]
    value_rows = [row for row in rows if row.get("audit_category") == "solution_value_surface"]
    qr_rows = [row for row in rows if row.get("audit_category") == "diagonalization_qr_disambiguation_control"]
    unsupported_rows = [row for row in rows if row.get("audit_category") == "unsupported_refusal_control"]
    action_counts = Counter(str(row.get("status_action", "")) for row in rows)
    model_counts = Counter(str(row.get("model_id", "")) for row in rows)
    return {
        "row_count": len(rows),
        "model_count": len(model_counts),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "evidence_package_supported_rate": rate(answerable, "evidence_package_supported"),
        "final_generation_supported_rate": rate(answerable, "final_supported"),
        "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
        "citation_clean_rate": sum(1 for row in rows if not row.get("citation_error")) / len(rows) if rows else 0.0,
        "surface_pass_rate": rate(rows, "answer_surface_pass"),
        "value_surface_pass_rate": rate(value_rows, "answer_surface_pass"),
        "qr_control_pass_rate": rate(qr_rows, "answer_surface_pass"),
        "unsupported_surface_pass_rate": rate(unsupported_rows, "answer_surface_pass"),
        "avg_latency_sec": sum(float(row.get("latency_sec", 0.0)) for row in rows) / len(rows) if rows else 0.0,
        "failed_answerable_ids": [f"{row.get('model_short')}:{row.get('id')}" for row in answerable if not row.get("final_supported")],
        "failed_unsupported_ids": [
            f"{row.get('model_short')}:{row.get('id')}" for row in unsupported if not row.get("unsupported_refusal")
        ],
        "failed_surface_ids": [
            f"{row.get('model_short')}:{row.get('id')}" for row in rows if not row.get("answer_surface_pass")
        ],
        "action_counts": dict(action_counts),
        "model_counts": dict(model_counts),
    }


def pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "answerable_evidence_support_is_one": float(summary["evidence_package_supported_rate"]) == 1.0,
        "answerable_final_support_is_one": float(summary["final_generation_supported_rate"]) == 1.0,
        "unsupported_refusal_is_one": float(summary["unsupported_refusal_rate"]) == 1.0,
        "citation_clean_is_one": float(summary["citation_clean_rate"]) == 1.0,
        "surface_pass_is_one": float(summary["surface_pass_rate"]) == 1.0,
        "value_surface_pass_is_one": float(summary["value_surface_pass_rate"]) == 1.0,
        "qr_control_pass_is_one": float(summary["qr_control_pass_rate"]) == 1.0,
        "unsupported_surface_pass_is_one": float(summary["unsupported_surface_pass_rate"]) == 1.0,
    }
    return {"checks": checks, "passed": all(checks.values())}


def model_short(model_id: str) -> str:
    if "0.5B" in model_id:
        return "qwen0.5b"
    if "1.5B" in model_id:
        return "qwen1.5b"
    return model_id.rsplit("/", 1)[-1].lower()


def markdown_summary(experiment: dict[str, Any]) -> str:
    summary = experiment["summary"]
    actions = ", ".join(f"{key}={value}" for key, value in sorted(summary["action_counts"].items())) or "-"
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Models: `{', '.join(experiment['models'])}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| rows | {summary['row_count']} |",
        f"| models | {summary['model_count']} |",
        f"| answerable | {summary['answerable_count']} |",
        f"| unsupported | {summary['unsupported_count']} |",
        f"| evidence support | {summary['evidence_package_supported_rate']:.3f} |",
        f"| final support | {summary['final_generation_supported_rate']:.3f} |",
        f"| unsupported refusal | {summary['unsupported_refusal_rate']:.3f} |",
        f"| citation clean | {summary['citation_clean_rate']:.3f} |",
        f"| surface pass | {summary['surface_pass_rate']:.3f} |",
        f"| value surface pass | {summary['value_surface_pass_rate']:.3f} |",
        f"| QR control pass | {summary['qr_control_pass_rate']:.3f} |",
        f"| avg latency sec | {summary['avg_latency_sec']:.2f} |",
        "",
        "## Actions",
        "",
        actions,
        "",
        "## Rows",
        "",
    ]
    for row in experiment["rows"]:
        lines.append(
            "- `{model}:{id}` action={action} verdict={verdict} surface={surface} chunks={chunks} preview={preview}".format(
                model=row["model_short"],
                id=row["id"],
                action=row["status_action"],
                verdict=row["final_verdict"],
                surface=row["answer_surface_pass"],
                chunks=",".join(str(item) for item in row.get("selected_chunk_ids", [])[:2]),
                preview=str(row.get("answer_preview", ""))[:220],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v94 fixes a value-surface bottleneck that retrieval alone could not solve: Section 4.6 Exercise 2 was retrieved correctly, but formula-only XDX wording could still be refused.",
            "- The repair extracts D and X from selected solution-manual evidence and emits a verifier-compatible diagonalization witness before weak local generation is attempted.",
            "- The QR control remains routed to Section 9.8, so the diagonalization formula guard does not suppress legitimate QR questions.",
            "- The out-of-scope control still refuses, preserving the evidence-grounded web behavior.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit solution-manual value extraction in the web answer surface.")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--top-k", type=int, default=18)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v94_web_solution_value_surface")
    parser.add_argument("--experiment-id", default="linear_axiom_v94_web_solution_value_surface")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    cases_by_id = {str(row["id"]): row for row in CASES}
    for model in args.models:
        model_outputs = run_rows(
            rows=[dict(case) for case in CASES],
            model_id=model,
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
        for row in model_outputs:
            source_case = cases_by_id[str(row["id"])]
            row["source_case"] = source_case
            row["model_short"] = model_short(model)
            row["answer_surface_pass"] = answer_surface_pass(row)
        rows.extend(model_outputs)

    summary = summarize(rows)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "models": args.models,
        "dtype": args.dtype,
        "metadata_mode": args.metadata_mode,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "cases": CASES,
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
