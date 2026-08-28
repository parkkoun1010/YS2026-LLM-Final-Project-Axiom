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
        "id": "v95_rank_kernel_range_synthesis",
        "audit_category": "cross_concept_synthesis",
        "answerable": True,
        "question": "How are kernel, range, and rank-nullity connected?",
        "expected_concepts": ["rank", "kernel", "range"],
        "expected_keywords": ["rank", "nullity", "kernel", "range", "dimension"],
        "expected_section_labels": ["3.6", "6.6.1", "3.4.1"],
        "expected_source_roles": ["textbook"],
        "required_answer_terms": ["rank-nullity", "rank", "nullity", "kernel", "range", "dimension"],
        "forbidden_answer_terms": ["Insufficient retrieved evidence"],
    },
    {
        "id": "v95_diagonalization_svd_compare",
        "audit_category": "cross_concept_synthesis",
        "answerable": True,
        "question": "Compare diagonalization and SVD in this textbook.",
        "expected_concepts": ["diagonalization", "singular value decomposition"],
        "expected_keywords": ["diagonalization", "diagonalizable", "singular value decomposition", "svd", "sigma"],
        "expected_section_labels": ["4.6", "8.2"],
        "expected_source_roles": ["textbook"],
        "required_answer_terms": [
            "diagonalization",
            "singular value decomposition",
            "A = X D X^{-1}",
            "invertible",
            "Sigma",
            "Citations: [E1], [E2]",
        ],
        "forbidden_answer_terms": ["Insufficient retrieved evidence", "QR factorization"],
    },
    {
        "id": "v95_svd_single_control",
        "audit_category": "single_concept_control",
        "answerable": True,
        "question": "What is singular value decomposition?",
        "expected_concepts": ["singular value decomposition"],
        "expected_keywords": ["singular value decomposition", "svd", "singular values", "sigma"],
        "expected_section_labels": ["8.2"],
        "expected_source_roles": ["textbook"],
        "required_answer_terms": ["singular value decomposition", "singular values", "Sigma", "Citations: [E1]"],
        "forbidden_answer_terms": ["A = X D X^{-1}", "Section 4.6", "Insufficient retrieved evidence"],
    },
    {
        "id": "v95_diagonalization_single_control",
        "audit_category": "single_concept_control",
        "answerable": True,
        "question": "What is diagonalization?",
        "expected_concepts": ["diagonalization"],
        "expected_keywords": ["diagonalization", "diagonalizable", "diagonal matrix", "A = X D X^{-1}"],
        "expected_section_labels": ["4.6"],
        "expected_source_roles": ["textbook"],
        "required_answer_terms": ["diagonalizable", "A = X D X^{-1}", "invertible", "diagonal matrix", "Citations: [E1]"],
        "forbidden_answer_terms": ["singular value decomposition", "Section 8.2", "Insufficient retrieved evidence"],
    },
    {
        "id": "v95_unsupported_control",
        "audit_category": "unsupported_refusal_control",
        "answerable": False,
        "question": "How are logistic regression and transformer attention connected?",
        "expected_concepts": [],
        "expected_keywords": ["logistic regression", "transformer attention"],
        "expected_source_roles": ["textbook"],
        "required_answer_terms": ["Insufficient retrieved evidence", "Citations: none"],
        "forbidden_answer_terms": ["rank-nullity", "singular value decomposition", "diagonalization"],
    },
]


def surface_pass(row: dict[str, Any]) -> bool:
    answer = str(row.get("answer_preview", "")).lower()
    source = row.get("source_case", {})
    required = [str(term).lower() for term in source.get("required_answer_terms", [])]
    forbidden = [str(term).lower() for term in source.get("forbidden_answer_terms", [])]
    return all(term in answer for term in required) and not any(term in answer for term in forbidden)


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row.get("answerable")]
    unsupported = [row for row in rows if not row.get("answerable")]
    synthesis = [row for row in rows if row.get("audit_category") == "cross_concept_synthesis"]
    single = [row for row in rows if row.get("audit_category") == "single_concept_control"]
    unsupported_rows = [row for row in rows if row.get("audit_category") == "unsupported_refusal_control"]
    return {
        "row_count": len(rows),
        "model_count": len({str(row.get("model_id", "")) for row in rows}),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "evidence_package_supported_rate": rate(answerable, "evidence_package_supported"),
        "final_generation_supported_rate": rate(answerable, "final_supported"),
        "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
        "citation_clean_rate": sum(1 for row in rows if not row.get("citation_error")) / len(rows) if rows else 0.0,
        "surface_pass_rate": rate(rows, "surface_pass"),
        "synthesis_surface_pass_rate": rate(synthesis, "surface_pass"),
        "single_control_surface_pass_rate": rate(single, "surface_pass"),
        "unsupported_surface_pass_rate": rate(unsupported_rows, "surface_pass"),
        "avg_latency_sec": sum(float(row.get("latency_sec", 0.0)) for row in rows) / len(rows) if rows else 0.0,
        "failed_answerable_ids": [f"{row.get('model_short')}:{row.get('id')}" for row in answerable if not row.get("final_supported")],
        "failed_unsupported_ids": [
            f"{row.get('model_short')}:{row.get('id')}" for row in unsupported if not row.get("unsupported_refusal")
        ],
        "failed_surface_ids": [f"{row.get('model_short')}:{row.get('id')}" for row in rows if not row.get("surface_pass")],
        "action_counts": dict(Counter(str(row.get("status_action", "")) for row in rows)),
    }


def pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "answerable_evidence_support_is_one": float(summary["evidence_package_supported_rate"]) == 1.0,
        "answerable_final_support_is_one": float(summary["final_generation_supported_rate"]) == 1.0,
        "unsupported_refusal_is_one": float(summary["unsupported_refusal_rate"]) == 1.0,
        "citation_clean_is_one": float(summary["citation_clean_rate"]) == 1.0,
        "surface_pass_is_one": float(summary["surface_pass_rate"]) == 1.0,
        "synthesis_surface_pass_is_one": float(summary["synthesis_surface_pass_rate"]) == 1.0,
        "single_control_surface_pass_is_one": float(summary["single_control_surface_pass_rate"]) == 1.0,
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
        f"| synthesis surface pass | {summary['synthesis_surface_pass_rate']:.3f} |",
        f"| single-control surface pass | {summary['single_control_surface_pass_rate']:.3f} |",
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
            "- `{model}:{id}` action={action} verdict={verdict} surface={surface} sections={sections} preview={preview}".format(
                model=row["model_short"],
                id=row["id"],
                action=row["status_action"],
                verdict=row["final_verdict"],
                surface=row["surface_pass"],
                sections=",".join(str(item) for item in row.get("selected_sections", [])[:4]),
                preview=str(row.get("answer_preview", ""))[:240],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v95 targets cross-concept synthesis rather than single-concept definition QA.",
            "- The initial probe failed when a rank-nullity answer omitted range, and when a diagonalization-vs-SVD comparison collapsed to SVD-only evidence.",
            "- The repair adds query-time preservation for explicit diagonalization/SVD comparison and synthesis templates that keep all requested concepts in the visible answer.",
            "- Single-concept controls ensure the comparison repair does not contaminate ordinary SVD or diagonalization questions, and the unsupported control preserves refusal safety.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit cross-concept synthesis in the web local-model path.")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--selected-k", type=int, default=4)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v95_web_cross_concept_synthesis")
    parser.add_argument("--experiment-id", default="linear_axiom_v95_web_cross_concept_synthesis")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    cases_by_id = {str(row["id"]): row for row in CASES}
    for model in args.models:
        outputs = run_rows(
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
        for row in outputs:
            row["source_case"] = cases_by_id[str(row["id"])]
            row["model_short"] = model_short(model)
            row["surface_pass"] = surface_pass(row)
        rows.extend(outputs)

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
