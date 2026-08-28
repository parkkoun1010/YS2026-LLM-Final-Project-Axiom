from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.fresh_external_pdf_anchor_web_promotion_experiment import (
    DEFAULT_INDEX_NAME,
    DEFAULT_PROCESSED_ROOT,
)
from axiom.fresh_external_pdf_generalization_experiment import (
    DEFAULT_TOP_K,
    DEFAULT_UNSUPPORTED_THRESHOLD,
    EVAL_CASES,
    all_terms_present,
    answer_external_question,
    citation_clean,
    missing_claim_terms,
    missing_high_risk_terms,
    rerank_external_results,
    support_term_count,
)
from axiom.adaptive_document_structure_router_experiment import explicit_section_missing
from axiom.generic_document_web_app import GenericDocumentRetriever
from axiom.io import write_jsonl


EXPERIMENT_ID = "linear_axiom_v104_external_claim_decomposition_guard"
DEFAULT_OUTPUT_DIR = Path("axiom/runs/linear_axiom_v104_external_claim_decomposition_guard")

CLAIM_GUARD_CASES: tuple[dict[str, Any], ...] = (
    {
        "id": "atkins_anchor_page_75_web",
        "answerable": True,
        "question": "Which Atkins OCR page discusses dycl reaction combustion?",
        "expected_doc_keys": ["atkins_physical_chemistry_scan"],
        "expected_page": 75,
        "expected_terms": ["dycl", "reaction"],
    },
    {
        "id": "atkins_anchor_page_475_web",
        "answerable": True,
        "question": "Which Atkins OCR page discusses concentration nuclear exchange?",
        "expected_doc_keys": ["atkins_physical_chemistry_scan"],
        "expected_page": 475,
        "expected_terms": ["concentration", "exchange"],
    },
    {
        "id": "unsupported_anchor_personal_fact",
        "answerable": False,
        "question": "Which Atkins OCR page says dycl reaction proves Park Geon went to the gym today?",
        "expected_doc_keys": [],
        "expected_page": None,
        "expected_terms": [],
        "expected_missing_claim_terms": [],
    },
    {
        "id": "unsupported_anchor_moonstone_claim",
        "answerable": False,
        "question": "Which Atkins OCR page says dycl reaction proves the catalyst is made of moonstone?",
        "expected_doc_keys": [],
        "expected_page": None,
        "expected_terms": [],
        "expected_missing_claim_terms": ["catalyst", "moonstone"],
    },
    {
        "id": "unsupported_anchor_unicorn_policy",
        "answerable": False,
        "question": "Which Atkins OCR page says concentration exchange confirms a blue unicorn policy?",
        "expected_doc_keys": [],
        "expected_page": None,
        "expected_terms": [],
        "expected_missing_claim_terms": ["blue", "unicorn", "policy"],
    },
    {
        "id": "unsupported_anchor_crypto_rule",
        "answerable": False,
        "question": "Which Atkins OCR page says dycl reaction supports a cryptocurrency trading rule?",
        "expected_doc_keys": [],
        "expected_page": None,
        "expected_terms": [],
        "expected_missing_claim_terms": ["cryptocurrency", "trad", "rule"],
    },
)


def high_risk_only_baseline(
    question: str,
    *,
    retriever: GenericDocumentRetriever,
    top_k: int,
    unsupported_threshold: float,
) -> dict[str, Any]:
    corpus_sections = {str(row.get("section_label")) for row in retriever.chunks if row.get("section_label")}
    missing_section = explicit_section_missing(question, corpus_sections)
    results = rerank_external_results(question, retriever.search(question, top_k=max(top_k, 12)), top_k=top_k)
    top_score = float(results[0].get("external_score", results[0].get("score", 0.0))) if results else 0.0
    support_hits = support_term_count(question, results)
    missing_high_risk = missing_high_risk_terms(question, results)
    refused = bool(not results or top_score < unsupported_threshold or missing_section or support_hits == 0 or missing_high_risk)
    if missing_section:
        status = "refused_missing_explicit_section"
    elif missing_high_risk:
        status = "refused_unsupported_high_risk_claim_terms"
    elif refused:
        status = "refused_low_or_unsupported_retrieval"
    else:
        status = "answered_with_extract"
    return {
        "status": status,
        "selected": not refused and bool(results),
        "top_page": results[0].get("page") if results and not refused else None,
        "top_doc_key": results[0].get("doc_key") if results and not refused else "",
        "support_term_count": support_hits,
        "missing_high_risk_terms": missing_high_risk,
    }


def run_cases(
    *,
    retriever: GenericDocumentRetriever,
    top_k: int,
    unsupported_threshold: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cases = [*EVAL_CASES, *CLAIM_GUARD_CASES]
    for case in cases:
        baseline = high_risk_only_baseline(
            str(case["question"]),
            retriever=retriever,
            top_k=top_k,
            unsupported_threshold=unsupported_threshold,
        )
        result = answer_external_question(
            str(case["question"]),
            retriever=retriever,
            top_k=top_k,
            unsupported_threshold=unsupported_threshold,
        )
        evidence = list(result.get("evidence", []))
        answer = str(result.get("answer", ""))
        answerable = bool(case["answerable"])
        expected_docs = {str(item) for item in case.get("expected_doc_keys", [])}
        expected_terms = [str(item) for item in case.get("expected_terms", [])]
        expected_page = case.get("expected_page")
        expected_missing_claim_terms = set(case.get("expected_missing_claim_terms", []))
        top = evidence[0] if evidence else {}
        top_doc = str(top.get("doc_key", "")) if evidence else ""
        missing_claim = list(result.get("missing_claim_terms", []))
        row = {
            "id": case["id"],
            "answerable": answerable,
            "question": case["question"],
            "expected_page": expected_page,
            "baseline_status": baseline["status"],
            "baseline_selected": baseline["selected"],
            "status": result.get("status"),
            "selected": bool(evidence),
            "top_doc_key": top_doc,
            "top_page": top.get("page"),
            "top_doc_match": answerable and (not expected_docs or top_doc in expected_docs),
            "top_page_match": (
                answerable
                and expected_page is not None
                and int(top.get("page") or -1) == int(expected_page)
            ),
            "answer_expected_terms": answerable and all_terms_present(answer, expected_terms),
            "unsupported_refusal": (not answerable) and not evidence and "Insufficient retrieved evidence" in answer,
            "citation_clean": citation_clean(answer, len(evidence)),
            "support_term_count": result.get("support_term_count"),
            "missing_high_risk_terms": result.get("missing_high_risk_terms", []),
            "missing_claim_terms": missing_claim,
            "expected_missing_claim_terms_found": bool(
                expected_missing_claim_terms and expected_missing_claim_terms.intersection(missing_claim)
            )
            or not expected_missing_claim_terms,
            "answer_preview": answer[:360],
        }
        if answerable:
            row["pass"] = bool(
                row["selected"]
                and row["top_doc_match"]
                and (row["top_page_match"] if expected_page is not None else True)
                and row["answer_expected_terms"]
                and row["citation_clean"]
            )
        else:
            row["pass"] = bool(
                row["unsupported_refusal"]
                and row["citation_clean"]
                and row["expected_missing_claim_terms_found"]
            )
        rows.append(row)
    return rows


def rate(rows: list[dict[str, Any]], key: str) -> float:
    return sum(1 for row in rows if row.get(key)) / len(rows) if rows else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    anchored_unsupported = [row for row in unsupported if "anchor_" in row["id"]]
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "answerable_selected_rate": rate(answerable, "selected"),
        "top_doc_match_rate": rate(answerable, "top_doc_match"),
        "top_page_match_rate": rate(
            [row for row in answerable if row.get("expected_page") is not None], "top_page_match"
        ),
        "answer_expected_terms_rate": rate(answerable, "answer_expected_terms"),
        "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
        "anchored_unsupported_refusal_rate": rate(anchored_unsupported, "unsupported_refusal"),
        "baseline_anchored_unsupported_false_answer_rate": rate(anchored_unsupported, "baseline_selected"),
        "claim_term_detection_rate": rate(anchored_unsupported, "expected_missing_claim_terms_found"),
        "citation_clean_rate": rate(rows, "citation_clean"),
        "pass_rate": rate(rows, "pass"),
        "failed_ids": [row["id"] for row in rows if not row["pass"]],
        "baseline_false_answer_ids": [
            row["id"] for row in anchored_unsupported if row.get("baseline_selected")
        ],
    }


def pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "answerable_selected_is_one": summary["answerable_selected_rate"] == 1.0,
        "top_doc_match_is_one": summary["top_doc_match_rate"] == 1.0,
        "top_page_match_is_one": summary["top_page_match_rate"] == 1.0,
        "answer_expected_terms_is_one": summary["answer_expected_terms_rate"] == 1.0,
        "unsupported_refusal_is_one": summary["unsupported_refusal_rate"] == 1.0,
        "anchored_unsupported_refusal_is_one": summary["anchored_unsupported_refusal_rate"] == 1.0,
        "baseline_exposes_false_answers": summary["baseline_anchored_unsupported_false_answer_rate"] > 0.0,
        "claim_term_detection_is_one": summary["claim_term_detection_rate"] == 1.0,
        "citation_clean_is_one": summary["citation_clean_rate"] == 1.0,
        "pass_rate_is_one": summary["pass_rate"] == 1.0,
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    summary = experiment["summary"]
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        f"- Runtime seconds: `{experiment['runtime_sec']:.2f}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| rows | {summary['row_count']} |",
        f"| answerable selected | {summary['answerable_selected_rate']:.3f} |",
        f"| top doc match | {summary['top_doc_match_rate']:.3f} |",
        f"| top page match | {summary['top_page_match_rate']:.3f} |",
        f"| answer expected terms | {summary['answer_expected_terms_rate']:.3f} |",
        f"| unsupported refusal | {summary['unsupported_refusal_rate']:.3f} |",
        f"| anchored unsupported refusal | {summary['anchored_unsupported_refusal_rate']:.3f} |",
        f"| baseline anchored false answer | {summary['baseline_anchored_unsupported_false_answer_rate']:.3f} |",
        f"| claim term detection | {summary['claim_term_detection_rate']:.3f} |",
        f"| citation clean | {summary['citation_clean_rate']:.3f} |",
        f"| pass rate | {summary['pass_rate']:.3f} |",
        "",
        "## Rows",
        "",
    ]
    for row in experiment["rows"]:
        lines.append(
            "- `{id}` base={base} final={status} pass={passed} missing_claim={missing} answer={answer}".format(
                id=row["id"],
                base=row["baseline_status"],
                status=row["status"],
                passed=row["pass"],
                missing=row.get("missing_claim_terms", []),
                answer=str(row.get("answer_preview", "")).replace("\n", " ")[:220],
            )
        )
    lines.extend(["", "## Pass Checks", "", "| Check | Passed |", "| --- | ---: |"])
    for key, value in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v104 generalizes the v103 high-risk-name fix into an assertive-claim decomposition guard.",
            "- The old high-risk-only baseline still answers anchored traps containing terms such as moonstone, unicorn, and cryptocurrency.",
            "- The new guard refuses when an assertive question contains content claim terms that are absent from retrieved evidence, while preserving ordinary answerable OCR-anchor and text-layer questions.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit external PDF claim decomposition refusal guard.")
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_INDEX_NAME)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--experiment-id", default=EXPERIMENT_ID)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--unsupported-threshold", type=float, default=DEFAULT_UNSUPPORTED_THRESHOLD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    retriever = GenericDocumentRetriever.from_index(Path(args.processed_root), args.index_name)
    rows = run_cases(
        retriever=retriever,
        top_k=args.top_k,
        unsupported_threshold=args.unsupported_threshold,
    )
    summary = summarize(rows)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": time.perf_counter() - started,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "parameters": {
            "top_k": args.top_k,
            "unsupported_threshold": args.unsupported_threshold,
        },
        "summary": summary,
        "pass_summary": pass_summary(summary),
        "rows": rows,
    }
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
