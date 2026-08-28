from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.fresh_external_pdf_generalization_experiment import (
    DEFAULT_INDEX_NAME,
    DEFAULT_PROCESSED_ROOT,
    DEFAULT_TOP_K,
    DEFAULT_UNSUPPORTED_THRESHOLD,
    EVAL_CASES,
    all_terms_present,
    answer_external_question,
)
from axiom.fresh_external_pdf_web_app import (
    document_status_markdown,
    evidence_markdown,
    load_manifest,
    status_markdown,
)
from axiom.generic_document_web_app import GenericDocumentRetriever
from axiom.io import write_jsonl


def citation_clean(answer: str, selected_count: int) -> bool:
    if selected_count == 0:
        return "Citations: none" in answer and "[E1]" not in answer
    return "Citations: [E1]" in answer


def row_pass(row: dict[str, Any]) -> bool:
    if not row["answerable"]:
        return bool(row["refused"] and row["citation_clean"] and row["evidence_markdown_empty"])
    return bool(
        row["selected"]
        and row["top_doc_match"]
        and row["answer_expected_terms"]
        and row["citation_clean"]
        and row["evidence_markdown_has_doc"]
        and row["status_markdown_has_status"]
    )


def run_cases(
    *,
    retriever: GenericDocumentRetriever,
    top_k: int,
    unsupported_threshold: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in EVAL_CASES:
        result = answer_external_question(
            str(case["question"]),
            retriever=retriever,
            top_k=top_k,
            unsupported_threshold=unsupported_threshold,
        )
        evidence = list(result.get("evidence", []))
        answer = str(result.get("answer", ""))
        evidence_md = evidence_markdown(evidence)
        status_md = status_markdown(result)
        answerable = bool(case["answerable"])
        expected_docs = {str(item) for item in case.get("expected_doc_keys", [])}
        expected_terms = [str(item) for item in case.get("expected_terms", [])]
        top_doc = str(evidence[0].get("doc_key", "")) if evidence else ""
        row = {
            "id": case["id"],
            "answerable": answerable,
            "question": case["question"],
            "status": result.get("status"),
            "selected": bool(evidence),
            "selected_count": len(evidence),
            "top_doc_key": top_doc,
            "top_doc_match": answerable and (not expected_docs or top_doc in expected_docs),
            "answer_expected_terms": answerable and all_terms_present(answer, expected_terms),
            "refused": (not answerable) and not evidence and "Insufficient retrieved evidence" in answer,
            "citation_clean": citation_clean(answer, len(evidence)),
            "evidence_markdown_has_doc": (not answerable) or ("doc=`" in evidence_md and "score=`" in evidence_md),
            "evidence_markdown_empty": answerable or "_No evidence selected._" in evidence_md,
            "status_markdown_has_status": "- status: `" in status_md and "- selected_evidence:" in status_md,
            "answer_preview": answer[:360],
            "evidence_markdown_preview": evidence_md[:360],
            "status_markdown_preview": status_md[:260],
        }
        row["pass"] = row_pass(row)
        rows.append(row)
    return rows


def rate(rows: list[dict[str, Any]], key: str) -> float:
    return sum(1 for row in rows if row.get(key)) / len(rows) if rows else 0.0


def summarize(rows: list[dict[str, Any]], manifest_markdown: str) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "answerable_selected_rate": rate(answerable, "selected"),
        "answerable_top_doc_match_rate": rate(answerable, "top_doc_match"),
        "answer_expected_terms_rate": rate(answerable, "answer_expected_terms"),
        "unsupported_refusal_rate": rate(unsupported, "refused"),
        "citation_clean_rate": rate(rows, "citation_clean"),
        "evidence_markdown_doc_rate": rate(answerable, "evidence_markdown_has_doc"),
        "unsupported_empty_evidence_markdown_rate": rate(unsupported, "evidence_markdown_empty"),
        "status_markdown_rate": rate(rows, "status_markdown_has_status"),
        "manifest_mentions_ocr_required": "`ocr_required`" in manifest_markdown,
        "manifest_mentions_ocr_caveat": "full-book OCR remains future work" in manifest_markdown,
        "pass_rate": rate(rows, "pass"),
        "failed_ids": [row["id"] for row in rows if not row["pass"]],
    }


def pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "answerable_selected_is_one": summary["answerable_selected_rate"] == 1.0,
        "answerable_top_doc_match_is_one": summary["answerable_top_doc_match_rate"] == 1.0,
        "answer_expected_terms_is_one": summary["answer_expected_terms_rate"] == 1.0,
        "unsupported_refusal_is_one": summary["unsupported_refusal_rate"] == 1.0,
        "citation_clean_is_one": summary["citation_clean_rate"] == 1.0,
        "evidence_markdown_doc_is_one": summary["evidence_markdown_doc_rate"] == 1.0,
        "unsupported_empty_evidence_markdown_is_one": summary["unsupported_empty_evidence_markdown_rate"] == 1.0,
        "status_markdown_is_one": summary["status_markdown_rate"] == 1.0,
        "manifest_mentions_ocr_required": bool(summary["manifest_mentions_ocr_required"]),
        "manifest_mentions_ocr_caveat": bool(summary["manifest_mentions_ocr_caveat"]),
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
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Index: `{experiment['index_name']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| rows | {summary['row_count']} |",
        f"| answerable selected | {summary['answerable_selected_rate']:.3f} |",
        f"| top doc match | {summary['answerable_top_doc_match_rate']:.3f} |",
        f"| answer expected terms | {summary['answer_expected_terms_rate']:.3f} |",
        f"| unsupported refusal | {summary['unsupported_refusal_rate']:.3f} |",
        f"| citation clean | {summary['citation_clean_rate']:.3f} |",
        f"| evidence markdown doc | {summary['evidence_markdown_doc_rate']:.3f} |",
        f"| status markdown | {summary['status_markdown_rate']:.3f} |",
        f"| pass rate | {summary['pass_rate']:.3f} |",
        "",
        "## Rows",
        "",
    ]
    for row in experiment["rows"]:
        lines.append(
            "- `{id}` status={status} pass={passed} doc={doc} answer={answer}".format(
                id=row["id"],
                status=row["status"],
                passed=row["pass"],
                doc=row["top_doc_key"] or "-",
                answer=str(row["answer_preview"]).replace("\n", " ")[:220],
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
            "- v100 validates the user-facing markdown surface for the v99 external PDF index.",
            "- It checks not only retrieval and answer terms, but also evidence/status rendering and whether the app visibly warns that Atkins is OCR-sample-only.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit the v99 fresh external PDF web answer surface.")
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_INDEX_NAME)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v100_fresh_external_pdf_web_surface")
    parser.add_argument("--experiment-id", default="linear_axiom_v100_fresh_external_pdf_web_surface")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--unsupported-threshold", type=float, default=DEFAULT_UNSUPPORTED_THRESHOLD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    retriever = GenericDocumentRetriever.from_index(processed_root, args.index_name)
    manifest_md = document_status_markdown(load_manifest(processed_root, args.index_name))
    rows = run_cases(
        retriever=retriever,
        top_k=args.top_k,
        unsupported_threshold=args.unsupported_threshold,
    )
    summary = summarize(rows, manifest_md)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "parameters": {
            "top_k": args.top_k,
            "unsupported_threshold": args.unsupported_threshold,
        },
        "manifest_markdown": manifest_md,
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


if __name__ == "__main__":
    main()
