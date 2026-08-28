from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.adaptive_document_structure_router_experiment import EVAL_CASES
from axiom.generic_document_web_app import (
    DEFAULT_INDEX_NAME,
    DEFAULT_OUTPUT_ROOT,
    GenericDocumentRetriever,
    answer_generic_question,
    normalize_text,
    write_adaptive_index,
)
from axiom.io import write_jsonl


def normalize_for_eval(text: str) -> str:
    normalized = normalize_text(text).lower()
    normalized = normalized.replace("-", " ")
    return " ".join(normalized.split())


def all_terms_present_for_eval(text: str, terms: list[str]) -> bool:
    haystack = normalize_for_eval(text)
    return all(normalize_for_eval(term) in haystack for term in terms)


def citation_clean(answer: str, selected_count: int) -> bool:
    if selected_count == 0:
        return "Citations: none" in answer and "[E1]" not in answer
    return "Citations: [E1]" in answer


def row_pass(row: dict[str, Any]) -> bool:
    if not row["answerable"]:
        return bool(row["unsupported_refusal"] and row["citation_clean"])
    return bool(
        row["selected"]
        and row["top_doc_match"]
        and row["answer_expected_terms"]
        and row["citation_clean"]
    )


def run_cases(
    *,
    retriever: GenericDocumentRetriever,
    top_k: int,
    unsupported_threshold: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in EVAL_CASES:
        result = answer_generic_question(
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
        top_doc = str(evidence[0].get("doc_key", "")) if evidence else ""
        selected = bool(evidence)
        row = {
            "id": case["id"],
            "answerable": answerable,
            "question": case["question"],
            "status": result.get("status"),
            "selected": selected,
            "selected_count": len(evidence),
            "top_doc_key": top_doc,
            "top_score": evidence[0].get("score") if evidence else 0.0,
            "top_doc_match": answerable and (not expected_docs or top_doc in expected_docs),
            "answer_expected_terms": answerable and all_terms_present_for_eval(answer, expected_terms),
            "unsupported_refusal": (not answerable) and not selected and "Insufficient retrieved evidence" in answer,
            "citation_clean": citation_clean(answer, len(evidence)),
            "answer_preview": answer[:360],
            "evidence_preview": str(evidence[0].get("text", ""))[:360] if evidence else "",
        }
        row["pass"] = row_pass(row)
        rows.append(row)
    return rows


def rate(rows: list[dict[str, Any]], key: str) -> float:
    return sum(1 for row in rows if row.get(key)) / len(rows) if rows else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "answerable_selected_rate": rate(answerable, "selected"),
        "answerable_top_doc_match_rate": rate(answerable, "top_doc_match"),
        "answer_expected_terms_rate": rate(answerable, "answer_expected_terms"),
        "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
        "citation_clean_rate": rate(rows, "citation_clean"),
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
        f"| answerable | {summary['answerable_count']} |",
        f"| unsupported | {summary['unsupported_count']} |",
        f"| answerable selected | {summary['answerable_selected_rate']:.3f} |",
        f"| top doc match | {summary['answerable_top_doc_match_rate']:.3f} |",
        f"| answer expected terms | {summary['answer_expected_terms_rate']:.3f} |",
        f"| unsupported refusal | {summary['unsupported_refusal_rate']:.3f} |",
        f"| citation clean | {summary['citation_clean_rate']:.3f} |",
        f"| pass rate | {summary['pass_rate']:.3f} |",
        "",
        "## Rows",
        "",
    ]
    for row in experiment["rows"]:
        lines.append(
            "- `{id}` status={status} pass={passed} doc={doc} score={score:.4f} answer={answer}".format(
                id=row["id"],
                status=row["status"],
                passed=row["pass"],
                doc=row["top_doc_key"] or "-",
                score=float(row.get("top_score") or 0.0),
                answer=str(row["answer_preview"]).replace("\n", " ")[:240],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v98 turns the v97 adaptive-router index into a user-facing generic web QA path.",
            "- The path is extractive and citation-grounded: it answers from selected evidence and refuses when retrieval is weak or an explicit section is absent.",
            "- This is intentionally separate from the linear-algebra local-model web path because the generic mixed corpus has no domain-specific verifier yet.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate generic web QA over the adaptive mixed-document index.")
    parser.add_argument("--processed-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_INDEX_NAME)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v98_generic_document_web_qa")
    parser.add_argument("--experiment-id", default="linear_axiom_v98_generic_document_web_qa")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--unsupported-threshold", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    manifest = write_adaptive_index(project_root=Path.cwd(), output_root=processed_root, index_name=args.index_name)
    retriever = GenericDocumentRetriever.from_index(processed_root, args.index_name)
    rows = run_cases(
        retriever=retriever,
        top_k=args.top_k,
        unsupported_threshold=args.unsupported_threshold,
    )
    summary = summarize(rows)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "manifest": manifest,
        "parameters": {
            "top_k": args.top_k,
            "unsupported_threshold": args.unsupported_threshold,
        },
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
