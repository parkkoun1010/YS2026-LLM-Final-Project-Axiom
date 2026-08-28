from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.fresh_external_pdf_generalization_experiment import (
    DEFAULT_ATKINS,
    DEFAULT_TOP_K,
    DEFAULT_UNSUPPORTED_THRESHOLD,
    DEFAULT_WALPOLE,
    EVAL_CASES,
    PDF_SPECS,
    all_terms_present,
    answer_external_question,
    build_chunks_for_pages,
    citation_clean,
    ocr_page_chunks,
    ocr_rows_to_pages,
    probe_text_layer,
    resolve_pdf_paths,
    summarize_structured_document,
    text_pdf_pages,
)
from axiom.generic_document_web_app import GenericDocumentRetriever
from axiom.io import read_jsonl, write_jsonl
from axiom.ocr_anchor_induction_experiment import anchor_terms_for_page, token_document_frequencies
from axiom.selective_ocr_expansion_experiment import EXPANDED_PAGES


EXPERIMENT_ID = "linear_axiom_v103_external_pdf_anchor_web_promotion"
DEFAULT_PROCESSED_ROOT = Path("axiom/data/processed_external_fresh_pdf_v103")
DEFAULT_INDEX_NAME = "fresh_external_pdf_v103_anchor_ocr"
DEFAULT_OUTPUT_DIR = Path("axiom/runs/linear_axiom_v103_external_pdf_anchor_web_promotion")
DEFAULT_V101_OCR_ROWS = Path("axiom/runs/linear_axiom_v101_selective_ocr_expansion/ocr_rows.jsonl")

V103_EXTRA_CASES: tuple[dict[str, Any], ...] = (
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
    },
)


def anchor_enhanced_ocr_chunks(pages: list[dict[str, Any]], spec: dict[str, Any]) -> list[dict[str, Any]]:
    chunks = ocr_page_chunks(pages, spec)
    df = token_document_frequencies(pages)
    pages_by_number = {int(row["page"]): row for row in pages if row.get("page")}
    for chunk in chunks:
        page = pages_by_number.get(int(chunk.get("page") or 0), {})
        anchors = anchor_terms_for_page(page, df, len(pages), limit=3) if page else []
        anchor_text = " ".join(anchors)
        chunk["ocr_anchor_terms"] = anchors
        chunk["structure_confidence"] = "ocr_page_with_idf_anchors"
        if anchor_text:
            old_heading = str(chunk.get("heading") or "")
            chunk["heading"] = f"OCR anchors: {anchor_text} | {old_heading}"
            chunk["section_title"] = f"OCR anchors: {anchor_text}"
    return chunks


def write_anchor_index(
    *,
    processed_root: Path,
    index_name: str,
    pages: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    documents: list[dict[str, Any]],
    source_ocr_rows: str,
) -> dict[str, Any]:
    output = processed_root / index_name
    write_jsonl(output / "pages.jsonl", pages)
    write_jsonl(output / "chunks.jsonl", chunks)
    manifest = {
        "dataset": "fresh_external_pdf_anchor_ocr",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "document_count": len(documents),
        "page_count": len(pages),
        "chunk_count": len(chunks),
        "source_ocr_rows": source_ocr_rows,
        "documents": documents,
    }
    write_jsonl(output / "manifest.jsonl", [manifest])
    return manifest


def build_v103_index(
    *,
    atkins: str | None,
    walpole: str | None,
    v101_ocr_rows: Path,
    processed_root: Path,
    index_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    resolved_paths = resolve_pdf_paths(atkins, walpole)
    specs: list[dict[str, Any]] = []
    for base in PDF_SPECS:
        copied = dict(base)
        copied["path"] = str(resolved_paths[str(base["doc_key"])])
        if copied["doc_key"] == "atkins_physical_chemistry_scan":
            copied["ocr_pages"] = EXPANDED_PAGES
        specs.append(copied)

    text_probes = [probe_text_layer(spec) for spec in specs]
    text_probe_by_key = {row["doc_key"]: row for row in text_probes}
    ocr_rows = read_jsonl(v101_ocr_rows)
    all_pages: list[dict[str, Any]] = []
    all_chunks: list[dict[str, Any]] = []
    documents: list[dict[str, Any]] = []

    for spec in specs:
        probe = text_probe_by_key[str(spec["doc_key"])]
        if probe["text_layer_status"] == "ocr_required":
            pages = ocr_rows_to_pages(spec, ocr_rows)
            pages_by_number = {int(row["page"]): row for row in pages if row.get("page")}
            pages = [pages_by_number[page] for page in EXPANDED_PAGES if page in pages_by_number]
            chunks = anchor_enhanced_ocr_chunks(pages, spec)
            strategy = "ocr_page_anchor"
            used_ocr = True
        else:
            pages = text_pdf_pages(spec)
            strategy, chunks = build_chunks_for_pages(pages, spec)
            used_ocr = False
        all_pages.extend(pages)
        all_chunks.extend(chunks)
        summary = summarize_structured_document(spec, pages, chunks, strategy, probe, used_ocr=used_ocr)
        if used_ocr:
            summary["ocr_anchor_mode"] = "idf_anchor_terms"
            summary["ocr_source"] = str(v101_ocr_rows)
            summary["ocr_page_count"] = len(pages)
            summary["ocr_anchor_sample"] = [chunk.get("ocr_anchor_terms", []) for chunk in chunks[:5]]
        documents.append(summary)

    manifest = write_anchor_index(
        processed_root=processed_root,
        index_name=index_name,
        pages=all_pages,
        chunks=all_chunks,
        documents=documents,
        source_ocr_rows=str(v101_ocr_rows),
    )
    return manifest, text_probes, documents, all_pages, all_chunks


def run_cases(
    retriever: GenericDocumentRetriever,
    *,
    top_k: int,
    unsupported_threshold: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cases = [*EVAL_CASES, *V103_EXTRA_CASES]
    for case in cases:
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
        top = evidence[0] if evidence else {}
        top_doc = str(top.get("doc_key", "")) if evidence else ""
        row = {
            "id": case["id"],
            "answerable": answerable,
            "question": case["question"],
            "expected_page": expected_page,
            "status": result.get("status"),
            "selected": bool(evidence),
            "selected_count": len(evidence),
            "top_doc_key": top_doc,
            "top_page": top.get("page"),
            "top_score": top.get("score") if evidence else 0.0,
            "top_external_score": top.get("external_score") if evidence else 0.0,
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
            "answer_preview": answer[:420],
            "top_heading": top.get("heading"),
            "top_ocr_anchor_terms": top.get("ocr_anchor_terms", []),
        }
        if answerable:
            page_required = expected_page is not None
            row["pass"] = bool(
                row["selected"]
                and row["top_doc_match"]
                and (row["top_page_match"] if page_required else True)
                and row["answer_expected_terms"]
                and row["citation_clean"]
            )
        else:
            row["pass"] = bool(row["unsupported_refusal"] and row["citation_clean"])
        rows.append(row)
    return rows


def rate(rows: list[dict[str, Any]], key: str) -> float:
    return sum(1 for row in rows if row.get(key)) / len(rows) if rows else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unsupported = [row for row in rows if not row["answerable"]]
    page_targeted = [row for row in answerable if row.get("expected_page") is not None]
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "answerable_selected_rate": rate(answerable, "selected"),
        "top_doc_match_rate": rate(answerable, "top_doc_match"),
        "top_page_match_rate": rate(page_targeted, "top_page_match"),
        "answer_expected_terms_rate": rate(answerable, "answer_expected_terms"),
        "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
        "citation_clean_rate": rate(rows, "citation_clean"),
        "pass_rate": rate(rows, "pass"),
        "failed_ids": [row["id"] for row in rows if not row["pass"]],
    }


def pass_summary(summary: dict[str, Any], documents: list[dict[str, Any]]) -> dict[str, Any]:
    docs_by_key = {row["doc_key"]: row for row in documents}
    atkins = docs_by_key.get("atkins_physical_chemistry_scan", {})
    checks = {
        "atkins_uses_anchor_ocr_route": atkins.get("router_strategy") == "ocr_page_anchor",
        "atkins_uses_24_ocr_pages": int(atkins.get("ocr_page_count") or 0) == len(EXPANDED_PAGES),
        "answerable_selected_is_one": summary["answerable_selected_rate"] == 1.0,
        "top_doc_match_is_one": summary["top_doc_match_rate"] == 1.0,
        "top_page_match_is_one": summary["top_page_match_rate"] == 1.0,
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
        f"- Runtime seconds: `{experiment['runtime_sec']:.2f}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Index: `{experiment['index_name']}`",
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
        f"| citation clean | {summary['citation_clean_rate']:.3f} |",
        f"| pass rate | {summary['pass_rate']:.3f} |",
        "",
        "## Documents",
        "",
        "| Document | Route | Pages | Chunks | OCR anchors |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in experiment["documents"]:
        lines.append(
            "| {doc} | `{route}` | {pages:.0f} | {chunks} | {anchors} |".format(
                doc=row.get("doc_key"),
                route=row.get("router_strategy"),
                pages=float(row.get("page_count") or 0.0),
                chunks=int(row.get("chunk_count") or 0),
                anchors=row.get("ocr_anchor_sample", "-"),
            )
        )
    lines.extend(["", "## Rows", ""])
    for row in experiment["rows"]:
        lines.append(
            "- `{id}` status={status} pass={passed} doc={doc} page={page} anchors={anchors} answer={answer}".format(
                id=row["id"],
                status=row["status"],
                passed=row["pass"],
                doc=row["top_doc_key"] or "-",
                page=row["top_page"] or "-",
                anchors=row.get("top_ocr_anchor_terms", []),
                answer=str(row["answer_preview"]).replace("\n", " ")[:260],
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
            "- v103 promotes the v102 24-page OCR anchor path into the external PDF web index.",
            "- It verifies the previous v101 residual pages 75 and 475 through the same answer/evidence path used by the web app.",
            "- It also adds an anchored unsupported personal-fact trap to make sure real OCR anchors cannot be used as evidence for unrelated claims.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Promote v102 OCR anchors into the fresh external PDF web index.")
    parser.add_argument("--atkins", default=str(DEFAULT_ATKINS))
    parser.add_argument("--walpole", default=str(DEFAULT_WALPOLE))
    parser.add_argument("--v101-ocr-rows", default=str(DEFAULT_V101_OCR_ROWS))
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
    manifest, text_probes, documents, pages, chunks = build_v103_index(
        atkins=args.atkins,
        walpole=args.walpole,
        v101_ocr_rows=Path(args.v101_ocr_rows),
        processed_root=Path(args.processed_root),
        index_name=args.index_name,
    )
    retriever = GenericDocumentRetriever(chunks)
    rows = run_cases(
        retriever,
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
        "manifest": manifest,
        "parameters": {
            "source_ocr_rows": args.v101_ocr_rows,
            "expanded_pages": EXPANDED_PAGES,
            "top_k": args.top_k,
            "unsupported_threshold": args.unsupported_threshold,
        },
        "text_probes": text_probes,
        "documents": documents,
        "page_count": len(pages),
        "chunk_count": len(chunks),
        "summary": summary,
        "pass_summary": pass_summary(summary, documents),
        "rows": rows,
    }
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
