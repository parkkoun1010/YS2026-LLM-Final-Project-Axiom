from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.ingest import extract_pdf_pages
from axiom.io import write_jsonl
from axiom.linear_structuring import (
    DEFAULT_SOLUTIONS,
    DEFAULT_TEXTBOOK,
    build_section_chunks,
    filter_body_pages,
    find_section_heading,
)
from axiom.new_document_onboarding_smoke_experiment import (
    DOCUMENTS as SLIDE_DOCUMENTS,
    EVAL_CASES as SLIDE_EVAL_CASES,
    MetadataTfidfRetriever,
    count_bullets,
    extractive_preview,
    generic_heading_chunks,
    generic_heading_for_page,
)


SECTION_TARGET_RE = re.compile(r"\b(?:section\s*)?(?P<section>\d+(?:\.\d+){1,3})\b", re.IGNORECASE)


TEXTBOOK_SAMPLE_PAGES = 80

DOC_SPECS: tuple[dict[str, Any], ...] = (
    {
        "doc_key": "linear_textbook_sample",
        "family": "linear_algebra_textbook",
        "path": str(DEFAULT_TEXTBOOK),
        "root": str(DEFAULT_TEXTBOOK.parent),
        "expected_router": "book_numeric",
        "body_start_page": 24,
        "max_pages": TEXTBOOK_SAMPLE_PAGES,
    },
    {
        "doc_key": "linear_solution_sample",
        "family": "linear_algebra_solution_manual",
        "path": str(DEFAULT_SOLUTIONS),
        "root": str(DEFAULT_TEXTBOOK.parent),
        "expected_router": "book_numeric",
        "body_start_page": 9,
        "max_pages": TEXTBOOK_SAMPLE_PAGES,
    },
    *(
        {
            "doc_key": doc["doc_key"],
            "family": doc["family"],
            "path": doc["path"],
            "root": ".",
            "expected_router": "slide_heading",
            "body_start_page": None,
            "max_pages": None,
        }
        for doc in SLIDE_DOCUMENTS
    ),
)

EVAL_CASES: tuple[dict[str, Any], ...] = (
    {
        "id": "textbook_homogeneous_equation",
        "answerable": True,
        "question": "What is a homogeneous linear equation?",
        "expected_doc_keys": ["linear_textbook_sample"],
        "expected_terms": ["homogeneous", "right-hand side is zero"],
    },
    {
        "id": "textbook_finite_fields",
        "answerable": True,
        "question": "What topic is Section 1.1.4 about?",
        "expected_doc_keys": ["linear_textbook_sample"],
        "expected_terms": ["Finite fields", "discrete mathematics"],
    },
    *SLIDE_EVAL_CASES,
)


def enrich_pages(pages: list[dict[str, Any]], spec: dict[str, Any]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in pages:
        copied = dict(row)
        copied["doc_key"] = spec["doc_key"]
        copied["doc_family"] = spec["family"]
        copied["document_path"] = spec["path"]
        enriched.append(copied)
    return enriched


def load_pages_for_spec(project_root: Path, spec: dict[str, Any]) -> list[dict[str, Any]]:
    root = Path(spec["root"])
    if not root.is_absolute():
        root = project_root / root
    path = Path(spec["path"])
    if not path.is_absolute():
        path = project_root / path
    pages = extract_pdf_pages(path, root)
    if spec.get("body_start_page") is not None:
        pages = filter_body_pages(pages, int(spec["body_start_page"]))
    if spec.get("max_pages") is not None:
        pages = pages[: int(spec["max_pages"])]
    return enrich_pages(pages, spec)


def page_words(row: dict[str, Any]) -> int:
    return len(str(row.get("text", "")).split())


def router_features(pages: list[dict[str, Any]]) -> dict[str, float]:
    page_count = len(pages)
    if not pages:
        return {
            "page_count": 0,
            "avg_words_per_page": 0.0,
            "avg_bullets_per_page": 0.0,
            "numeric_heading_page_rate": 0.0,
            "generic_heading_page_rate": 0.0,
        }
    return {
        "page_count": float(page_count),
        "avg_words_per_page": statistics.mean(page_words(row) for row in pages),
        "avg_bullets_per_page": statistics.mean(count_bullets(str(row["text"])) for row in pages),
        "numeric_heading_page_rate": statistics.mean(
            1.0 if find_section_heading(str(row["text"])) is not None else 0.0 for row in pages
        ),
        "generic_heading_page_rate": statistics.mean(
            1.0 if generic_heading_for_page(str(row["text"]))[1] > 0.0 else 0.0 for row in pages
        ),
    }


def route_document(features: dict[str, float]) -> str:
    if features["avg_words_per_page"] >= 180:
        return "book_numeric"
    if features["numeric_heading_page_rate"] >= 0.20 and features["avg_words_per_page"] >= 120:
        return "book_numeric"
    return "slide_heading"


def add_doc_metadata(chunks: list[dict[str, Any]], spec: dict[str, Any], strategy: str) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        copied = dict(chunk)
        copied["doc_key"] = spec["doc_key"]
        copied["doc_family"] = spec["family"]
        copied["document_path"] = spec["path"]
        copied["router_strategy"] = strategy
        copied["heading"] = str(copied.get("section_title") or copied.get("heading") or "")
        copied["chunk_id"] = f"{spec['doc_key']}:{strategy}:{index}:{copied.get('chunk_id', index)}"
        enriched.append(copied)
    return enriched


def numeric_chunks(pages: list[dict[str, Any]], spec: dict[str, Any]) -> list[dict[str, Any]]:
    return add_doc_metadata(build_section_chunks(pages, max_words=700, overlap_words=80), spec, "book_numeric")


def slide_chunks(pages: list[dict[str, Any]], spec: dict[str, Any]) -> list[dict[str, Any]]:
    return add_doc_metadata(generic_heading_chunks(pages), spec, "slide_heading")


def chunk_section_label_rate(chunks: list[dict[str, Any]]) -> float:
    return sum(1 for chunk in chunks if chunk.get("section_label")) / len(chunks) if chunks else 0.0


def chunk_heading_rate(chunks: list[dict[str, Any]]) -> float:
    return sum(1 for chunk in chunks if chunk.get("heading")) / len(chunks) if chunks else 0.0


def chunks_per_page(chunks: list[dict[str, Any]], page_count: int) -> float:
    return len(chunks) / page_count if page_count else 0.0


def evaluate_retrieval(mode: str, chunks: list[dict[str, Any]], top_k: int, unsupported_threshold: float) -> list[dict[str, Any]]:
    retriever = MetadataTfidfRetriever(chunks)
    corpus_sections = {str(chunk.get("section_label")) for chunk in chunks if chunk.get("section_label")}
    rows: list[dict[str, Any]] = []
    for case in EVAL_CASES:
        results = retriever.search(str(case["question"]), top_k=top_k)
        results = inject_explicit_section_targets(str(case["question"]), chunks, results, top_k=top_k)
        top = results[0] if results else {}
        top_text = str(top.get("text", ""))
        top_k_text = "\n".join(str(row.get("text", "")) for row in results)
        top_score = float(top.get("score", 0.0)) if top else 0.0
        answerable = bool(case["answerable"])
        expected_terms = [str(item) for item in case.get("expected_terms", [])]
        expected_doc_keys = set(str(item) for item in case.get("expected_doc_keys", []))
        missing_explicit_section = explicit_section_missing(str(case["question"]), corpus_sections)
        unsupported_refusal = (not answerable) and (top_score < unsupported_threshold or missing_explicit_section)
        rows.append(
            {
                "kind": "retrieval",
                "mode": mode,
                "id": case["id"],
                "answerable": answerable,
                "question": case["question"],
                "top_score": top_score,
                "top_chunk_id": top.get("chunk_id"),
                "top_doc_key": top.get("doc_key"),
                "top_page": top.get("page"),
                "top_strategy": top.get("router_strategy"),
                "top1_doc_match": answerable and (not expected_doc_keys or str(top.get("doc_key")) in expected_doc_keys),
                "topk_doc_match": answerable
                and (
                    not expected_doc_keys
                    or any(str(result.get("doc_key")) in expected_doc_keys for result in results)
                ),
                "top1_expected_terms": answerable and all_terms_present_normalized(top_text, expected_terms),
                "topk_expected_terms": answerable and all_terms_present_normalized(top_k_text, expected_terms),
                "unsupported_refusal": unsupported_refusal,
                "missing_explicit_section": missing_explicit_section,
                "preview": "Insufficient retrieved evidence."
                if unsupported_refusal
                else extractive_preview(results, expected_terms),
            }
        )
    return rows


def normalize_for_term_match(text: str) -> str:
    normalized = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
    normalized = normalized.replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", normalized).strip().lower()


def all_terms_present_normalized(text: str, terms: list[str]) -> bool:
    haystack = normalize_for_term_match(text)
    return all(normalize_for_term_match(term) in haystack for term in terms)


def explicit_section_missing(query: str, corpus_sections: set[str]) -> bool:
    matches = {match.group("section") for match in SECTION_TARGET_RE.finditer(query)}
    return bool(matches) and not any(section in corpus_sections for section in matches)


def explicit_section_targets(query: str) -> set[str]:
    return {match.group("section") for match in SECTION_TARGET_RE.finditer(query)}


def inject_explicit_section_targets(
    query: str,
    chunks: list[dict[str, Any]],
    results: list[dict[str, Any]],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    targets = explicit_section_targets(query)
    if not targets:
        return results
    matches = [chunk for chunk in chunks if str(chunk.get("section_label")) in targets]
    if not matches:
        return results
    injected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk in matches[:top_k]:
        row = dict(chunk)
        row["score"] = 1.0
        injected.append(row)
        seen.add(str(row.get("chunk_id")))
    for row in results:
        if str(row.get("chunk_id")) not in seen:
            injected.append(row)
        if len(injected) >= top_k:
            break
    for index, row in enumerate(injected, start=1):
        row["rank"] = index
    return injected[:top_k]


def rate(rows: list[dict[str, Any]], key: str) -> float:
    return sum(1 for row in rows if row.get(key)) / len(rows) if rows else 0.0


def retrieval_summary(rows: list[dict[str, Any]], mode: str, chunk_count: int) -> dict[str, Any]:
    mode_rows = [row for row in rows if row["mode"] == mode]
    answerable = [row for row in mode_rows if row["answerable"]]
    unsupported = [row for row in mode_rows if not row["answerable"]]
    return {
        "mode": mode,
        "chunk_count": chunk_count,
        "row_count": len(mode_rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "top1_doc_match_rate": rate(answerable, "top1_doc_match"),
        "topk_doc_match_rate": rate(answerable, "topk_doc_match"),
        "top1_expected_terms_rate": rate(answerable, "top1_expected_terms"),
        "topk_expected_terms_rate": rate(answerable, "topk_expected_terms"),
        "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
        "failed_answerable_ids": [
            row["id"] for row in answerable if not (row["topk_doc_match"] and row["topk_expected_terms"])
        ],
        "failed_unsupported_ids": [row["id"] for row in unsupported if not row["unsupported_refusal"]],
    }


def pass_summary(document_rows: list[dict[str, Any]], retrieval_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    adaptive = next(row for row in retrieval_summaries if row["mode"] == "adaptive_router")
    book_rows = [row for row in document_rows if row["expected_router"] == "book_numeric"]
    slide_rows = [row for row in document_rows if row["expected_router"] == "slide_heading"]
    checks = {
        "router_type_accuracy_is_one": rate(document_rows, "router_match") == 1.0,
        "book_adaptive_section_label_rate_ge_0_90": all(row["adaptive_section_label_rate"] >= 0.90 for row in book_rows),
        "slide_adaptive_heading_rate_ge_0_90": all(row["adaptive_heading_rate"] >= 0.90 for row in slide_rows),
        "slide_numeric_wrong_chunks_per_page_lt_0_30": all(row["numeric_chunks_per_page"] < 0.30 for row in slide_rows),
        "adaptive_topk_doc_match_ge_0_90": adaptive["topk_doc_match_rate"] >= 0.90,
        "adaptive_topk_expected_terms_ge_0_90": adaptive["topk_expected_terms_rate"] >= 0.90,
        "adaptive_unsupported_refusal_is_one": adaptive["unsupported_refusal_rate"] == 1.0,
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "interpretation": (
            "A lightweight feature router can choose numeric book structure for dense textbook/solution PDFs "
            "and generic heading structure for slide/report PDFs, avoiding the v96 manual strategy choice."
        ),
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        f"- Documents: `{len(experiment['documents'])}`",
        f"- Eval cases: `{len(EVAL_CASES)}`",
        "",
        "## Adaptive Router",
        "",
        "| Document | Expected | Predicted | Words/page | Bullets/page | Numeric rate | Generic rate | Numeric chunks/page | Adaptive chunks/page | Adaptive section labels | Adaptive headings |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["documents"]:
        lines.append(
            "| {doc_key} | {expected_router} | {predicted_router} | {avg_words_per_page:.1f} | "
            "{avg_bullets_per_page:.1f} | {numeric_heading_page_rate:.3f} | {generic_heading_page_rate:.3f} | "
            "{numeric_chunks_per_page:.3f} | {adaptive_chunks_per_page:.3f} | "
            "{adaptive_section_label_rate:.3f} | {adaptive_heading_rate:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Mixed Retrieval",
            "",
            "| Mode | Chunks | Top-1 doc | Top-k doc | Top-1 terms | Top-k terms | Unsupported refusal |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in experiment["retrieval_summaries"]:
        lines.append(
            "| {mode} | {chunk_count} | {top1_doc_match_rate:.3f} | {topk_doc_match_rate:.3f} | "
            "{top1_expected_terms_rate:.3f} | {topk_expected_terms_rate:.3f} | "
            "{unsupported_refusal_rate:.3f} |".format(**row)
        )
    lines.extend(["", "## Failed Retrieval Rows", ""])
    failures = False
    for row in experiment["retrieval_summaries"]:
        if row["failed_answerable_ids"] or row["failed_unsupported_ids"]:
            failures = True
            lines.append(
                f"- `{row['mode']}` answerable={row['failed_answerable_ids']} unsupported={row['failed_unsupported_ids']}"
            )
    if not failures:
        lines.append("- None under this bounded router test.")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v97 removes the manual strategy choice left by v96.",
            "- Dense textbook/solution pages are routed to numeric section structure; short slide/report pages are routed to generic heading structure.",
            "- This is still a lightweight router, not a universal document parser. The next harder step would be mixed-layout documents with both textbook chapters and slide/report appendices.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate adaptive document-type routing for automatic PDF structuring.")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v97_adaptive_document_structure_router")
    parser.add_argument("--experiment-id", default="linear_axiom_v97_adaptive_document_structure_router")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--unsupported-threshold", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path.cwd()
    document_rows: list[dict[str, Any]] = []
    mode_chunks: dict[str, list[dict[str, Any]]] = {
        "always_numeric": [],
        "always_generic": [],
        "adaptive_router": [],
    }

    for spec in DOC_SPECS:
        pages = load_pages_for_spec(project_root, spec)
        features = router_features(pages)
        predicted = route_document(features)
        numeric = numeric_chunks(pages, spec)
        generic = slide_chunks(pages, spec)
        adaptive = numeric if predicted == "book_numeric" else generic
        page_count = int(features["page_count"])
        mode_chunks["always_numeric"].extend(numeric)
        mode_chunks["always_generic"].extend(generic)
        mode_chunks["adaptive_router"].extend(adaptive)
        document_rows.append(
            {
                "kind": "document",
                "doc_key": spec["doc_key"],
                "family": spec["family"],
                "expected_router": spec["expected_router"],
                "predicted_router": predicted,
                "router_match": predicted == spec["expected_router"],
                **features,
                "numeric_chunk_count": len(numeric),
                "generic_chunk_count": len(generic),
                "adaptive_chunk_count": len(adaptive),
                "numeric_chunks_per_page": chunks_per_page(numeric, page_count),
                "generic_chunks_per_page": chunks_per_page(generic, page_count),
                "adaptive_chunks_per_page": chunks_per_page(adaptive, page_count),
                "adaptive_section_label_rate": chunk_section_label_rate(adaptive),
                "adaptive_heading_rate": chunk_heading_rate(adaptive),
            }
        )

    retrieval_rows: list[dict[str, Any]] = []
    retrieval_summaries: list[dict[str, Any]] = []
    for mode, chunks in mode_chunks.items():
        rows = evaluate_retrieval(mode, chunks, top_k=args.top_k, unsupported_threshold=args.unsupported_threshold)
        retrieval_rows.extend(rows)
        retrieval_summaries.append(retrieval_summary(rows, mode=mode, chunk_count=len(chunks)))

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "documents": document_rows,
        "retrieval_summaries": retrieval_summaries,
        "pass_summary": pass_summary(document_rows, retrieval_summaries),
        "rows": document_rows + retrieval_rows,
        "parameters": {
            "textbook_sample_pages": TEXTBOOK_SAMPLE_PAGES,
            "top_k": args.top_k,
            "unsupported_threshold": args.unsupported_threshold,
        },
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", experiment["rows"])
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
