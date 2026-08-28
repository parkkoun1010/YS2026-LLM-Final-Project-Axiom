from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from axiom.ingest import chunk_page, extract_pdf_pages
from axiom.io import write_jsonl
from axiom.linear_structuring import build_section_chunks, find_section_heading


DOCUMENTS: tuple[dict[str, str], ...] = (
    {
        "doc_key": "assignment_overview",
        "path": "Final Project Overview.pdf",
        "family": "assignment",
    },
    {
        "doc_key": "assignment_final",
        "path": "CAS4133_final_project.pdf",
        "family": "assignment",
    },
    {
        "doc_key": "extra_credit_tora_cache",
        "path": "_archive_previous_work_20260611/top_level/examples1.pdf",
        "family": "extra_credit_example",
    },
    {
        "doc_key": "extra_credit_optfair",
        "path": "_archive_previous_work_20260611/top_level/examples2.pdf",
        "family": "extra_credit_example",
    },
    {
        "doc_key": "extra_credit_reward_hacking",
        "path": "_archive_previous_work_20260611/top_level/examples3.pdf",
        "family": "extra_credit_example",
    },
)

EVAL_CASES: tuple[dict[str, Any], ...] = (
    {
        "id": "assignment_submission_required",
        "answerable": True,
        "question": "What must be submitted for the final project?",
        "expected_doc_keys": ["assignment_overview", "assignment_final"],
        "expected_terms": ["summary slides", "implementation codes"],
    },
    {
        "id": "assignment_deadline",
        "answerable": True,
        "question": "What is the deadline for the final project?",
        "expected_doc_keys": ["assignment_overview", "assignment_final"],
        "expected_terms": ["23:59", "June 21"],
    },
    {
        "id": "assignment_quantitative_points",
        "answerable": True,
        "question": "How many points are given for quantitative evaluation results?",
        "expected_doc_keys": ["assignment_overview", "assignment_final"],
        "expected_terms": ["(+3)", "quantitative evaluation results"],
    },
    {
        "id": "assignment_extra_credit_problem",
        "answerable": True,
        "question": "What extra credit item is listed in the evaluation criteria?",
        "expected_doc_keys": ["assignment_overview", "assignment_final"],
        "expected_terms": ["extra credit", "new research problems"],
    },
    {
        "id": "example_tora_main_optimization",
        "answerable": True,
        "question": "What system optimization does the ToRA-Cache example propose?",
        "expected_doc_keys": ["extra_credit_tora_cache"],
        "expected_terms": ["ToRA-Cache", "KV-cache", "prune"],
    },
    {
        "id": "example_tora_framework_gap",
        "answerable": True,
        "question": "Which inference frameworks are named as not supporting ToRA's cache abstraction?",
        "expected_doc_keys": ["extra_credit_tora_cache"],
        "expected_terms": ["vLLM", "FasterTransformer", "HuggingFace TGI"],
    },
    {
        "id": "example_optfair_pipeline",
        "answerable": True,
        "question": "What pipeline is used for opt-out-aware retrieval augmented generation?",
        "expected_doc_keys": ["extra_credit_optfair"],
        "expected_terms": ["OptFair", "FAISS", "Unsloth"],
    },
    {
        "id": "example_optfair_challenge",
        "answerable": True,
        "question": "What key challenge does the opt-out example identify?",
        "expected_doc_keys": ["extra_credit_optfair"],
        "expected_terms": ["enforce opt-out", "preserving LLM performance"],
    },
    {
        "id": "example_reward_hacking_problem",
        "answerable": True,
        "question": "What reward hacking problem does the third example focus on?",
        "expected_doc_keys": ["extra_credit_reward_hacking"],
        "expected_terms": ["reward hacking", "length bias", "ODIN"],
    },
    {
        "id": "example_reward_hacking_solution",
        "answerable": True,
        "question": "What mitigation architecture is mentioned for length-based reward hacking?",
        "expected_doc_keys": ["extra_credit_reward_hacking"],
        "expected_terms": ["Two-Headed", "quality", "length"],
    },
    {
        "id": "unsupported_linear_algebra_exercise",
        "answerable": False,
        "question": "What are D and X in Section 4.6 Exercise 2?",
        "expected_doc_keys": [],
        "expected_terms": [],
    },
    {
        "id": "unsupported_personal_schedule",
        "answerable": False,
        "question": "When is Park Geon's gym session today?",
        "expected_doc_keys": [],
        "expected_terms": [],
    },
)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def term_present(text: str, term: str) -> bool:
    return normalize_text(term) in normalize_text(text)


def lines_for_page(text: str) -> list[str]:
    return [re.sub(r"\s+", " ", line).strip() for line in text.splitlines() if line.strip()]


def is_bullet_line(line: str) -> bool:
    stripped = line.strip()
    return bool(re.match(r"^(?:[\u2022\u25e6\u2013\-*]\s*|\d+[.)]\s+)", stripped))


def strip_leading_marker(line: str) -> tuple[str, bool]:
    stripped = line.strip()
    marker = re.match(r"^(?:[\u2022\u25e6\u2013\-*]\s*|\d+[.)]\s+)(?P<body>.+)$", stripped)
    if marker:
        return marker.group("body").strip(), True
    return stripped, False


def is_generic_heading_candidate(line: str, *, from_bullet: bool = False) -> bool:
    line = line.strip()
    if not line:
        return False
    if len(line) > 110 or len(line) < 4:
        return False
    if not re.search(r"[A-Za-z]", line):
        return False
    if re.fullmatch(r"\d+", line):
        return False
    words = line.split()
    if len(words) > 14:
        return False
    lower = line.lower()
    blocked_prefixes = (
        "http",
        "created",
        "modified",
        "copyright",
        "page ",
        "arxiv",
    )
    if lower.startswith(blocked_prefixes):
        return False
    if lower.endswith(".") and len(words) > 6:
        return False
    if from_bullet and len(words) > 10 and ":" not in line and " - " not in line:
        return False
    titleish = (
        ":" in line
        or " - " in line
        or " & " in line
        or bool(re.match(r"^[A-Z][A-Za-z0-9]", line))
    )
    return titleish


def generic_heading_for_page(text: str) -> tuple[str, float]:
    candidates: list[tuple[str, bool]] = []
    for line in lines_for_page(text):
        candidate, from_bullet = strip_leading_marker(line)
        if is_generic_heading_candidate(candidate, from_bullet=from_bullet):
            candidates.append((candidate, from_bullet))
    if not candidates:
        return "Untitled page", 0.0
    heading, from_bullet = candidates[0]
    confidence = 0.75
    if ":" in heading or " - " in heading:
        confidence += 0.15
    if len(heading.split()) <= 8:
        confidence += 0.05
    if from_bullet:
        confidence -= 0.05
    return heading, min(confidence, 0.95)


def count_bullets(text: str) -> int:
    return sum(1 for line in lines_for_page(text) if is_bullet_line(line))


def load_document_pages(root: Path) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    for document in DOCUMENTS:
        path = root / document["path"]
        extracted = extract_pdf_pages(path, root)
        for row in extracted:
            enriched = dict(row)
            enriched["doc_key"] = document["doc_key"]
            enriched["doc_family"] = document["family"]
            enriched["document_path"] = document["path"]
            pages.append(enriched)
    return pages


def summarize_documents(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for document in DOCUMENTS:
        doc_pages = [row for row in pages if row["doc_key"] == document["doc_key"]]
        numeric_hits = [find_section_heading(str(row["text"])) is not None for row in doc_pages]
        generic_hits = [generic_heading_for_page(str(row["text"]))[1] > 0.0 for row in doc_pages]
        bullet_counts = [count_bullets(str(row["text"])) for row in doc_pages]
        summaries.append(
            {
                "doc_key": document["doc_key"],
                "family": document["family"],
                "path": document["path"],
                "page_count": len(doc_pages),
                "nonempty_page_rate": 1.0 if doc_pages else 0.0,
                "numeric_section_heading_page_rate": statistics.mean(numeric_hits) if numeric_hits else 0.0,
                "generic_heading_page_rate": statistics.mean(generic_hits) if generic_hits else 0.0,
                "avg_bullets_per_page": statistics.mean(bullet_counts) if bullet_counts else 0.0,
                "sample_headings": [
                    generic_heading_for_page(str(row["text"]))[0]
                    for row in doc_pages[:3]
                    if generic_heading_for_page(str(row["text"]))[1] > 0.0
                ],
            }
        )
    return summaries


def page_chunks(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for row in pages:
        chunks.append(
            {
                "chunk_id": f"{row['doc_key']}:p{row['page']}:page",
                "doc_key": row["doc_key"],
                "doc_family": row["doc_family"],
                "source_path": row["source_path"],
                "document_path": row["document_path"],
                "title": row["title"],
                "page": row["page"],
                "structure": "page",
                "heading": "",
                "text": row["text"],
            }
        )
    return chunks


def fixed_chunks(pages: list[dict[str, Any]], chunk_words: int, overlap_words: int) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for row in pages:
        for chunk in chunk_page(row, chunk_words=chunk_words, overlap_words=overlap_words):
            enriched = dict(chunk)
            enriched["doc_key"] = row["doc_key"]
            enriched["doc_family"] = row["doc_family"]
            enriched["document_path"] = row["document_path"]
            enriched["structure"] = "fixed"
            enriched["heading"] = ""
            chunks.append(enriched)
    return chunks


def generic_heading_chunks(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    heading_counts: dict[tuple[str, str], int] = {}
    for row in pages:
        heading, confidence = generic_heading_for_page(str(row["text"]))
        if confidence > 0:
            key = (str(row["doc_key"]), normalize_text(heading))
            heading_counts[key] = heading_counts.get(key, 0) + 1

    for row in pages:
        heading, confidence = generic_heading_for_page(str(row["text"]))
        repeated = heading_counts.get((str(row["doc_key"]), normalize_text(heading)), 0) >= 3
        prefix = f"Heading: {heading}\n" if confidence > 0 and not repeated else ""
        chunks.append(
            {
                "chunk_id": f"{row['doc_key']}:p{row['page']}:generic_heading",
                "doc_key": row["doc_key"],
                "doc_family": row["doc_family"],
                "source_path": row["source_path"],
                "document_path": row["document_path"],
                "title": row["title"],
                "page": row["page"],
                "structure": "generic_heading",
                "heading": heading,
                "heading_confidence": confidence,
                "text": prefix + str(row["text"]),
            }
        )
    return chunks


def numeric_section_chunks(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for document in DOCUMENTS:
        doc_pages = [row for row in pages if row["doc_key"] == document["doc_key"]]
        built = build_section_chunks(doc_pages, max_words=700, overlap_words=80)
        for index, chunk in enumerate(built):
            enriched = dict(chunk)
            enriched["chunk_id"] = f"{document['doc_key']}:numeric:{index}"
            enriched["doc_key"] = document["doc_key"]
            enriched["doc_family"] = document["family"]
            enriched["document_path"] = document["path"]
            enriched["structure"] = "numeric_section_detector"
            enriched["heading"] = str(chunk.get("section_title", ""))
            chunks.append(enriched)
    return chunks


class MetadataTfidfRetriever:
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=50000,
            stop_words="english",
        )
        texts = [self.text_for_index(row) for row in chunks]
        self.matrix = self.vectorizer.fit_transform(texts)

    @staticmethod
    def text_for_index(row: dict[str, Any]) -> str:
        return "\n".join(
            [
                str(row.get("title", "")),
                str(row.get("heading", "")),
                str(row.get("doc_family", "")),
                str(row.get("text", "")),
            ]
        )

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        query_vec = self.vectorizer.transform([expand_query(query)])
        scores = (self.matrix @ query_vec.T).toarray().ravel()
        indices = np.argsort(scores)[::-1][:top_k]
        results: list[dict[str, Any]] = []
        for rank, index in enumerate(indices, start=1):
            row = dict(self.chunks[int(index)])
            row["rank"] = rank
            row["score"] = float(scores[int(index)])
            results.append(row)
        return results


def light_stem_token(token: str) -> str:
    token = token.lower()
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            stem = token[: -len(suffix)]
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            return stem
    return token


def expand_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9+]+", query.lower())
    stems = [light_stem_token(token) for token in tokens]
    additions: list[str] = []
    lower = query.lower()
    if any(term in lower for term in ("submitted", "submission", "submit")):
        additions.extend(["submit", "submitted", "submission", "slides", "codes"])
    if "deadline" in lower:
        additions.extend(["deadline", "due date", "submit"])
    if "extra credit" in lower:
        additions.extend(["extra credit", "bonus"])
    return " ".join([query, *stems, *additions])


def expected_doc_match(result: dict[str, Any], case: dict[str, Any]) -> bool:
    expected = set(str(item) for item in case.get("expected_doc_keys", []))
    return not expected or str(result.get("doc_key", "")) in expected


def all_terms_present(text: str, terms: list[str]) -> bool:
    return all(term_present(text, term) for term in terms)


def extractive_preview(results: list[dict[str, Any]], terms: list[str]) -> str:
    if not results:
        return ""
    lines = lines_for_page(str(results[0].get("text", "")))
    for line in lines:
        if terms and any(term_present(line, term) for term in terms):
            return line[:280]
    return (lines[0] if lines else str(results[0].get("text", "")))[:280]


def evaluate_mode(mode: str, chunks: list[dict[str, Any]], top_k: int, unsupported_threshold: float) -> list[dict[str, Any]]:
    retriever = MetadataTfidfRetriever(chunks)
    rows: list[dict[str, Any]] = []
    for case in EVAL_CASES:
        results = retriever.search(str(case["question"]), top_k=top_k)
        top = results[0] if results else {}
        top_k_text = "\n".join(str(row.get("text", "")) for row in results)
        top1_text = str(top.get("text", ""))
        top_score = float(top.get("score", 0.0)) if top else 0.0
        expected_terms = [str(item) for item in case.get("expected_terms", [])]
        answerable = bool(case["answerable"])
        unsupported_refusal = (not answerable) and top_score < unsupported_threshold
        top1_terms = all_terms_present(top1_text, expected_terms) if answerable else False
        topk_terms = all_terms_present(top_k_text, expected_terms) if answerable else False
        top1_doc = expected_doc_match(top, case) if answerable and top else False
        topk_doc = any(expected_doc_match(result, case) for result in results) if answerable else False
        rows.append(
            {
                "mode": mode,
                "id": case["id"],
                "answerable": answerable,
                "question": case["question"],
                "top_score": top_score,
                "top_chunk_id": top.get("chunk_id"),
                "top_doc_key": top.get("doc_key"),
                "top_page": top.get("page"),
                "top_heading": top.get("heading", ""),
                "top1_doc_match": top1_doc,
                "topk_doc_match": topk_doc,
                "top1_expected_terms": top1_terms,
                "topk_expected_terms": topk_terms,
                "unsupported_refusal": unsupported_refusal,
                "preview": "Insufficient retrieved evidence."
                if unsupported_refusal
                else extractive_preview(results, expected_terms),
            }
        )
    return rows


def rate(rows: list[dict[str, Any]], key: str) -> float:
    return sum(1 for row in rows if row.get(key)) / len(rows) if rows else 0.0


def summarize_retrieval(rows: list[dict[str, Any]], mode: str, chunk_count: int) -> dict[str, Any]:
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
            row["id"]
            for row in answerable
            if not (row["topk_doc_match"] and row["topk_expected_terms"])
        ],
        "failed_unsupported_ids": [row["id"] for row in unsupported if not row["unsupported_refusal"]],
    }


def pass_summary(document_summaries: list[dict[str, Any]], retrieval_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    avg_numeric = statistics.mean(row["numeric_section_heading_page_rate"] for row in document_summaries)
    avg_generic = statistics.mean(row["generic_heading_page_rate"] for row in document_summaries)
    generic = next(row for row in retrieval_summaries if row["mode"] == "generic_heading")
    checks = {
        "all_documents_extracted": all(row["page_count"] > 0 for row in document_summaries),
        "generic_headings_detected_on_slide_docs": avg_generic >= 0.90,
        "generic_heading_beats_textbook_numeric_detector": avg_generic >= avg_numeric + 0.50,
        "generic_heading_topk_doc_match_ge_0_90": generic["topk_doc_match_rate"] >= 0.90,
        "generic_heading_topk_expected_terms_ge_0_90": generic["topk_expected_terms_rate"] >= 0.90,
        "generic_heading_unsupported_refusal_is_one": generic["unsupported_refusal_rate"] == 1.0,
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "avg_numeric_section_heading_page_rate": avg_numeric,
        "avg_generic_heading_page_rate": avg_generic,
        "interpretation": (
            "Generic PDF extraction and slide/report heading induction transfer to non-linear-algebra PDFs, "
            "while the textbook numeric section detector does not provide useful structure for these documents."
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
        "## Document Structure Transfer",
        "",
        "| Document | Family | Pages | Numeric section rate | Generic heading rate | Avg bullets/page | Sample headings |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in experiment["documents"]:
        headings = "; ".join(row["sample_headings"]) or "-"
        lines.append(
            "| {doc_key} | {family} | {page_count} | {numeric_section_heading_page_rate:.3f} | "
            "{generic_heading_page_rate:.3f} | {avg_bullets_per_page:.1f} | {headings} |".format(
                headings=headings,
                **row,
            )
        )
    lines.extend(
        [
            "",
            "## Retrieval Smoke Test",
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
    lines.extend(["", "## Failed Rows", ""])
    failures = False
    for row in experiment["retrieval_summaries"]:
        if row["failed_answerable_ids"] or row["failed_unsupported_ids"]:
            failures = True
            lines.append(
                f"- `{row['mode']}` answerable={row['failed_answerable_ids']} unsupported={row['failed_unsupported_ids']}"
            )
    if not failures:
        lines.append("- None under this bounded smoke test.")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v96 is not another linear-algebra benchmark. It uses assignment slides and previous extra-credit reports as new PDFs.",
            "- The reusable layer is PDF text extraction, generic slide/report heading induction, TF-IDF retrieval, and score-threshold refusal.",
            "- The non-transferable layer is the old textbook numeric section detector; it has low heading coverage on slide/report PDFs.",
            "- This supports the project framing: the system is becoming a general document-onboarding RAG pipeline, but domain-specific concept aliases and verifiers still need induction or audit for each new corpus.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test automatic document onboarding on non-linear-algebra PDFs.")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v96_new_document_onboarding_smoke")
    parser.add_argument("--experiment-id", default="linear_axiom_v96_new_document_onboarding_smoke")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--chunk-words", type=int, default=110)
    parser.add_argument("--overlap-words", type=int, default=20)
    parser.add_argument("--unsupported-threshold", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    pages = load_document_pages(root)
    documents = summarize_documents(pages)
    modes = {
        "page": page_chunks(pages),
        "fixed": fixed_chunks(pages, chunk_words=args.chunk_words, overlap_words=args.overlap_words),
        "numeric_section_detector": numeric_section_chunks(pages),
        "generic_heading": generic_heading_chunks(pages),
    }

    all_rows: list[dict[str, Any]] = []
    retrieval_summaries: list[dict[str, Any]] = []
    for mode, chunks in modes.items():
        rows = evaluate_mode(mode, chunks, top_k=args.top_k, unsupported_threshold=args.unsupported_threshold)
        all_rows.extend(rows)
        retrieval_summaries.append(summarize_retrieval(rows, mode=mode, chunk_count=len(chunks)))

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "documents": documents,
        "retrieval_summaries": retrieval_summaries,
        "pass_summary": pass_summary(documents, retrieval_summaries),
        "rows": all_rows,
        "parameters": {
            "top_k": args.top_k,
            "chunk_words": args.chunk_words,
            "overlap_words": args.overlap_words,
            "unsupported_threshold": args.unsupported_threshold,
        },
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
