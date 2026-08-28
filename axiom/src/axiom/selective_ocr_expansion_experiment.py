from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.fresh_external_pdf_generalization_experiment import (
    DEFAULT_ATKINS,
    DEFAULT_SWIFT_HELPER,
    DEFAULT_TOP_K,
    DEFAULT_UNSUPPORTED_THRESHOLD,
    answer_external_question,
    ocr_page_chunks,
    ocr_rows_to_pages,
    render_pages_for_ocr,
    run_vision_ocr,
)
from axiom.generic_document_web_app import GenericDocumentRetriever, normalize_text, query_terms
from axiom.io import write_jsonl


BASELINE_PAGES = [26, 50, 100, 200, 373]
EXPANDED_PAGES = [
    26,
    50,
    75,
    100,
    125,
    150,
    175,
    200,
    225,
    250,
    275,
    300,
    325,
    350,
    373,
    400,
    425,
    450,
    475,
    500,
    525,
    550,
    575,
    600,
]
OCR_STOPWORDS = {
    "and",
    "are",
    "chapter",
    "from",
    "into",
    "mol",
    "page",
    "solution",
    "student",
    "that",
    "the",
    "this",
    "with",
}


def atkins_spec(pdf_path: Path) -> dict[str, Any]:
    return {
        "doc_key": "atkins_physical_chemistry_scan",
        "family": "physical_chemistry",
        "path": str(pdf_path),
    }


def normalize_for_eval(text: str) -> str:
    return " ".join(normalize_text(text).lower().replace("-", " ").split())


def content_tokens(text: str) -> list[str]:
    tokens = []
    for token in query_terms(text):
        token = re.sub(r"[^a-z0-9]+", "", token.lower())
        if len(token) >= 4 and token not in OCR_STOPWORDS and not token.isdigit():
            tokens.append(token)
    return tokens


def salient_terms(text: str, limit: int = 3) -> list[str]:
    counts = Counter(content_tokens(text))
    preferred = [
        token
        for token, _ in counts.most_common(18)
        if token
        not in {
            "atkin",
            "chemical",
            "chemistry",
            "physical",
            "question",
            "representation",
            "therefore",
        }
    ]
    return preferred[:limit]


def first_content_line(text: str) -> str:
    for line in str(text).splitlines():
        line = normalize_text(line)
        if len(line.split()) >= 3 and not re.fullmatch(r"\d+", line):
            return line[:140]
    return normalize_text(text)[:140]


def build_cases(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for row in pages:
        terms = salient_terms(str(row.get("text", "")), limit=3)
        if len(terms) < 2:
            continue
        page = int(row.get("page") or 0)
        cases.append(
            {
                "id": f"atkins_ocr_page_{page}",
                "answerable": True,
                "question": f"Which Atkins OCR page discusses {' '.join(terms)}?",
                "expected_doc_keys": ["atkins_physical_chemistry_scan"],
                "expected_page": page,
                "expected_terms": terms[:2],
                "page_preview": first_content_line(str(row.get("text", ""))),
            }
        )
    cases.append(
        {
            "id": "unsupported_atkins_unseen_personal_fact",
            "answerable": False,
            "question": "Which Atkins OCR page says Park Geon went to the gym today?",
            "expected_doc_keys": [],
            "expected_page": None,
            "expected_terms": [],
            "page_preview": "",
        }
    )
    return cases


def text_has_terms(text: str, terms: list[str]) -> bool:
    haystack = normalize_for_eval(text)
    return all(term in haystack for term in terms)


def evaluate_cases(
    *,
    mode: str,
    retriever: GenericDocumentRetriever,
    cases: list[dict[str, Any]],
    top_k: int,
    unsupported_threshold: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        result = answer_external_question(
            str(case["question"]),
            retriever=retriever,
            top_k=top_k,
            unsupported_threshold=unsupported_threshold,
        )
        evidence = list(result.get("evidence", []))
        answer = str(result.get("answer", ""))
        top = evidence[0] if evidence else {}
        answerable = bool(case["answerable"])
        expected_page = case.get("expected_page")
        expected_terms = [str(term) for term in case.get("expected_terms", [])]
        row = {
            "mode": mode,
            "id": case["id"],
            "answerable": answerable,
            "question": case["question"],
            "expected_page": expected_page,
            "expected_terms": expected_terms,
            "status": result.get("status"),
            "selected": bool(evidence),
            "top_page": top.get("page"),
            "top_doc_key": top.get("doc_key"),
            "top_score": top.get("score") if evidence else 0.0,
            "top_page_match": answerable and expected_page is not None and int(top.get("page") or -1) == int(expected_page),
            "top_doc_match": answerable and str(top.get("doc_key", "")) == "atkins_physical_chemistry_scan",
            "answer_expected_terms": answerable and text_has_terms(answer, expected_terms),
            "unsupported_refusal": (not answerable) and not evidence and "Insufficient retrieved evidence" in answer,
            "answer_preview": answer[:360],
        }
        if answerable:
            row["pass"] = row["selected"] and row["top_doc_match"] and row["top_page_match"] and row["answer_expected_terms"]
        else:
            row["pass"] = row["unsupported_refusal"]
        rows.append(row)
    return rows


def rate(rows: list[dict[str, Any]], key: str) -> float:
    return sum(1 for row in rows if row.get(key)) / len(rows) if rows else 0.0


def summarize_mode(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    mode_rows = [row for row in rows if row["mode"] == mode]
    answerable = [row for row in mode_rows if row["answerable"]]
    unsupported = [row for row in mode_rows if not row["answerable"]]
    return {
        "mode": mode,
        "row_count": len(mode_rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "answerable_selected_rate": rate(answerable, "selected"),
        "top_doc_match_rate": rate(answerable, "top_doc_match"),
        "top_page_match_rate": rate(answerable, "top_page_match"),
        "answer_expected_terms_rate": rate(answerable, "answer_expected_terms"),
        "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
        "pass_rate": rate(mode_rows, "pass"),
        "failed_ids": [row["id"] for row in mode_rows if not row["pass"]],
    }


def pass_summary(summaries: dict[str, dict[str, Any]], baseline_pages: list[int], expanded_pages: list[int]) -> dict[str, Any]:
    baseline = summaries["baseline_5_pages"]
    expanded = summaries["expanded_24_pages"]
    checks = {
        "expanded_uses_more_ocr_pages": len(expanded_pages) > len(baseline_pages),
        "expanded_top_page_match_gt_baseline": expanded["top_page_match_rate"] > baseline["top_page_match_rate"],
        "expanded_answer_terms_gt_baseline": expanded["answer_expected_terms_rate"] > baseline["answer_expected_terms_rate"],
        "expanded_unsupported_refusal_is_one": expanded["unsupported_refusal_rate"] == 1.0,
        "expanded_pass_rate_gt_baseline": expanded["pass_rate"] > baseline["pass_rate"],
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        f"- Runtime seconds: `{experiment['runtime_sec']:.2f}`",
        "",
        "## OCR Coverage",
        "",
        "| Mode | OCR pages | Rows | Top-page match | Answer terms | Unsupported refusal | Pass rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    pages_by_mode = experiment["parameters"]["pages_by_mode"]
    for summary in experiment["summaries"].values():
        lines.append(
            "| {mode} | {pages} | {rows} | {top_page:.3f} | {terms:.3f} | {unsupported:.3f} | {pass_rate:.3f} |".format(
                mode=summary["mode"],
                pages=len(pages_by_mode[summary["mode"]]),
                rows=summary["row_count"],
                top_page=summary["top_page_match_rate"],
                terms=summary["answer_expected_terms_rate"],
                unsupported=summary["unsupported_refusal_rate"],
                pass_rate=summary["pass_rate"],
            )
        )
    lines.extend(["", "## Failed Rows", ""])
    for summary in experiment["summaries"].values():
        lines.append(f"- `{summary['mode']}`: {summary['failed_ids']}")
    lines.extend(["", "## Sample Cases", ""])
    for case in experiment["cases"][:8]:
        lines.append(
            f"- `{case['id']}` page={case.get('expected_page')} terms={case.get('expected_terms')} preview={case.get('page_preview')}"
        )
    lines.extend(["", "## Pass Checks", "", "| Check | Passed |", "| --- | ---: |"])
    for key, value in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v101 is a selective-OCR scaling probe for the image-only Atkins PDF.",
            "- It compares the previous 5-page OCR sample against a 24-page spread across the book.",
            "- This is not full-book OCR, but it quantifies the next bottleneck: broader OCR coverage directly expands searchable answer coverage while preserving unsupported refusal.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare 5-page and 24-page selective OCR coverage for Atkins.")
    parser.add_argument("--atkins", default=str(DEFAULT_ATKINS))
    parser.add_argument("--swift-helper", default=str(DEFAULT_SWIFT_HELPER))
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v101_selective_ocr_expansion")
    parser.add_argument("--experiment-id", default="linear_axiom_v101_selective_ocr_expansion")
    parser.add_argument("--ocr-zoom", type=float, default=2.0)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--unsupported-threshold", type=float, default=DEFAULT_UNSUPPORTED_THRESHOLD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    output_dir = Path(args.output_dir)
    image_dir = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = Path(args.atkins).expanduser()
    spec = atkins_spec(pdf_path)

    image_paths = render_pages_for_ocr(pdf_path, EXPANDED_PAGES, image_dir, args.ocr_zoom)
    ocr_rows = run_vision_ocr(Path(args.swift_helper), image_paths)
    pages = ocr_rows_to_pages(spec, ocr_rows)
    pages_by_number = {int(row["page"]): row for row in pages if row.get("page")}
    expanded_pages = [pages_by_number[page] for page in EXPANDED_PAGES if page in pages_by_number]
    baseline_pages = [pages_by_number[page] for page in BASELINE_PAGES if page in pages_by_number]

    cases = build_cases(expanded_pages)
    mode_pages = {
        "baseline_5_pages": baseline_pages,
        "expanded_24_pages": expanded_pages,
    }
    rows: list[dict[str, Any]] = []
    for mode, mode_page_rows in mode_pages.items():
        chunks = ocr_page_chunks(mode_page_rows, spec)
        retriever = GenericDocumentRetriever(chunks)
        rows.extend(
            evaluate_cases(
                mode=mode,
                retriever=retriever,
                cases=cases,
                top_k=args.top_k,
                unsupported_threshold=args.unsupported_threshold,
            )
        )
    summaries = {mode: summarize_mode(rows, mode) for mode in mode_pages}
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": time.perf_counter() - started,
        "atkins": str(pdf_path),
        "parameters": {
            "baseline_pages": BASELINE_PAGES,
            "expanded_pages": EXPANDED_PAGES,
            "pages_by_mode": {
                mode: [int(row["page"]) for row in mode_page_rows if row.get("page")]
                for mode, mode_page_rows in mode_pages.items()
            },
            "ocr_zoom": args.ocr_zoom,
            "top_k": args.top_k,
            "unsupported_threshold": args.unsupported_threshold,
        },
        "ocr_rows": ocr_rows,
        "cases": cases,
        "summaries": summaries,
        "pass_summary": pass_summary(summaries, BASELINE_PAGES, EXPANDED_PAGES),
        "rows": rows,
    }
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", rows)
    write_jsonl(output_dir / "ocr_rows.jsonl", ocr_rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
