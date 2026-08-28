from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.fresh_external_pdf_generalization_experiment import (
    DEFAULT_ATKINS,
    DEFAULT_TOP_K,
    DEFAULT_UNSUPPORTED_THRESHOLD,
    answer_external_question,
    ocr_page_chunks,
    ocr_rows_to_pages,
)
from axiom.generic_document_web_app import GenericDocumentRetriever, normalize_text, query_terms
from axiom.io import read_jsonl, write_jsonl
from axiom.selective_ocr_expansion_experiment import (
    EXPANDED_PAGES,
    OCR_STOPWORDS,
    atkins_spec,
    build_cases as build_naive_cases,
    evaluate_cases,
    summarize_mode,
)


EXPERIMENT_ID = "linear_axiom_v102_ocr_anchor_induction"
DEFAULT_V101_OCR_ROWS = Path("axiom/runs/linear_axiom_v101_selective_ocr_expansion/ocr_rows.jsonl")
DEFAULT_OUTPUT_DIR = Path("axiom/runs/linear_axiom_v102_ocr_anchor_induction")

ANCHOR_STOPWORDS = OCR_STOPWORDS | {
    "accompany",
    "answer",
    "answers",
    "atkins",
    "calculated",
    "calculation",
    "chemistry",
    "discussion",
    "equation",
    "figure",
    "manual",
    "physical",
    "problem",
    "question",
    "solution",
    "solutions",
    "student",
    "therefore",
    "where",
    "which",
    "kjmol",
    "kimo",
    "rtink",
    "x10k",
}


def normalize_for_eval(text: str) -> str:
    return " ".join(normalize_text(text).lower().replace("-", " ").split())


def clean_anchor_token(token: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", token.lower())


def looks_like_ocr_noise(token: str) -> bool:
    if len(token) < 4:
        return True
    if token in ANCHOR_STOPWORDS or token.isdigit():
        return True
    alpha = sum(1 for char in token if char.isalpha())
    digit = sum(1 for char in token if char.isdigit())
    if alpha == 0:
        return True
    if digit:
        return True
    if digit > alpha + 2:
        return True
    vowels = sum(1 for char in token if char in "aeiou")
    if alpha >= 5 and vowels == 0:
        return True
    return False


def content_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for token in query_terms(text):
        cleaned = clean_anchor_token(token)
        if not looks_like_ocr_noise(cleaned):
            tokens.append(cleaned)
    return tokens


def code_like_tokens(text: str) -> list[str]:
    codes: list[str] = []
    for raw in re.findall(r"\b[DEIP]\d{1,2}[A-Z]\.\d+\(?[a-z]?\)?", text):
        normalized = clean_anchor_token(raw)
        if len(normalized) >= 3:
            codes.append(normalized)
    return codes


def token_document_frequencies(pages: list[dict[str, Any]]) -> Counter[str]:
    df: Counter[str] = Counter()
    for page in pages:
        seen = set(content_tokens(str(page.get("text", ""))))
        df.update(seen)
    return df


def line_bonus(token: str, text: str) -> float:
    first_lines = [normalize_for_eval(line) for line in str(text).splitlines()[:8]]
    if any(token in set(query_terms(line)) or token in line for line in first_lines):
        return 0.35
    return 0.0


def anchor_terms_for_page(page: dict[str, Any], df: Counter[str], page_count: int, limit: int = 3) -> list[str]:
    text = str(page.get("text", ""))
    counts = Counter(content_tokens(text))
    scores: defaultdict[str, float] = defaultdict(float)
    for token, count in counts.items():
        doc_freq = max(1, df[token])
        idf = math.log((page_count + 1) / doc_freq)
        scores[token] += (1.0 + math.log(count + 1)) * (1.0 + idf)
        scores[token] += line_bonus(token, text)
    for code in code_like_tokens(text):
        scores[code] += 2.5
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    anchors: list[str] = []
    for token, _ in ranked:
        if token not in anchors:
            anchors.append(token)
        if len(anchors) >= limit:
            break
    return anchors


def expected_terms_for_answer(text: str, anchors: list[str]) -> list[str]:
    natural = [anchor for anchor in anchors if anchor.isalpha() and not looks_like_ocr_noise(anchor)]
    if len(natural) < 2:
        natural.extend(anchor for anchor in content_tokens(text) if anchor not in natural)
    lines = [normalize_for_eval(line) for line in str(text).splitlines() if normalize_text(line)]
    best_terms: list[str] = []
    for line in lines:
        present = [term for term in natural if term in line]
        if len(present) > len(best_terms):
            best_terms = present
    if len(best_terms) >= 2:
        return best_terms[:2]
    return natural[:2]


def build_anchor_cases(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    df = token_document_frequencies(pages)
    cases: list[dict[str, Any]] = []
    for page in pages:
        page_number = int(page.get("page") or 0)
        anchors = anchor_terms_for_page(page, df, len(pages), limit=3)
        expected_terms = expected_terms_for_answer(str(page.get("text", "")), anchors)
        if len(anchors) < 2 or len(expected_terms) < 2:
            continue
        cases.append(
            {
                "id": f"atkins_anchor_page_{page_number}",
                "answerable": True,
                "question": f"Which Atkins OCR page discusses {' '.join(anchors[:3])}?",
                "expected_doc_keys": ["atkins_physical_chemistry_scan"],
                "expected_page": page_number,
                "expected_terms": expected_terms,
                "anchor_terms": anchors,
                "page_preview": first_content_line(str(page.get("text", ""))),
            }
        )
    cases.append(
        {
            "id": "unsupported_anchor_unseen_personal_fact",
            "answerable": False,
            "question": "Which Atkins OCR page says Park Geon went to the gym today?",
            "expected_doc_keys": [],
            "expected_page": None,
            "expected_terms": [],
            "anchor_terms": [],
            "page_preview": "",
        }
    )
    return cases


def first_content_line(text: str) -> str:
    for line in str(text).splitlines():
        cleaned = normalize_text(line)
        if len(cleaned.split()) >= 3 and not re.fullmatch(r"\d+", cleaned):
            return cleaned[:140]
    return normalize_text(text)[:140]


def evaluate_suite(
    *,
    suite: str,
    retriever: GenericDocumentRetriever,
    cases: list[dict[str, Any]],
    top_k: int,
    unsupported_threshold: float,
) -> list[dict[str, Any]]:
    rows = evaluate_cases(
        mode=suite,
        retriever=retriever,
        cases=cases,
        top_k=top_k,
        unsupported_threshold=unsupported_threshold,
    )
    for row, case in zip(rows, cases, strict=False):
        row["anchor_terms"] = case.get("anchor_terms", [])
    return rows


def pass_summary(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    naive = summaries["naive_frequency_terms"]
    anchor = summaries["idf_anchor_terms"]
    checks = {
        "anchor_top_page_match_gt_naive": anchor["top_page_match_rate"] > naive["top_page_match_rate"],
        "anchor_answer_terms_gt_naive": anchor["answer_expected_terms_rate"] > naive["answer_expected_terms_rate"],
        "anchor_pass_rate_gt_naive": anchor["pass_rate"] > naive["pass_rate"],
        "anchor_unsupported_refusal_is_one": anchor["unsupported_refusal_rate"] == 1.0,
        "anchor_failed_ids_lt_naive": len(anchor["failed_ids"]) < len(naive["failed_ids"]),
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
        "## OCR Anchor Results",
        "",
        "| Suite | Rows | Top-page match | Answer terms | Unsupported refusal | Pass rate | Failed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"].values():
        lines.append(
            "| {mode} | {rows} | {top_page:.3f} | {terms:.3f} | {unsupported:.3f} | {pass_rate:.3f} | {failed} |".format(
                mode=summary["mode"],
                rows=summary["row_count"],
                top_page=summary["top_page_match_rate"],
                terms=summary["answer_expected_terms_rate"],
                unsupported=summary["unsupported_refusal_rate"],
                pass_rate=summary["pass_rate"],
                failed=len(summary["failed_ids"]),
            )
        )
    lines.extend(["", "## Failed Rows", ""])
    for summary in experiment["summaries"].values():
        lines.append(f"- `{summary['mode']}`: {summary['failed_ids']}")
    lines.extend(["", "## Anchor Samples", ""])
    for case in experiment["anchor_cases"][:10]:
        lines.append(
            f"- `{case['id']}` page={case.get('expected_page')} anchors={case.get('anchor_terms')} preview={case.get('page_preview')}"
        )
    lines.extend(["", "## Pass Checks", "", "| Check | Passed |", "| --- | ---: |"])
    for key, value in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v102 tests automatic OCR anchor induction on the fresh image-only Atkins PDF.",
            "- The bottleneck after v101 was not just OCR coverage; frequent/noisy OCR terms created ambiguous or weak page queries.",
            "- IDF-weighted anchors prefer terms that distinguish one OCR page from the rest, making the structured index more useful for small-model retrieval.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare naive OCR terms with IDF-based OCR anchors.")
    parser.add_argument("--atkins", default=str(DEFAULT_ATKINS))
    parser.add_argument("--v101-ocr-rows", default=str(DEFAULT_V101_OCR_ROWS))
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
    spec = atkins_spec(Path(args.atkins).expanduser())

    ocr_rows = read_jsonl(Path(args.v101_ocr_rows))
    pages = ocr_rows_to_pages(spec, ocr_rows)
    pages_by_number = {int(row["page"]): row for row in pages if row.get("page")}
    expanded_pages = [pages_by_number[page] for page in EXPANDED_PAGES if page in pages_by_number]
    chunks = ocr_page_chunks(expanded_pages, spec)
    retriever = GenericDocumentRetriever(chunks)

    naive_cases = build_naive_cases(expanded_pages)
    anchor_cases = build_anchor_cases(expanded_pages)
    rows = []
    rows.extend(
        evaluate_suite(
            suite="naive_frequency_terms",
            retriever=retriever,
            cases=naive_cases,
            top_k=args.top_k,
            unsupported_threshold=args.unsupported_threshold,
        )
    )
    rows.extend(
        evaluate_suite(
            suite="idf_anchor_terms",
            retriever=retriever,
            cases=anchor_cases,
            top_k=args.top_k,
            unsupported_threshold=args.unsupported_threshold,
        )
    )
    summaries = {
        "naive_frequency_terms": summarize_mode(rows, "naive_frequency_terms"),
        "idf_anchor_terms": summarize_mode(rows, "idf_anchor_terms"),
    }
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": time.perf_counter() - started,
        "atkins": str(Path(args.atkins).expanduser()),
        "parameters": {
            "source_ocr_rows": str(Path(args.v101_ocr_rows)),
            "expanded_pages": EXPANDED_PAGES,
            "top_k": args.top_k,
            "unsupported_threshold": args.unsupported_threshold,
        },
        "naive_cases": naive_cases,
        "anchor_cases": anchor_cases,
        "summaries": summaries,
        "pass_summary": pass_summary(summaries),
        "rows": rows,
    }
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", rows)
    write_jsonl(output_dir / "anchor_cases.jsonl", anchor_cases)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
