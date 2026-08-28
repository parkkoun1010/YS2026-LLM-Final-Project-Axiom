from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import fitz
from pypdf import PdfReader

from axiom.document_parse_benchmark_experiment import formula_normalization_hits, row_matches_chunk
from axiom.generation_experiment import section_matches
from axiom.ingest import clean_text, stable_doc_id
from axiom.io import read_jsonl, write_jsonl
from axiom.linear_structuring import (
    DEFAULT_SOLUTIONS,
    DEFAULT_TEXTBOOK,
    build_graph_relations,
    build_section_chunks,
    build_solution_exercise_chunks,
    filter_body_pages,
    source_role,
)


DEFAULT_EVAL_SPECS = (
    ("english_fresh", "axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl"),
    ("korean_mixed", "axiom/data/eval_sets/linear_algebra_v37_multilingual_retrieval_v0.jsonl"),
)


def parse_eval_specs(values: list[str]) -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Eval spec must be label=path: {value}")
        label, path = value.split("=", 1)
        specs.append((label, Path(path)))
    return specs


def load_eval_rows(eval_specs: list[tuple[str, Path]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, path in eval_specs:
        for row in read_jsonl(path):
            if bool(row.get("answerable", True)):
                copied = dict(row)
                copied["eval_dataset"] = label
                rows.append(copied)
    return rows


def page_row(path: Path, source_root: Path, page: int, text: str) -> dict[str, Any]:
    doc_id = stable_doc_id(path.relative_to(source_root.parent) if source_root.parent in path.parents else path)
    return {
        "doc_id": doc_id,
        "source_path": str(path),
        "title": path.stem,
        "page": page,
        "text": clean_text(text),
    }


def extract_pymupdf_pages(path: Path, source_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with fitz.open(path) as doc:
        for page_index, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))
            if text:
                rows.append(page_row(path, source_root, page_index, text))
    return rows


def extract_pypdf_pages(path: Path, source_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    reader = PdfReader(str(path))
    for page_index, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            rows.append(page_row(path, source_root, page_index, text))
    return rows


def extract_poppler_layout_pages(path: Path, source_root: Path) -> list[dict[str, Any]]:
    if shutil.which("pdftotext") is None:
        raise RuntimeError("pdftotext is not available on PATH")
    completed = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"],
        check=True,
        text=True,
        capture_output=True,
    )
    parts = completed.stdout.split("\f")
    rows: list[dict[str, Any]] = []
    for page_index, text in enumerate(parts, start=1):
        cleaned = clean_text(text)
        if cleaned:
            rows.append(page_row(path, source_root, page_index, cleaned))
    return rows


EXTRACTORS: dict[str, Callable[[Path, Path], list[dict[str, Any]]]] = {
    "pymupdf": extract_pymupdf_pages,
    "pypdf": extract_pypdf_pages,
    "poppler_layout": extract_poppler_layout_pages,
}


def split_pages_by_role(pages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    textbook = [row for row in pages if source_role(row) == "textbook"]
    solutions = [row for row in pages if source_role(row) == "solution_manual"]
    return textbook, solutions


def build_solution_style_chunks(
    pages: list[dict[str, Any]],
    *,
    max_section_words: int,
    overlap_words: int,
    inline_solution_headings: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    textbook_pages, solution_pages = split_pages_by_role(pages)
    chunks = build_section_chunks(textbook_pages, max_words=max_section_words, overlap_words=overlap_words)
    chunks.extend(build_solution_exercise_chunks(solution_pages, inline_section_headings=inline_solution_headings))
    return chunks, build_graph_relations(chunks)


def section_anchor_rate(rows: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> float:
    anchors = {
        (str(role), str(section))
        for row in rows
        for role in row.get("expected_source_roles", [])
        for section in row.get("expected_section_labels", [])
    }
    if not anchors:
        return 0.0
    hits = 0
    for role, section in anchors:
        if any(
            str(chunk.get("source_role")) == role
            and chunk.get("section_label") is not None
            and section_matches(str(chunk.get("section_label")), section)
            for chunk in chunks
        ):
            hits += 1
    return hits / len(anchors)


def exercise_anchor_rate(rows: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> float:
    anchors = {
        (str(section), str(exercise))
        for row in rows
        for section in row.get("expected_section_labels", [])
        for exercise in row.get("expected_exercise_labels", [])
    }
    if not anchors:
        return 0.0
    hits = 0
    for section, exercise in anchors:
        if any(
            str(chunk.get("source_role")) == "solution_manual"
            and chunk.get("section_label") is not None
            and section_matches(str(chunk.get("section_label")), section)
            and str(chunk.get("exercise_label")) == exercise
            for chunk in chunks
        ):
            hits += 1
    return hits / len(anchors)


def best_chunk_for_row(row: dict[str, Any], chunks: list[dict[str, Any]]) -> tuple[float, dict[str, Any] | None, dict[str, bool]]:
    best_score = float("-inf")
    best_chunk: dict[str, Any] | None = None
    best_matches: dict[str, bool] = {}
    for chunk in chunks:
        matches = row_matches_chunk(row, chunk)
        score = 0.0
        if matches["role"]:
            score += 2.0
        if matches["section"]:
            score += 4.0
        if matches["exercise"]:
            score += 5.0
        if matches["concept"]:
            score += 4.0
        if matches["keyword"]:
            score += 1.0
        if row.get("expected_source_roles") and str(chunk.get("source_role")) not in row.get("expected_source_roles", []):
            score -= 2.0
        if row.get("expected_section_labels") and chunk.get("section_label") is None:
            score -= 1.0
        if row.get("expected_exercise_labels") and chunk.get("exercise_label") is None:
            score -= 2.0
        if score > best_score:
            best_score = score
            best_chunk = chunk
            best_matches = matches
    return best_score, best_chunk, best_matches


def evaluate_adapter(
    *,
    adapter: str,
    pages: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    relations: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    extract_sec: float,
    build_sec: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    outputs: list[dict[str, Any]] = []
    for row in rows:
        score, best, matches = best_chunk_for_row(row, chunks)
        outputs.append(
            {
                "adapter": adapter,
                "eval_dataset": row["eval_dataset"],
                "id": row["id"],
                "intent": row.get("intent"),
                "best_score": score,
                "best_chunk_id": None if best is None else best.get("chunk_id"),
                "best_section": None if best is None else best.get("section_label"),
                "best_role": None if best is None else best.get("source_role"),
                "best_exercise": None if best is None else best.get("exercise_label"),
                "role_match": bool(matches.get("role", False)),
                "section_match": bool(matches.get("section", False)),
                "exercise_match": bool(matches.get("exercise", False)),
                "concept_match": bool(matches.get("concept", False)),
                "keyword_match": bool(matches.get("keyword", False)),
                "full_support": bool(best is not None and all(matches.values())),
            }
        )

    words = [len(str(chunk.get("text", "")).split()) for chunk in chunks]
    chars = [len(str(page.get("text", ""))) for page in pages]
    role_counts = Counter(source_role(row) for row in pages)
    section_labels = {
        (str(chunk.get("source_role")), str(chunk.get("section_label")))
        for chunk in chunks
        if chunk.get("section_label")
    }
    exercise_labels = {
        (str(chunk.get("section_label")), str(chunk.get("exercise_label")))
        for chunk in chunks
        if chunk.get("source_role") == "solution_manual" and chunk.get("exercise_label")
    }
    concept_counts = Counter(concept for chunk in chunks for concept in chunk.get("concepts", []))

    def rate(key: str, dataset: str | None = None) -> float:
        selected = [row for row in outputs if dataset is None or row["eval_dataset"] == dataset]
        return statistics.mean(float(row[key]) for row in selected) if selected else 0.0

    datasets = sorted({row["eval_dataset"] for row in rows})
    summary = {
        "adapter": adapter,
        "page_count": len(pages),
        "textbook_pages": role_counts.get("textbook", 0),
        "solution_pages": role_counts.get("solution_manual", 0),
        "avg_page_chars": statistics.mean(chars) if chars else 0.0,
        "chunk_count": len(chunks),
        "avg_words": statistics.mean(words) if words else 0.0,
        "section_count": len(section_labels),
        "solution_exercise_count": len(exercise_labels),
        "relation_count": len(relations),
        "concept_count": len(concept_counts),
        "top_concepts": concept_counts.most_common(12),
        "formula_normalization_hits": formula_normalization_hits(chunks),
        "section_anchor_rate": section_anchor_rate(rows, chunks),
        "exercise_anchor_rate": exercise_anchor_rate(rows, chunks),
        "full_support_rate": rate("full_support"),
        "role_match_rate": rate("role_match"),
        "section_match_rate": rate("section_match"),
        "exercise_match_rate": rate("exercise_match"),
        "concept_match_rate": rate("concept_match"),
        "keyword_match_rate": rate("keyword_match"),
        "extract_sec": extract_sec,
        "build_sec": build_sec,
        "datasets": {
            dataset: {
                "row_count": sum(1 for row in outputs if row["eval_dataset"] == dataset),
                "full_support_rate": rate("full_support", dataset),
                "section_match_rate": rate("section_match", dataset),
                "exercise_match_rate": rate("exercise_match", dataset),
                "concept_match_rate": rate("concept_match", dataset),
                "keyword_match_rate": rate("keyword_match", dataset),
            }
            for dataset in datasets
        },
    }
    return summary, outputs


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Textbook: `{experiment['textbook']}`",
        f"- Solutions: `{experiment['solutions']}`",
        f"- Solution heading mode: `{experiment['solution_heading_mode']}`",
        f"- Eval sets: `{', '.join(label + '=' + path for label, path in experiment['eval_sets'])}`",
        "",
        "## Summary",
        "",
        "| Adapter | Pages | Chunks | Sections | Exercises | Avg words | Extract sec | Section anchors | Exercise anchors | Full support | Concept | Keyword |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {adapter} | {page_count} | {chunk_count} | {section_count} | {solution_exercise_count} | "
            "{avg_words:.1f} | {extract_sec:.2f} | {section_anchor_rate:.3f} | {exercise_anchor_rate:.3f} | "
            "{full_support_rate:.3f} | {concept_match_rate:.3f} | {keyword_match_rate:.3f} |".format(**row)
        )

    datasets = [label for label, _ in experiment["eval_sets"]]
    lines.extend(["", "## Dataset Breakdown", ""])
    lines.append("| Adapter | " + " | ".join(f"{dataset} full" for dataset in datasets) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in datasets) + " |")
    for row in experiment["summaries"]:
        values = [row["datasets"].get(dataset, {}).get("full_support_rate", 0.0) for dataset in datasets]
        lines.append("| " + row["adapter"] + " | " + " | ".join(f"{value:.3f}" for value in values) + " |")

    lines.extend(["", "## Formula Signals", ""])
    for row in experiment["summaries"]:
        lines.append(f"- `{row['adapter']}`: {row['formula_normalization_hits']}")

    lines.extend(["", "## Failed Full-Support Rows", ""])
    for row in experiment["rows"]:
        if not row["full_support"]:
            lines.append(
                f"- `{row['adapter']}` `{row['eval_dataset']}` `{row['id']}` "
                f"role={row['role_match']} section={row['section_match']} exercise={row['exercise_match']} "
                f"concept={row['concept_match']} keyword={row['keyword_match']} best={row['best_chunk_id']}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark real local PDF parser adapters for LinearAXIOM structure induction.")
    parser.add_argument("--textbook", default=str(DEFAULT_TEXTBOOK))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS))
    parser.add_argument("--adapters", nargs="+", default=["pymupdf", "pypdf", "poppler_layout"])
    parser.add_argument(
        "--eval-set",
        action="append",
        default=[f"{label}={path}" for label, path in DEFAULT_EVAL_SPECS],
        help="Evaluation set in label=path form. May be repeated.",
    )
    parser.add_argument("--textbook-body-start-page", type=int, default=24)
    parser.add_argument("--solutions-body-start-page", type=int, default=9)
    parser.add_argument("--max-section-words", type=int, default=900)
    parser.add_argument("--overlap-words", type=int, default=40)
    parser.add_argument("--solution-heading-mode", choices=["strict", "inline"], default="strict")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v44_real_parser_adapter_benchmark")
    parser.add_argument("--experiment-id", default="linear_axiom_v44_real_parser_adapter_benchmark")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    textbook = Path(args.textbook).expanduser()
    solutions = Path(args.solutions).expanduser()
    source_root = textbook.parent
    rows = load_eval_rows(parse_eval_specs(args.eval_set))

    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for adapter in args.adapters:
        if adapter not in EXTRACTORS:
            raise ValueError(f"Unknown adapter: {adapter}. Available: {', '.join(EXTRACTORS)}")
        extractor = EXTRACTORS[adapter]
        started = time.perf_counter()
        try:
            raw_textbook = extractor(textbook, source_root)
            raw_solutions = extractor(solutions, source_root)
        except Exception as exc:
            failures.append({"adapter": adapter, "error": str(exc)})
            continue
        extract_sec = time.perf_counter() - started
        textbook_pages = filter_body_pages(raw_textbook, args.textbook_body_start_page)
        solution_pages = filter_body_pages(raw_solutions, args.solutions_body_start_page)
        build_started = time.perf_counter()
        chunks, relations = build_solution_style_chunks(
            textbook_pages + solution_pages,
            max_section_words=args.max_section_words,
            overlap_words=args.overlap_words,
            inline_solution_headings=args.solution_heading_mode == "inline",
        )
        build_sec = time.perf_counter() - build_started
        summary, adapter_rows = evaluate_adapter(
            adapter=adapter,
            pages=textbook_pages + solution_pages,
            chunks=chunks,
            relations=relations,
            rows=rows,
            extract_sec=extract_sec,
            build_sec=build_sec,
        )
        summaries.append(summary)
        all_rows.extend(adapter_rows)

    eval_specs = parse_eval_specs(args.eval_set)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "textbook": str(textbook),
        "solutions": str(solutions),
        "solution_heading_mode": args.solution_heading_mode,
        "eval_sets": [(label, str(path)) for label, path in eval_specs],
        "adapters": args.adapters,
        "failures": failures,
        "summaries": summaries,
        "rows": all_rows,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    print(markdown_summary(experiment))
    if failures:
        print("Adapter failures:", json.dumps(failures, ensure_ascii=False))


if __name__ == "__main__":
    main()
