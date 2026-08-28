from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.document_parse_benchmark_experiment import (
    formula_normalization_hits,
    row_matches_chunk,
    text_for_chunk,
)
from axiom.generation_experiment import section_matches
from axiom.io import read_jsonl, write_jsonl
from axiom.linear_structuring import (
    build_graph_relations,
    build_page_chunks,
    build_section_chunks,
    build_solution_exercise_chunks,
    source_role,
)


DEFAULT_EVAL_SPECS = (
    ("english_fresh", "axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl"),
    ("korean_mixed", "axiom/data/eval_sets/linear_algebra_v37_multilingual_retrieval_v0.jsonl"),
)

SECTION_START_RE = re.compile(r"^(?P<label>\d+(?:\.\d+){1,3})(?P<tail>\s+.*)?$")
EXERCISE_START_RE = re.compile(r"^(?P<label>\d+)\.\s*(?P<tail>.*)$")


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


def role_pages(pages: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    return [row for row in pages if source_role(row) == role]


def corrupt_section_label(label: str, level: str) -> str:
    if level == "heavy":
        return label.replace(".", " . ").replace("1", "l")
    return label.replace(".", " . ")


def corrupt_formula_text(text: str, level: str) -> str:
    corrupted = text
    replacements = (
        ("X^{-1}", "X -1"),
        ("X−1", "X -1"),
        ("R^T R", "R T R"),
        ("A^T A", "A T A"),
        ("A^T b", "A T b"),
        ("A^T(b", "A T(b"),
        ("det(rI - A)", "det(rl - A)"),
        ("det(rI − A)", "det(rl - A)"),
    )
    for source, target in replacements:
        corrupted = corrupted.replace(source, target)
    if level == "heavy":
        for source, target in (
            ("orthogonal", "orthogonaI"),
            ("orthonormal", "orthonormaI"),
            ("diagonal", "diagonaI"),
            ("spectral", "spectraI"),
            ("singular", "singu1ar"),
            ("Cholesky", "ChoIesky"),
        ):
            corrupted = re.sub(source, target, corrupted, flags=re.IGNORECASE)
    return corrupted


def inject_ocr_noise(text: str, role: str, level: str) -> str:
    noisy_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        section = SECTION_START_RE.match(stripped)
        if section and "." in section.group("label"):
            line = corrupt_section_label(section.group("label"), level) + (section.group("tail") or "")
        elif role == "solution_manual":
            exercise = EXERCISE_START_RE.match(stripped)
            if exercise:
                label = exercise.group("label")
                tail = exercise.group("tail")
                line = f"{label}) {tail}" if level == "light" else f"{label} ) {tail}"
        noisy_lines.append(corrupt_formula_text(line, level))
    return "\n".join(noisy_lines)


def normalize_ocr_text(text: str) -> str:
    normalized = text
    normalized = re.sub(
        r"(?m)^([0-9l]+)\s*\.\s*([0-9l]+)(?:\s*\.\s*([0-9l]+))?(?:\s*\.\s*([0-9l]+))?",
        lambda match: ".".join(
            part.replace("l", "1") for part in match.groups() if part is not None
        ),
        normalized,
    )
    normalized = re.sub(r"(?m)^(\d+)\s*\)\s*", r"\1. ", normalized)
    normalized = normalized.replace("X -1", "X^{-1}")
    normalized = normalized.replace("R T R", "R^T R")
    normalized = normalized.replace("A T A", "A^T A")
    normalized = normalized.replace("A T b", "A^T b")
    normalized = normalized.replace("A T(b", "A^T(b")
    normalized = normalized.replace("det(rl - A)", "det(rI - A)")
    normalized = normalized.replace("det(r1 - A)", "det(rI - A)")
    for source, target in (
        ("orthogonaI", "orthogonal"),
        ("orthonormaI", "orthonormal"),
        ("diagonaI", "diagonal"),
        ("spectraI", "spectral"),
        ("singu1ar", "singular"),
        ("ChoIesky", "Cholesky"),
    ):
        normalized = normalized.replace(source, target)
    return normalized


def transform_pages(pages: list[dict[str, Any]], variant: str) -> list[dict[str, Any]]:
    transformed: list[dict[str, Any]] = []
    for page in pages:
        row = dict(page)
        text = str(row.get("text", ""))
        role = source_role(row)
        if variant == "clean":
            row["text"] = text
        elif variant == "ocr_light_raw":
            row["text"] = inject_ocr_noise(text, role=role, level="light")
        elif variant == "ocr_light_normalized":
            row["text"] = normalize_ocr_text(inject_ocr_noise(text, role=role, level="light"))
        elif variant == "ocr_heavy_raw":
            row["text"] = inject_ocr_noise(text, role=role, level="heavy")
        elif variant == "ocr_heavy_normalized":
            row["text"] = normalize_ocr_text(inject_ocr_noise(text, role=role, level="heavy"))
        else:
            raise ValueError(f"Unknown parser variant: {variant}")
        transformed.append(row)
    return transformed


def build_rule_chunks(pages: list[dict[str, Any]], variant: str, max_section_words: int, overlap_words: int) -> list[dict[str, Any]]:
    transformed = transform_pages(pages, variant)
    textbook_pages = role_pages(transformed, "textbook")
    solution_pages = role_pages(transformed, "solution_manual")
    chunks = build_section_chunks(textbook_pages, max_words=max_section_words, overlap_words=overlap_words)
    chunks.extend(build_solution_exercise_chunks(solution_pages))
    return chunks


def load_variant_chunks(
    processed_root: Path,
    variant: str,
    max_section_words: int,
    overlap_words: int,
) -> list[dict[str, Any]]:
    page_dir = processed_root / "linear_algebra_page_v0"
    if variant == "page_baseline":
        return build_page_chunks(read_jsonl(page_dir / "pages.jsonl"))
    if variant == "production_graph_section":
        path = processed_root / "linear_algebra_graph_section_v0" / "chunks.jsonl"
        return read_jsonl(path)
    pages = read_jsonl(page_dir / "pages.jsonl")
    return build_rule_chunks(
        pages,
        variant=variant,
        max_section_words=max_section_words,
        overlap_words=overlap_words,
    )


def chunk_words(chunks: list[dict[str, Any]]) -> list[int]:
    return [len(str(chunk.get("text", "")).split()) for chunk in chunks]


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


def evaluate_variant(
    variant: str,
    chunks: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    outputs: list[dict[str, Any]] = []
    for row in rows:
        score, best, matches = best_chunk_for_row(row, chunks)
        full_support = bool(best is not None and all(matches.values()))
        outputs.append(
            {
                "variant": variant,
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
                "full_support": full_support,
            }
        )

    words = chunk_words(chunks)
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
    relation_count = len(build_graph_relations(chunks))

    def rate(key: str, dataset: str | None = None) -> float:
        selected = [row for row in outputs if dataset is None or row["eval_dataset"] == dataset]
        return statistics.mean(float(row[key]) for row in selected) if selected else 0.0

    datasets = sorted({row["eval_dataset"] for row in rows})
    summary: dict[str, Any] = {
        "variant": variant,
        "chunk_count": len(chunks),
        "avg_words": statistics.mean(words) if words else 0.0,
        "section_count": len(section_labels),
        "solution_exercise_count": len(exercise_labels),
        "relation_count": relation_count,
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
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Eval sets: `{', '.join(label + '=' + path for label, path in experiment['eval_sets'])}`",
        "",
        "## Structural Summary",
        "",
        "| Variant | Chunks | Sections | Exercises | Relations | Avg words | Section anchors | Exercise anchors | Full support | Concept | Keyword |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {variant} | {chunk_count} | {section_count} | {solution_exercise_count} | {relation_count} | "
            "{avg_words:.1f} | {section_anchor_rate:.3f} | {exercise_anchor_rate:.3f} | "
            "{full_support_rate:.3f} | {concept_match_rate:.3f} | {keyword_match_rate:.3f} |".format(**row)
        )

    lines.extend(["", "## Dataset Breakdown", ""])
    datasets = [label for label, _ in experiment["eval_sets"]]
    lines.append("| Variant | " + " | ".join(f"{dataset} full" for dataset in datasets) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in datasets) + " |")
    for row in experiment["summaries"]:
        values = [row["datasets"].get(dataset, {}).get("full_support_rate", 0.0) for dataset in datasets]
        lines.append("| " + row["variant"] + " | " + " | ".join(f"{value:.3f}" for value in values) + " |")

    lines.extend(["", "## Formula/OCR Signals", ""])
    for row in experiment["summaries"]:
        lines.append(f"- `{row['variant']}` formula normalization hits: {row['formula_normalization_hits']}")

    lines.extend(["", "## Failed Full-Support Rows", ""])
    for row in experiment["rows"]:
        if not row["full_support"]:
            lines.append(
                f"- `{row['variant']}` `{row['eval_dataset']}` `{row['id']}` "
                f"role={row['role_match']} section={row['section_match']} exercise={row['exercise_match']} "
                f"concept={row['concept_match']} keyword={row['keyword_match']} best={row['best_chunk_id']}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark parser/OCR structure sensitivity before RAG evidence selection."
    )
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument(
        "--eval-set",
        action="append",
        default=[f"{label}={path}" for label, path in DEFAULT_EVAL_SPECS],
        help="Evaluation set in label=path form. May be repeated.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=[
            "page_baseline",
            "clean",
            "production_graph_section",
            "ocr_light_raw",
            "ocr_light_normalized",
            "ocr_heavy_raw",
            "ocr_heavy_normalized",
        ],
    )
    parser.add_argument("--max-section-words", type=int, default=900)
    parser.add_argument("--overlap-words", type=int, default=40)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v42_parser_ocr_structure_benchmark")
    parser.add_argument("--experiment-id", default="linear_axiom_v42_parser_ocr_structure_benchmark")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eval_specs = parse_eval_specs(args.eval_set)
    rows = load_eval_rows(eval_specs)

    summaries: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    for variant in args.variants:
        chunks = load_variant_chunks(
            Path(args.processed_root),
            variant=variant,
            max_section_words=args.max_section_words,
            overlap_words=args.overlap_words,
        )
        summary, variant_rows = evaluate_variant(variant, chunks, rows)
        summaries.append(summary)
        all_rows.extend(variant_rows)

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "processed_root": args.processed_root,
        "eval_sets": [(label, str(path)) for label, path in eval_specs],
        "variants": args.variants,
        "summaries": summaries,
        "rows": all_rows,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
