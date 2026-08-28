from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.auto_registry_experiment import build_auto_registry, load_corpus_chunks
from axiom.io import read_jsonl, write_jsonl
from axiom.linear_structuring import (
    DEFAULT_SOLUTIONS,
    DEFAULT_TEXTBOOK,
    build_graph_relations,
    filter_body_pages,
    source_role,
)
from axiom.metadata_ablation_experiment import evidence_package_verdict, localized_registry_query_metadata
from axiom.parser_assisted_registry_experiment import (
    build_phrase_registry,
    build_seeded_parser_registry,
    runtime_metadata_for_mode,
)
from axiom.real_parser_adapter_benchmark_experiment import EXTRACTORS, build_solution_style_chunks
from axiom.targeted_broad_retry_experiment import load_chunk_cache, select_targeted_evidence


DEFAULT_DATASET_SPECS = (
    (
        "english_fresh",
        "axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl",
        "axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_unsupported_v0.jsonl",
    ),
    (
        "korean_mixed",
        "axiom/data/eval_sets/linear_algebra_v37_multilingual_retrieval_v0.jsonl",
        "axiom/data/eval_sets/linear_algebra_v37_multilingual_unsupported_v0.jsonl",
    ),
)


def parse_dataset_specs(values: list[str]) -> list[tuple[str, Path, Path]]:
    specs: list[tuple[str, Path, Path]] = []
    for value in values:
        if "=" not in value or "," not in value:
            raise ValueError(f"Dataset spec must be label=answerable.jsonl,unsupported.jsonl: {value}")
        label, paths = value.split("=", 1)
        answerable, unsupported = paths.split(",", 1)
        specs.append((label, Path(answerable), Path(unsupported)))
    return specs


def load_eval_rows(specs: list[tuple[str, Path, Path]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, answerable_path, unsupported_path in specs:
        for path in (answerable_path, unsupported_path):
            for row in read_jsonl(path):
                copied = dict(row)
                copied["eval_dataset"] = label
                rows.append(copied)
    return rows


def write_condition_processed_root(
    *,
    processed_root: Path,
    chunks: list[dict[str, Any]],
    relations: list[dict[str, Any]],
    pages: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> None:
    section_dir = processed_root / "linear_algebra_section_v0"
    solution_dir = processed_root / "linear_algebra_solution_v0"
    section_dir.mkdir(parents=True, exist_ok=True)
    solution_dir.mkdir(parents=True, exist_ok=True)
    textbook_chunks = [
        chunk
        for chunk in chunks
        if str(chunk.get("source_role")) == "textbook" and str(chunk.get("structure")) == "section"
    ]
    write_jsonl(section_dir / "chunks.jsonl", textbook_chunks)
    write_jsonl(solution_dir / "chunks.jsonl", chunks)
    write_jsonl(solution_dir / "relations.jsonl", relations)
    write_jsonl(solution_dir / "pages.jsonl", pages)
    write_jsonl(
        solution_dir / "manifest.jsonl",
        [
            {
                **metadata,
                "page_count": len(pages),
                "chunk_count": len(chunks),
                "section_chunk_count": len(textbook_chunks),
                "relation_count": len(relations),
            }
        ],
    )


def runtime_metadata(
    row: dict[str, Any],
    *,
    mode: str,
    naive_registry: dict[str, dict[str, Any]],
    phrase_registry: dict[str, dict[str, Any]],
    seeded_registry: dict[str, dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    if mode == "localized_registry_query":
        return localized_registry_query_metadata(row)
    return runtime_metadata_for_mode(
        row,
        mode=mode,
        naive_registry=naive_registry,
        phrase_registry=phrase_registry,
        seeded_registry=seeded_registry,
        threshold=threshold,
    )


def evaluate_condition(
    *,
    adapter: str,
    heading_mode: str,
    rows: list[dict[str, Any]],
    processed_root: Path,
    modes: list[str],
    threshold: float,
    selected_k: int,
    chunk_count: int,
    section_count: int,
    exercise_count: int,
    extract_sec: float,
    build_sec: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    corpus_chunks = load_corpus_chunks(processed_root)
    parser_chunks = read_jsonl(processed_root / "linear_algebra_solution_v0" / "chunks.jsonl")
    naive_registry = build_auto_registry(corpus_chunks)
    phrase_registry = build_phrase_registry(parser_chunks)
    seeded_registry = build_seeded_parser_registry(parser_chunks)
    chunk_cache = load_chunk_cache(processed_root)

    outputs: list[dict[str, Any]] = []
    for mode in modes:
        for row in rows:
            runtime = runtime_metadata(
                row,
                mode=mode,
                naive_registry=naive_registry,
                phrase_registry=phrase_registry,
                seeded_registry=seeded_registry,
                threshold=threshold,
            )
            runtime["evidence"] = []
            runtime["selected_evidence"] = []
            evidence = select_targeted_evidence(
                runtime,
                selected_k=selected_k,
                processed_root=processed_root,
                chunk_cache=chunk_cache,
            )
            supported, missing = evidence_package_verdict(row, evidence)
            answerable = bool(row.get("answerable", True))
            outputs.append(
                {
                    "adapter": adapter,
                    "heading_mode": heading_mode,
                    "mode": mode,
                    "eval_dataset": row["eval_dataset"],
                    "id": row["id"],
                    "intent": row.get("intent") if answerable else "unsupported",
                    "answerable": answerable,
                    "runtime_concepts": runtime.get("expected_concepts", []),
                    "runtime_sections": runtime.get("expected_section_labels", []),
                    "runtime_roles": runtime.get("expected_source_roles", []),
                    "runtime_exercises": runtime.get("expected_exercise_labels", []),
                    "selected_chunk_ids": [item.get("chunk_id") for item in evidence],
                    "selected_sections": [item.get("section_label") for item in evidence],
                    "selected_roles": [item.get("source_role") for item in evidence],
                    "selection_reasons": [item.get("selection_reason") for item in evidence],
                    "evidence_package_supported": supported,
                    "evidence_package_missing": missing,
                }
            )

    summaries: list[dict[str, Any]] = []
    for mode in modes:
        selected = [row for row in outputs if row["mode"] == mode]
        answerable_rows = [row for row in selected if row["answerable"]]
        unsupported_rows = [row for row in selected if not row["answerable"]]
        supported_rows = [row for row in answerable_rows if row["evidence_package_supported"]]
        unsupported_empty = [row for row in unsupported_rows if not row["selected_chunk_ids"]]
        concept_covered = [row for row in answerable_rows if row["runtime_concepts"]]
        missing_counter = Counter(
            reason
            for row in answerable_rows
            if not row["evidence_package_supported"]
            for reason in row["evidence_package_missing"]
        )
        datasets = sorted({str(row["eval_dataset"]) for row in selected})
        summaries.append(
            {
                "adapter": adapter,
                "heading_mode": heading_mode,
                "mode": mode,
                "row_count": len(selected),
                "answerable_count": len(answerable_rows),
                "chunk_count": chunk_count,
                "section_count": section_count,
                "solution_exercise_count": exercise_count,
                "naive_registry_concepts": len(naive_registry),
                "phrase_registry_concepts": len(phrase_registry),
                "seeded_registry_concepts": len(seeded_registry),
                "runtime_concept_coverage": len(concept_covered) / len(answerable_rows) if answerable_rows else 0.0,
                "evidence_package_supported_rate": len(supported_rows) / len(answerable_rows) if answerable_rows else 0.0,
                "unsupported_empty_selection_rate": (
                    len(unsupported_empty) / len(unsupported_rows) if unsupported_rows else 0.0
                ),
                "avg_selected": statistics.mean(len(row["selected_chunk_ids"]) for row in selected) if selected else 0.0,
                "extract_sec": extract_sec,
                "build_sec": build_sec,
                "missing_reasons": dict(missing_counter),
                "failed_answerable_ids": [
                    str(row["id"]) for row in answerable_rows if not row["evidence_package_supported"]
                ],
                "datasets": {
                    dataset: {
                        "answerable_count": sum(
                            1 for row in answerable_rows if row["eval_dataset"] == dataset
                        ),
                        "evidence_package_supported_rate": (
                            statistics.mean(
                                float(row["evidence_package_supported"])
                                for row in answerable_rows
                                if row["eval_dataset"] == dataset
                            )
                            if any(row["eval_dataset"] == dataset for row in answerable_rows)
                            else 0.0
                        ),
                        "runtime_concept_coverage": (
                            statistics.mean(
                                float(bool(row["runtime_concepts"]))
                                for row in answerable_rows
                                if row["eval_dataset"] == dataset
                            )
                            if any(row["eval_dataset"] == dataset for row in answerable_rows)
                            else 0.0
                        ),
                    }
                    for dataset in datasets
                },
            }
        )
    return summaries, outputs


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Dataset specs: `{'; '.join(label + '=' + str(a) + ',' + str(u) for label, a, u in experiment['dataset_specs'])}`",
        f"- Adapters: `{', '.join(experiment['adapters'])}`",
        f"- Heading modes: `{', '.join(experiment['heading_modes'])}`",
        f"- Registry modes: `{', '.join(experiment['modes'])}`",
        "",
        "## Summary",
        "",
        "| Adapter | Heading | Mode | Exercises | Runtime concept | Evidence support | EN support | KO support | Unsupported empty |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["summaries"]:
        english = row["datasets"].get("english_fresh", {}).get("evidence_package_supported_rate", 0.0)
        korean = row["datasets"].get("korean_mixed", {}).get("evidence_package_supported_rate", 0.0)
        lines.append(
            "| {adapter} | {heading_mode} | {mode} | {solution_exercise_count} | "
            "{runtime_concept_coverage:.3f} | {evidence_package_supported_rate:.3f} | "
            f"{english:.3f} | {korean:.3f} | "
            "{unsupported_empty_selection_rate:.3f} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Main Failure Modes",
            "",
        ]
    )
    for row in experiment["summaries"]:
        if row["missing_reasons"]:
            lines.append(
                f"- `{row['adapter']}` `{row['heading_mode']}` `{row['mode']}`: "
                f"{row['missing_reasons']} failed={row['failed_answerable_ids'][:10]}"
            )
    lines.extend(["", "## Notes", ""])
    lines.append(
        "- `strict` preserves the pre-v45 parser behavior; `inline` enables parser-robust solution heading recovery."
    )
    lines.append(
        "- `localized_registry_query` is the audited bilingual alias upper bound; parser-induced modes test how much can be recovered from parsed corpus structure."
    )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stress parser-assisted registry induction under real PDF parser outputs.")
    parser.add_argument("--textbook", default=str(DEFAULT_TEXTBOOK))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS))
    parser.add_argument("--adapters", nargs="+", default=["pymupdf", "pypdf", "poppler_layout"])
    parser.add_argument("--heading-modes", nargs="+", default=["strict", "inline"], choices=["strict", "inline"])
    parser.add_argument(
        "--dataset",
        action="append",
        default=[f"{label}={answerable},{unsupported}" for label, answerable, unsupported in DEFAULT_DATASET_SPECS],
        help="Dataset in label=answerable.jsonl,unsupported.jsonl form. May be repeated.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=[
            "blind",
            "naive_auto_registry",
            "parser_phrase_registry",
            "seeded_parser_induced",
            "seeded_parser_validated",
            "localized_registry_query",
        ],
    )
    parser.add_argument("--textbook-body-start-page", type=int, default=24)
    parser.add_argument("--solutions-body-start-page", type=int, default=9)
    parser.add_argument("--max-section-words", type=int, default=900)
    parser.add_argument("--overlap-words", type=int, default=40)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v46_real_parser_registry_stress")
    parser.add_argument("--experiment-id", default="linear_axiom_v46_real_parser_registry_stress")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    textbook = Path(args.textbook).expanduser()
    solutions = Path(args.solutions).expanduser()
    source_root = textbook.parent
    output_dir = Path(args.output_dir)
    rows = load_eval_rows(parse_dataset_specs(args.dataset))

    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for adapter in args.adapters:
        if adapter not in EXTRACTORS:
            raise ValueError(f"Unknown adapter: {adapter}. Available: {', '.join(EXTRACTORS)}")
        extractor = EXTRACTORS[adapter]
        extract_started = time.perf_counter()
        try:
            raw_textbook = extractor(textbook, source_root)
            raw_solutions = extractor(solutions, source_root)
        except Exception as exc:
            failures.append({"adapter": adapter, "error": str(exc)})
            continue
        extract_sec = time.perf_counter() - extract_started
        textbook_pages = filter_body_pages(raw_textbook, args.textbook_body_start_page)
        solution_pages = filter_body_pages(raw_solutions, args.solutions_body_start_page)
        pages = textbook_pages + solution_pages

        for heading_mode in args.heading_modes:
            build_started = time.perf_counter()
            chunks, relations = build_solution_style_chunks(
                pages,
                max_section_words=args.max_section_words,
                overlap_words=args.overlap_words,
                inline_solution_headings=heading_mode == "inline",
            )
            build_sec = time.perf_counter() - build_started
            section_count = len(
                {
                    (str(chunk.get("source_role")), str(chunk.get("section_label")))
                    for chunk in chunks
                    if chunk.get("section_label")
                }
            )
            exercise_count = len(
                {
                    (str(chunk.get("section_label")), str(chunk.get("exercise_label")))
                    for chunk in chunks
                    if str(chunk.get("source_role")) == "solution_manual" and chunk.get("exercise_label")
                }
            )
            condition_root = output_dir / "processed" / f"{adapter}_{heading_mode}"
            write_condition_processed_root(
                processed_root=condition_root,
                chunks=chunks,
                relations=relations,
                pages=pages,
                metadata={
                    "adapter": adapter,
                    "heading_mode": heading_mode,
                    "textbook": str(textbook),
                    "solutions": str(solutions),
                    "textbook_pages": sum(1 for row in pages if source_role(row) == "textbook"),
                    "solution_pages": sum(1 for row in pages if source_role(row) == "solution_manual"),
                },
            )
            condition_summaries, condition_rows = evaluate_condition(
                adapter=adapter,
                heading_mode=heading_mode,
                rows=rows,
                processed_root=condition_root,
                modes=args.modes,
                threshold=args.threshold,
                selected_k=args.selected_k,
                chunk_count=len(chunks),
                section_count=section_count,
                exercise_count=exercise_count,
                extract_sec=extract_sec,
                build_sec=build_sec,
            )
            summaries.extend(condition_summaries)
            all_rows.extend(condition_rows)

    dataset_specs = parse_dataset_specs(args.dataset)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "textbook": str(textbook),
        "solutions": str(solutions),
        "dataset_specs": [(label, str(answerable), str(unsupported)) for label, answerable, unsupported in dataset_specs],
        "adapters": args.adapters,
        "heading_modes": args.heading_modes,
        "modes": args.modes,
        "threshold": args.threshold,
        "selected_k": args.selected_k,
        "failures": failures,
        "summaries": summaries,
        "rows": all_rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    print(markdown_summary(experiment))
    if failures:
        print("Adapter failures:", json.dumps(failures, ensure_ascii=False))


if __name__ == "__main__":
    main()
