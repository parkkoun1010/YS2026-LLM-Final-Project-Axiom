from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import section_matches
from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import evidence_package_verdict, registry_query_metadata, strip_expected_metadata
from axiom.targeted_broad_retry_experiment import (
    load_chunk_cache,
    select_targeted_evidence,
)


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "by",
    "can",
    "for",
    "from",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "what",
    "when",
    "which",
    "with",
}


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9+-]+", " ", text.lower()).split())


def terms(text: str) -> set[str]:
    return {item for item in normalize(text).split() if len(item) > 2 and item not in STOPWORDS}


def load_rows(eval_set: Path, unsupported_eval_set: Path) -> list[dict[str, Any]]:
    return read_jsonl(eval_set) + read_jsonl(unsupported_eval_set)


def load_corpus_chunks(processed_root: Path) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for name in ("linear_algebra_section_v0", "linear_algebra_solution_v0"):
        path = processed_root / name / "chunks.jsonl"
        if path.exists():
            chunks.extend(read_jsonl(path))
    return chunks


def build_auto_registry(chunks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    concept_sections: dict[str, Counter[str]] = defaultdict(Counter)
    concept_roles: dict[str, Counter[str]] = defaultdict(Counter)
    concept_terms: dict[str, Counter[str]] = defaultdict(Counter)
    for chunk in chunks:
        text_terms = terms(f"{chunk.get('section_title', '')} {chunk.get('text', '')}")
        for concept in chunk.get("concepts", []):
            concept_text = str(concept).lower()
            section = str(chunk.get("section_label") or "")
            role = str(chunk.get("source_role") or "")
            if section:
                concept_sections[concept_text][section] += 1
            if role:
                concept_roles[concept_text][role] += 1
            concept_terms[concept_text].update(text_terms)

    registry: dict[str, dict[str, Any]] = {}
    for concept, section_counts in concept_sections.items():
        registry[concept] = {
            "sections": [section for section, _ in section_counts.most_common(3)],
            "roles": [role for role, _ in concept_roles[concept].most_common(2)] or ["textbook"],
            "terms": [term for term, _ in concept_terms[concept].most_common(25)],
        }
    return registry


def concept_score(question_terms: set[str], concept: str, entry: dict[str, Any]) -> float:
    concept_terms = terms(concept)
    entry_terms = set(str(item) for item in entry.get("terms", []))
    overlap = len(question_terms & (concept_terms | entry_terms))
    if not overlap:
        return 0.0
    denominator = math.sqrt(max(len(question_terms), 1) * max(len(concept_terms | entry_terms), 1))
    name_bonus = 2.0 if concept_terms and concept_terms <= question_terms else 0.0
    return overlap / denominator + name_bonus


def auto_registry_metadata(row: dict[str, Any], registry: dict[str, dict[str, Any]], threshold: float) -> dict[str, Any]:
    runtime = strip_expected_metadata(row)
    explicit_section = None
    match = re.search(r"section\s+(\d+(?:\.\d+)*)", str(row.get("question", "")), flags=re.I)
    if match:
        explicit_section = match.group(1)

    q_terms = terms(str(row.get("question", "")))
    scored = sorted(
        ((concept_score(q_terms, concept, entry), concept, entry) for concept, entry in registry.items()),
        reverse=True,
    )
    selected = [(score, concept, entry) for score, concept, entry in scored[:3] if score >= threshold]
    if selected:
        concepts = [concept for _, concept, _ in selected]
        sections: list[str] = []
        roles: list[str] = []
        keywords: list[str] = []
        for _, concept, entry in selected:
            sections.extend(str(item) for item in entry.get("sections", []))
            roles.extend(str(item) for item in entry.get("roles", []))
            keywords.append(concept)
        if explicit_section:
            sections.insert(0, explicit_section)
        runtime["expected_concepts"] = list(dict.fromkeys(concepts))
        runtime["expected_section_labels"] = list(dict.fromkeys(sections))
        runtime["expected_source_roles"] = ["solution_manual"] if re.search(r"exercise\s+\d+", str(row.get("question", "")), re.I) else list(dict.fromkeys(roles or ["textbook"]))
        runtime["expected_keywords"] = list(dict.fromkeys(keywords))
    elif explicit_section:
        runtime["expected_section_labels"] = [explicit_section]
    exercise = re.search(r"exercise\s+(\d+)", str(row.get("question", "")), flags=re.I)
    if exercise:
        runtime["expected_exercise_labels"] = [exercise.group(1)]
        runtime["expected_source_roles"] = ["solution_manual"]
    return runtime


def evaluate_mode(
    *,
    mode: str,
    rows: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    threshold: float,
    processed_root: Path,
    selected_k: int,
) -> list[dict[str, Any]]:
    chunk_cache = load_chunk_cache(processed_root)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        if mode == "manual_registry_query":
            runtime = registry_query_metadata(row)
        elif mode == "auto_registry":
            runtime = auto_registry_metadata(row, registry, threshold)
        elif mode == "blind":
            runtime = strip_expected_metadata(row)
        else:
            raise ValueError(f"Unknown mode: {mode}")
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
                "mode": mode,
                "id": row["id"],
                "intent": row.get("intent") if answerable else "unsupported",
                "answerable": answerable,
                "runtime_concepts": runtime.get("expected_concepts", []),
                "runtime_sections": runtime.get("expected_section_labels", []),
                "runtime_roles": runtime.get("expected_source_roles", []),
                "selected_chunk_ids": [item.get("chunk_id") for item in evidence],
                "selected_sections": [item.get("section_label") for item in evidence],
                "selected_roles": [item.get("source_role") for item in evidence],
                "evidence_package_supported": supported,
                "evidence_package_missing": missing,
            }
        )
    return outputs


def summarize(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    selected = [row for row in rows if row["mode"] == mode]
    answerable = [row for row in selected if row["answerable"]]
    unsupported = [row for row in selected if not row["answerable"]]
    supported = [row for row in answerable if row["evidence_package_supported"]]
    unsupported_empty = [row for row in unsupported if not row["selected_chunk_ids"]]
    coverage = [row for row in answerable if row["runtime_concepts"]]
    return {
        "mode": mode,
        "row_count": len(selected),
        "answerable_count": len(answerable),
        "runtime_concept_coverage": len(coverage) / len(answerable) if answerable else 0.0,
        "evidence_package_supported_rate": len(supported) / len(answerable) if answerable else 0.0,
        "unsupported_empty_selection_rate": len(unsupported_empty) / len(unsupported) if unsupported else 0.0,
        "avg_selected": statistics.mean(len(row["selected_chunk_ids"]) for row in selected) if selected else 0.0,
        "failed_answerable_ids": [str(row["id"]) for row in answerable if not row["evidence_package_supported"]],
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Registry concepts: `{experiment['registry_concept_count']}`",
        f"- Threshold: `{experiment['threshold']}`",
        "",
        "## Summary",
        "",
        "| Mode | Rows | Answerable | Runtime concept coverage | Evidence support | Unsupported empty selection | Avg selected |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {mode} | {row_count} | {answerable_count} | {runtime_concept_coverage:.3f} | "
            "{evidence_package_supported_rate:.3f} | {unsupported_empty_selection_rate:.3f} | {avg_selected:.2f} |".format(**row)
        )
    lines.extend(["", "## Failed Answerable Rows", ""])
    for row in experiment["rows"]:
        if row["answerable"] and not row["evidence_package_supported"]:
            lines.append(
                f"- `{row['mode']}` `{row['id']}` runtime={row['runtime_concepts']} "
                f"sections={row['runtime_sections']} missing={row['evidence_package_missing']}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare corpus-induced auto registry with manual query registry.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl")
    parser.add_argument("--unsupported-eval-set", default="axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_unsupported_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v36_auto_registry_benchmark")
    parser.add_argument("--experiment-id", default="linear_axiom_v36_auto_registry_benchmark")
    parser.add_argument("--modes", nargs="+", default=["blind", "auto_registry", "manual_registry_query"])
    parser.add_argument("--threshold", type=float, default=0.22)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    rows = load_rows(Path(args.eval_set), Path(args.unsupported_eval_set))
    registry = build_auto_registry(load_corpus_chunks(processed_root))
    all_rows: list[dict[str, Any]] = []
    for mode in args.modes:
        all_rows.extend(
            evaluate_mode(
                mode=mode,
                rows=rows,
                registry=registry,
                threshold=args.threshold,
                processed_root=processed_root,
                selected_k=args.selected_k,
            )
        )
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "unsupported_eval_set": args.unsupported_eval_set,
        "threshold": args.threshold,
        "registry_concept_count": len(registry),
        "summaries": [summarize(all_rows, mode) for mode in args.modes],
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
