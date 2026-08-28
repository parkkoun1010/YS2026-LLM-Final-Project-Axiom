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

from axiom.auto_registry_experiment import (
    auto_registry_metadata,
    build_auto_registry,
    load_corpus_chunks,
    load_rows,
)
from axiom.generation_experiment import section_matches
from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import (
    REGISTRY_QUERY_HINTS,
    evidence_package_verdict,
    query_metadata_from_hints,
    registry_query_metadata,
    strip_expected_metadata,
)
from axiom.routed_retrieval_experiment import extract_section_exercise
from axiom.targeted_broad_retry_experiment import (
    evidence_satisfies_concept,
    evidence_text,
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
    "do",
    "does",
    "for",
    "from",
    "given",
    "how",
    "if",
    "in",
    "into",
    "is",
    "it",
    "let",
    "of",
    "on",
    "or",
    "that",
    "the",
    "then",
    "to",
    "use",
    "using",
    "we",
    "what",
    "when",
    "where",
    "which",
    "who",
    "whose",
    "why",
    "with",
}

PHRASE_CANDIDATE_RE = re.compile(
    r"\b(?:normal equations?|characteristic polynomial|minimal polynomial|spectral theorem|"
    r"singular value decomposition|svd|qr factorization|cholesky factorization|gram[- ]schmidt|"
    r"orthogonal complements?|linear independence|linear combination|determinant(?: function)?|"
    r"eigenvalues?|eigenvectors?|subspaces?|kernel|range|projection|diagonalization|diagonalizable)\b",
    flags=re.I,
)


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9+^-]+", " ", text.lower()).split())


def formula_normalize(text: str) -> str:
    return normalize(text).replace(" ", "").replace("−", "-")


def terms(text: str) -> set[str]:
    return {term for term in normalize(text).split() if len(term) > 1 and term not in STOPWORDS}


def text_has(text: str, phrase: str) -> bool:
    phrase_norm = normalize(phrase)
    phrase_formula = formula_normalize(phrase)
    return (phrase_norm and phrase_norm in normalize(text)) or (
        len(phrase_formula) > 3 and phrase_formula in formula_normalize(text)
    )


def canonical_phrase(phrase: str) -> str:
    value = normalize(phrase)
    replacements = {
        "svd": "singular value decomposition",
        "eigenvalues": "eigenvalue",
        "eigenvectors": "eigenvector",
        "subspaces": "subspace",
        "orthogonal complements": "orthogonal complement",
        "normal equation": "normal equations",
        "determinant function": "determinant",
        "diagonalizable": "diagonalization",
        "gram schmidt": "gram-schmidt",
    }
    return replacements.get(value, value)


def title_candidates(title: str) -> list[str]:
    title_norm = normalize(title)
    if not title_norm:
        return []
    title_norm = re.sub(r"^(the|a|an) ", "", title_norm)
    title_norm = re.sub(r"^appendix ", "", title_norm)
    candidates = [title_norm]
    if " for " in title_norm:
        candidates.append(title_norm.split(" for ", 1)[0])
    if title_norm.endswith(" function"):
        candidates.append(title_norm.removesuffix(" function"))
    if title_norm.endswith(" complements"):
        candidates.append(title_norm.removesuffix("s"))
    return [item for item in dict.fromkeys(candidates) if len(item) > 2 and not item.startswith(("chapter", "exercises"))]


def build_phrase_registry(chunks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    registry: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        chunk_text = evidence_text(chunk)
        chunk_concepts = {canonical_phrase(str(item)) for item in chunk.get("concepts", [])}
        chunk_concepts.update(canonical_phrase(item) for item in title_candidates(str(chunk.get("section_title", ""))))
        chunk_concepts.update(canonical_phrase(match.group(0)) for match in PHRASE_CANDIDATE_RE.finditer(chunk_text))
        for concept in chunk_concepts:
            if not concept:
                continue
            entry = registry.setdefault(
                concept,
                {
                    "sections": Counter(),
                    "roles": Counter(),
                    "terms": Counter(),
                    "aliases": Counter(),
                },
            )
            section = str(chunk.get("section_label") or "")
            role = str(chunk.get("source_role") or "")
            weight = 1.0
            section_title = normalize(str(chunk.get("section_title", "")))
            body = normalize(str(chunk.get("text", ""))[:1800])
            if concept in section_title:
                weight += 12.0
            if concept in body:
                weight += 4.0
            if role == "textbook":
                weight += 1.0
            if section:
                entry["sections"][section] += weight
            if role:
                entry["roles"][role] += weight
            entry["terms"].update(terms(chunk_text[:3000]))
            entry["aliases"][concept] += 5
            for candidate in title_candidates(str(chunk.get("section_title", ""))):
                entry["aliases"][canonical_phrase(candidate)] += 2

    return {
        concept: {
            "sections": [section for section, _ in entry["sections"].most_common(5)],
            "roles": [role for role, _ in entry["roles"].most_common(2)] or ["textbook"],
            "terms": [term for term, _ in entry["terms"].most_common(80)],
            "aliases": [alias for alias, _ in entry["aliases"].most_common(16)],
        }
        for concept, entry in registry.items()
    }


def build_seeded_parser_registry(chunks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    registry: dict[str, dict[str, Any]] = {}
    for concept, hint in REGISTRY_QUERY_HINTS.items():
        aliases = list(hint.get("aliases", ())) + list(hint.get("keywords", ())) + [concept]
        section_scores: Counter[str] = Counter()
        role_scores: Counter[str] = Counter()
        term_scores: Counter[str] = Counter()
        alias_scores: Counter[str] = Counter()
        for alias in aliases:
            alias_scores[normalize(alias)] += 3

        for chunk in chunks:
            chunk_text = evidence_text(chunk)
            section_title = str(chunk.get("section_title", ""))
            section = str(chunk.get("section_label") or "")
            role = str(chunk.get("source_role") or "")
            matched = False
            weight = 0.0
            if any(text_has(section_title, alias) for alias in aliases):
                matched = True
                weight += 120.0
            if evidence_satisfies_concept(concept.lower(), chunk_text):
                matched = True
                weight += 50.0
            if any(text_has(chunk_text, alias) for alias in aliases):
                matched = True
                weight += 8.0
            if concept.lower() in [str(item).lower() for item in chunk.get("concepts", [])]:
                matched = True
                weight += 15.0
            if not matched:
                continue
            if role == "textbook":
                weight += 5.0
            if section:
                section_scores[section] += weight
            if role:
                role_scores[role] += weight
            term_scores.update(terms(f"{section_title} {str(chunk.get('text', ''))[:5000]}"))

        validated_seed_sections = [
            str(seed)
            for seed in hint.get("sections", ())
            if any(
                chunk.get("section_label") is not None
                and section_matches(str(chunk.get("section_label")), str(seed))
                for chunk in chunks
            )
        ]
        registry[concept] = {
            "sections": [section for section, _ in section_scores.most_common(7)],
            "seed_sections": validated_seed_sections,
            "roles": [role for role, _ in role_scores.most_common(2)] or ["textbook"],
            "terms": [term for term, _ in term_scores.most_common(90)],
            "aliases": [alias for alias, _ in alias_scores.most_common(30)],
        }
    return registry


def phrase_registry_score(question: str, concept: str, entry: dict[str, Any]) -> float:
    question_norm = normalize(question)
    question_formula = formula_normalize(question)
    question_terms = terms(question)
    score = 0.0
    aliases = [concept] + [str(item) for item in entry.get("aliases", [])]
    for alias in aliases:
        alias_norm = normalize(alias)
        alias_formula = formula_normalize(alias)
        if alias_norm and alias_norm in question_norm:
            score += 8.0 + 0.2 * len(alias_norm.split())
        if len(alias_formula) > 3 and alias_formula in question_formula:
            score += 6.0
    entry_terms = set(str(item) for item in entry.get("terms", [])) | terms(concept)
    overlap = len(question_terms & entry_terms)
    score += overlap / math.sqrt(max(len(question_terms), 1) * max(len(entry_terms), 1)) * 5.0
    return score


def phrase_registry_metadata(
    row: dict[str, Any],
    registry: dict[str, dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    runtime = strip_expected_metadata(row)
    question = str(row.get("question", ""))
    explicit_section, explicit_exercise = extract_section_exercise(question)
    scored = sorted(
        ((phrase_registry_score(question, concept, entry), concept, entry) for concept, entry in registry.items()),
        reverse=True,
    )
    selected = [(score, concept, entry) for score, concept, entry in scored[:5] if score >= threshold]
    sections: list[str] = []
    concepts: list[str] = []
    roles: list[str] = []
    keywords: list[str] = []
    if explicit_section:
        sections.append(explicit_section)
    for _, concept, entry in selected[:3]:
        concepts.append(concept)
        sections.extend(str(item) for item in entry.get("sections", [])[:3])
        roles.extend(str(item) for item in entry.get("roles", [])[:2])
        keywords.extend([concept] + [str(item) for item in entry.get("aliases", [])[:6]])
    if concepts:
        runtime["expected_concepts"] = list(dict.fromkeys(concepts))
        runtime["expected_keywords"] = list(dict.fromkeys(keywords))
        runtime["expected_section_labels"] = list(dict.fromkeys(sections))
        runtime["expected_source_roles"] = ["solution_manual"] if explicit_exercise else ["textbook"]
    elif explicit_section:
        runtime["expected_section_labels"] = [explicit_section]
    if explicit_exercise:
        runtime["expected_exercise_labels"] = [explicit_exercise]
        runtime["expected_source_roles"] = ["solution_manual"]
    return runtime


def seeded_parser_metadata(
    row: dict[str, Any],
    registry: dict[str, dict[str, Any]],
    *,
    use_validated_seed_sections: bool,
) -> dict[str, Any]:
    base = query_metadata_from_hints(row, REGISTRY_QUERY_HINTS)
    runtime = strip_expected_metadata(row)
    concepts = [str(item) for item in base.get("expected_concepts", [])]
    explicit_section, explicit_exercise = extract_section_exercise(str(row.get("question", "")))
    sections: list[str] = []
    roles: list[str] = []
    keywords: list[str] = []
    if explicit_section:
        sections.append(explicit_section)
    for concept in concepts:
        entry = registry.get(concept, {})
        if use_validated_seed_sections:
            sections.extend(str(item) for item in entry.get("seed_sections", []))
        sections.extend(str(item) for item in entry.get("sections", [])[:4])
        roles.extend(str(item) for item in entry.get("roles", [])[:2])
        keywords.extend([concept] + [str(item) for item in entry.get("aliases", [])[:8]])

    if concepts:
        runtime["expected_concepts"] = list(dict.fromkeys(concepts))
        runtime["expected_keywords"] = list(dict.fromkeys(keywords))
        runtime["expected_section_labels"] = list(dict.fromkeys(sections))
        runtime["expected_source_roles"] = ["solution_manual"] if explicit_exercise else ["textbook"]
    if explicit_exercise:
        runtime["expected_exercise_labels"] = [explicit_exercise]
        runtime["expected_source_roles"] = ["solution_manual"]
    return runtime


def runtime_metadata_for_mode(
    row: dict[str, Any],
    *,
    mode: str,
    naive_registry: dict[str, dict[str, Any]],
    phrase_registry: dict[str, dict[str, Any]],
    seeded_registry: dict[str, dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    if mode == "blind":
        return strip_expected_metadata(row)
    if mode == "naive_auto_registry":
        return auto_registry_metadata(row, naive_registry, threshold)
    if mode == "parser_phrase_registry":
        return phrase_registry_metadata(row, phrase_registry, threshold)
    if mode == "seeded_parser_induced":
        return seeded_parser_metadata(row, seeded_registry, use_validated_seed_sections=False)
    if mode == "seeded_parser_validated":
        return seeded_parser_metadata(row, seeded_registry, use_validated_seed_sections=True)
    if mode == "manual_registry_query":
        return registry_query_metadata(row)
    raise ValueError(f"Unknown mode: {mode}")


def evaluate_mode(
    *,
    mode: str,
    rows: list[dict[str, Any]],
    naive_registry: dict[str, dict[str, Any]],
    phrase_registry: dict[str, dict[str, Any]],
    seeded_registry: dict[str, dict[str, Any]],
    threshold: float,
    processed_root: Path,
    selected_k: int,
) -> list[dict[str, Any]]:
    chunk_cache = load_chunk_cache(processed_root)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        runtime = runtime_metadata_for_mode(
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
                "mode": mode,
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
    return outputs


def summarize(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    selected = [row for row in rows if row["mode"] == mode]
    answerable = [row for row in selected if row["answerable"]]
    unsupported = [row for row in selected if not row["answerable"]]
    supported = [row for row in answerable if row["evidence_package_supported"]]
    unsupported_empty = [row for row in unsupported if not row["selected_chunk_ids"]]
    concept_coverage = [row for row in answerable if row["runtime_concepts"]]
    failed = [row for row in answerable if not row["evidence_package_supported"]]
    missing_counter = Counter(reason for row in failed for reason in row["evidence_package_missing"])
    return {
        "mode": mode,
        "row_count": len(selected),
        "answerable_count": len(answerable),
        "runtime_concept_coverage": len(concept_coverage) / len(answerable) if answerable else 0.0,
        "evidence_package_supported_rate": len(supported) / len(answerable) if answerable else 0.0,
        "unsupported_empty_selection_rate": len(unsupported_empty) / len(unsupported) if unsupported else 0.0,
        "avg_selected": statistics.mean(len(row["selected_chunk_ids"]) for row in selected) if selected else 0.0,
        "missing_reasons": dict(missing_counter),
        "failed_answerable_ids": [str(row["id"]) for row in failed],
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Unsupported eval set: `{experiment['unsupported_eval_set']}`",
        f"- Threshold: `{experiment['threshold']}`",
        f"- Naive registry concepts: `{experiment['naive_registry_concept_count']}`",
        f"- Phrase registry concepts: `{experiment['phrase_registry_concept_count']}`",
        f"- Seeded registry concepts: `{experiment['seeded_registry_concept_count']}`",
        "",
        "## Summary",
        "",
        "| Mode | Rows | Answerable | Runtime concept coverage | Evidence support | Unsupported empty selection | Avg selected |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {mode} | {row_count} | {answerable_count} | {runtime_concept_coverage:.3f} | "
            "{evidence_package_supported_rate:.3f} | {unsupported_empty_selection_rate:.3f} | {avg_selected:.2f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `naive_auto_registry` is the v36-style baseline: it relies on existing chunk concepts and term overlap.",
            "- `parser_phrase_registry` induces concept candidates from section titles, formula-bearing text, and phrase patterns, but does not use the query alias seed map.",
            "- `seeded_parser_induced` uses the alias seed map only to decide the query concept, then attaches sections and evidence from parser-derived corpus signals.",
            "- `seeded_parser_validated` additionally allows parser-validated seed sections as a location prior when the target section exists in the corpus.",
            "",
            "## Failed Answerable Rows",
            "",
        ]
    )
    for row in experiment["rows"]:
        if row["answerable"] and not row["evidence_package_supported"]:
            lines.append(
                f"- `{row['mode']}` `{row['id']}` runtime={row['runtime_concepts']} "
                f"sections={row['runtime_sections']} missing={row['evidence_package_missing']}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate parser-assisted registry induction against v36 auto-registry.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl")
    parser.add_argument("--unsupported-eval-set", default="axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_unsupported_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v43_parser_assisted_registry")
    parser.add_argument("--experiment-id", default="linear_axiom_v43_parser_assisted_registry")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=[
            "blind",
            "naive_auto_registry",
            "parser_phrase_registry",
            "seeded_parser_induced",
            "seeded_parser_validated",
            "manual_registry_query",
        ],
    )
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    rows = load_rows(Path(args.eval_set), Path(args.unsupported_eval_set))
    naive_registry = build_auto_registry(load_corpus_chunks(processed_root))
    parser_chunks = read_jsonl(processed_root / "linear_algebra_solution_v0" / "chunks.jsonl")
    phrase_registry = build_phrase_registry(parser_chunks)
    seeded_registry = build_seeded_parser_registry(parser_chunks)

    all_rows: list[dict[str, Any]] = []
    for mode in args.modes:
        all_rows.extend(
            evaluate_mode(
                mode=mode,
                rows=rows,
                naive_registry=naive_registry,
                phrase_registry=phrase_registry,
                seeded_registry=seeded_registry,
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
        "naive_registry_concept_count": len(naive_registry),
        "phrase_registry_concept_count": len(phrase_registry),
        "seeded_registry_concept_count": len(seeded_registry),
        "modes": args.modes,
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
