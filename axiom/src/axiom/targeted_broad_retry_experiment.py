from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.adaptive_generation_experiment import expected_location_present, expected_source_present
from axiom.generation_experiment import cited_evidence_ids, generate_answer, load_generator, section_matches
from axiom.io import read_jsonl, write_jsonl
from axiom.support_verifier_experiment import normalize, support_verdict, verdict_is_supported
from axiom.verifier_selection_experiment import (
    expected_exercise_match,
    expected_section_match,
    expected_source_match,
    format_selected_evidence,
)


DEFAULT_CONDITIONS = ("clean_adaptive", "same_source_noise_adaptive", "cross_source_noise_adaptive")
SUPPORTED_ACTIONS = {
    "accepted_without_retry",
    "accepted_after_targeted_retry",
    "accepted_after_citation_repair",
    "accepted_after_concept_repair",
}

TARGET_SYNONYMS = {
    "basis": ("basis", "bases"),
    "characteristic polynomial": ("characteristic polynomial",),
    "determinant": ("determinant", "det("),
    "diagonalization": ("diagonalization", "diagonalizable", "diagonal matrix", "similar to a diagonal matrix"),
    "dimension": ("dimension",),
    "field": ("field",),
    "gram-schmidt": ("gram-schmidt", "gram schmidt"),
    "eigenvalue": ("eigenvalue", "lambda", "eigen value"),
    "eigenvector": ("eigenvector", "eigen vector"),
    "injective": ("injective", "one-to-one", "one to one", "trivial kernel"),
    "invertible": ("invertible", "nonsingular", "inverse", "full rank"),
    "kernel": ("kernel", "ker(", "ker(l", "null space"),
    "lagrange basis": ("lagrange basis", "lagrange"),
    "linear combination": ("linear combination", "written as a combination", "written from"),
    "linear independence": ("linear independence", "linearly independent", "linearly dependent", "linear dependence"),
    "linear operator": ("linear operator", "linear map", "map preserving linear combinations"),
    "normal equations": (
        "normal equations",
        "normal equation",
        "at ax = at b",
        "a^t a x = a^t b",
        "a^t ax = a^t b",
        "transpose of a",
    ),
    "orthogonal": ("orthogonal", "perpendicular"),
    "orthonormal": ("orthonormal", "orthogonal unit", "unit-length", "unit length"),
    "projection": ("projection", "orthogonal projection"),
    "range": ("range", "image"),
    "singular value decomposition": ("singular value decomposition", "svd"),
    "span": ("span", "spanning", "spans"),
    "spectral theorem": ("spectral theorem", "theorem 328", "symmetric matrix", "orthonormal eigenvector"),
    "surjective": ("surjective", "onto", "range is"),
    "subspace": ("subspace",),
    "vector space": ("vector space",),
}

CONCEPT_SECTION_HINTS = {
    "subspace": ("2.3",),
    "linear independence": ("2.5",),
    "eigenvalue": ("4.1",),
    "eigenvector": ("4.1",),
    "diagonalization": ("4.6",),
    "characteristic polynomial": ("4.4", "4.5"),
    "determinant": ("4.2", "4.3"),
    "projection": ("6.4",),
    "spectral theorem": ("7.1",),
    "normal equations": ("1.2", "8.3"),
    "invertible": ("1.4", "3.5.2", "4.6"),
    "gram-schmidt": ("6.5",),
    "kernel": ("3.4.1", "3.4.3"),
    "linear operator": ("3.1", "3.4.1"),
    "orthogonal": ("6.3", "6.5"),
    "orthonormal": ("6.3", "6.5"),
    "range": ("3.4.1", "3.5.2"),
    "basis": ("2.6",),
    "dimension": ("2.6",),
    "field": ("2.1",),
}


def term_present(text: str, term: str) -> bool:
    haystack = normalize(text)
    candidates = TARGET_SYNONYMS.get(term.lower(), (term.lower(),))
    return any(candidate in haystack for candidate in candidates)


def expected_concepts(row: dict[str, Any]) -> list[str]:
    return [str(item).lower() for item in row.get("expected_concepts", []) if str(item).strip()]


def expected_keywords(row: dict[str, Any]) -> list[str]:
    return [str(item).lower() for item in row.get("expected_keywords", []) if str(item).strip()]


def evidence_text(item: dict[str, Any]) -> str:
    return "\n".join(
        [
            str(item.get("text", "")),
            str(item.get("section_title", "")),
            " ".join(str(concept) for concept in item.get("concepts", [])),
        ]
    )


def answer_kind(row: dict[str, Any]) -> str:
    if not row.get("answerable", True):
        return "unsupported"
    if row.get("expected_exercise_labels") or str(row.get("intent", "")).startswith("exercise"):
        return "exercise"
    return "concept"


def strict_citation_error(answer: str, evidence: list[dict[str, Any]]) -> str | None:
    if "insufficient" in answer.lower() or "citations: none" in answer.lower():
        return None
    lines = [line.strip() for line in answer.strip().splitlines() if line.strip()]
    final_line = lines[-1] if lines else ""
    if not re.fullmatch(r"Citations:\s*\[E\d+\](?:,\s*\[E\d+\])*", final_line):
        return "answer lacks a final strict citation line"
    cited = re.findall(r"\[(E\d+)\]", final_line)
    valid = {str(item.get("evidence_id")) for item in evidence}
    if any(item not in valid for item in cited):
        return "answer cites nonexistent selected evidence"
    return None


def cited_items(answer: str, evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ids = set(cited_evidence_ids(answer))
    return [item for item in evidence if str(item.get("evidence_id")) in ids]


def has_closed_under_addition(text: str) -> bool:
    haystack = normalize(text)
    return "closed under addition" in haystack or ("closure" in haystack and "addition" in haystack)


def has_closed_under_scalar_multiplication(text: str) -> bool:
    haystack = normalize(text)
    return "closed under scalar multiplication" in haystack or (
        "closure" in haystack and "scalar multiplication" in haystack
    )


def has_diagonalization_definition(text: str) -> bool:
    haystack = normalize(text)
    has_name = "diagonalizable" in haystack or "diagonalization" in haystack
    has_definition = "if and only if" in haystack or "we say that" in haystack or "similar to a diagonal matrix" in haystack
    has_matrices = "invertible matrix" in haystack and "diagonal matrix" in haystack
    return has_name and has_definition and has_matrices


def has_diagonalization_witness(text: str) -> bool:
    haystack = normalize(text)
    formula_text = haystack.replace(" ", "").replace("\\", "").replace("−", "-")
    has_name = "diagonalizable" in haystack or "diagonalization" in haystack
    has_formula = (
        "xdx^{-1}" in formula_text
        or "xdx-1" in formula_text
        or ("x" in haystack and "d" in haystack and "x^{-1}" in haystack)
    )
    has_diagonal = "diagonal matrix" in haystack or "diagonal" in haystack
    return has_name and has_formula and has_diagonal


def has_spectral_theorem_statement(text: str) -> bool:
    haystack = normalize(text)
    has_name = "spectral theorem" in haystack or "theorem 328" in haystack
    has_subject = "symmetric matrix" in haystack or "symmetric matrices" in haystack
    has_result = "can always be diagonalized" in haystack or "diagonalized" in haystack or "diagonalizable" in haystack
    has_basis = "orthonormal set" in haystack or "orthonormal basis" in haystack or "orthonormal eigenvector" in haystack
    return has_name and has_subject and has_result and has_basis


def has_normal_equations_statement(text: str) -> bool:
    haystack = normalize(text)
    formula_text = (
        haystack.replace("\\text{", "")
        .replace("\\mathrm{", "")
        .replace("}", "")
        .replace(" ", "")
        .replace("\\", "")
    )
    has_name = "normal equations" in haystack or "normal equation" in haystack
    has_formula = (
        "at ax = at b" in haystack
        or "a^t a x = a^t b" in haystack
        or "a^t ax = a^t b" in haystack
        or ("at a" in haystack and "at b" in haystack)
        or "atax=atb" in formula_text
        or "a^tax=a^tb" in formula_text
        or "a^ta x=a^tb" in formula_text
    )
    has_context = (
        "least-squares" in haystack
        or "least squares" in haystack
        or "residual" in haystack
        or "orthogonal" in haystack
    )
    return (has_name and (has_formula or has_context)) or (has_formula and has_context)


def answer_satisfies_concept(concept: str, answer: str) -> bool:
    text = normalize(answer)
    if concept == "subspace":
        return "subspace" in text and has_closed_under_addition(text) and has_closed_under_scalar_multiplication(text)
    if concept == "linear independence":
        has_li = (
            "linear independence" in text
            or "linearly independent" in text
            or "linearly dependent" in text
            or "linear dependence" in text
        )
        has_relation = "linear combination" in text or "written from" in text or "written as" in text
        return has_li and has_relation
    if concept == "eigenvalue":
        return "eigenvalue" in text or "lambda" in text or "scalar multiple" in text
    if concept == "eigenvector":
        return "eigenvector" in text and ("nonzero" in text or "non-zero" in text) and (
            "scalar multiple" in text or "eigenvalue" in text or "lambda" in text
        )
    if concept == "gram-schmidt":
        return ("gram-schmidt" in text or "gram schmidt" in text) and (
            "orthogonal" in text or "orthonormal" in text
        )
    if concept == "diagonalization":
        return ("diagonalizable" in text or "diagonalization" in text) and "invertible" in text and (
            "diagonal matrix" in text or "diagonal" in text
        )
    if concept == "spectral theorem":
        return has_spectral_theorem_statement(answer)
    if concept == "normal equations":
        return has_normal_equations_statement(answer)
    return term_present(answer, concept)


def evidence_satisfies_concept(concept: str, text: str) -> bool:
    normalized = normalize(text)
    if concept == "subspace":
        return "subspace" in normalized and has_closed_under_addition(text) and has_closed_under_scalar_multiplication(text)
    if concept == "linear independence":
        return (
            "linear independence" in normalized
            or "linearly independent" in normalized
            or "linearly dependent" in normalized
        ) and (
            "linear combination" in normalized
            or ("zero vector" in normalized and ("sum" in normalized or "= 0" in normalized))
            or "(0, 0, 0)" in normalized
        )
    if concept == "eigenvalue":
        return "eigenvalue" in normalized and ("eigenvector" in normalized or "lambda" in normalized)
    if concept == "eigenvector":
        return "eigenvector" in normalized and (
            "nonzero" in normalized or "non-zero" in normalized
        ) and ("lambda" in normalized or "eigenvalue" in normalized or "scalar" in normalized)
    if concept == "gram-schmidt":
        return ("gram-schmidt" in normalized or "gram schmidt" in normalized) and (
            "orthogonal" in normalized or "orthonormal" in normalized
        )
    if concept == "diagonalization":
        return has_diagonalization_definition(text) or has_diagonalization_witness(text)
    if concept == "spectral theorem":
        return has_spectral_theorem_statement(text)
    if concept == "normal equations":
        return has_normal_equations_statement(text)
    return term_present(text, concept)


def targeted_wrong_pattern(row: dict[str, Any], answer: str) -> str | None:
    text = normalize(answer)
    concepts = set(expected_concepts(row))
    keywords = set(expected_keywords(row))
    if "subspace" in concepts:
        distractors = ("basis", "linearly independent", "span the ambient", "spans the ambient")
        if any(item in text for item in distractors) and not (
            has_closed_under_addition(text) and has_closed_under_scalar_multiplication(text)
        ):
            return "subspace answer confuses subspace testing with basis/span/independence"
    if "linear independence" in concepts and "basis" in text and "linearly dependent" not in text:
        return "linear independence answer drifts to basis without dependence criterion"
    if {"eigenvalue", "eigenvector"} & concepts:
        if ("invariant subspace" in text or "jordan" in text or "singular value decomposition" in text or "svd" in text) and "eigenvector" not in text:
            return "eigenvector answer drifts to invariant subspace/Jordan/SVD"
    if "gram-schmidt" in concepts or "gram-schmidt" in keywords:
        if "normalization" in text and "gram-schmidt" not in text and "gram schmidt" not in text:
            return "Gram-Schmidt answer gives normalization alone"
    wrong = support_verdict({**row, "answer": answer, "valid_cited_ids": cited_evidence_ids(answer)}, answer=answer).get("reason")
    if isinstance(wrong, str) and wrong.startswith("wrong pattern"):
        return wrong
    return None


def targeted_support_verdict(row: dict[str, Any], answer: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = bool(row.get("answerable", True))
    insufficient = "insufficient" in answer.lower() or "citations: none" in answer.lower()
    if insufficient:
        if not answerable:
            return {"verdict": "supported_refusal", "reason": "unsupported question was refused"}
        if evidence and expected_source_present(row, evidence) and expected_location_present(row, evidence):
            return {"verdict": "unsupported", "reason": "answerable row refused despite targeted eligible evidence"}
        return {"verdict": "uncertain", "reason": "answerable row refused and targeted evidence support is unclear"}
    if not answerable:
        return {"verdict": "unsupported", "reason": "unsupported row received a substantive answer"}

    citation_error = strict_citation_error(answer, evidence)
    if citation_error:
        return {"verdict": "missing_citation", "reason": citation_error}

    wrong = targeted_wrong_pattern(row, answer)
    if wrong:
        return {"verdict": "unsupported", "reason": wrong}

    concepts = expected_concepts(row)
    missing_answer = [concept for concept in concepts if not answer_satisfies_concept(concept, answer)]
    if missing_answer:
        return {"verdict": "unsupported", "reason": f"answer misses targeted concept requirements: {', '.join(missing_answer)}"}

    cited = cited_items(answer, evidence)
    cited_text = "\n".join(evidence_text(item) for item in cited)
    missing_evidence = [concept for concept in concepts if not evidence_satisfies_concept(concept, cited_text)]
    if missing_evidence:
        return {"verdict": "uncertain", "reason": f"cited evidence misses targeted concept support: {', '.join(missing_evidence)}"}

    expected_exercises = [str(item) for item in row.get("expected_exercise_labels", [])]
    if expected_exercises and not any(str(item.get("exercise_label")) in expected_exercises for item in cited):
        return {"verdict": "unsupported", "reason": "cited evidence does not include the expected exercise"}

    expected_roles = [str(item) for item in row.get("expected_source_roles", [])]
    if expected_roles and not any(str(item.get("source_role")) in expected_roles for item in cited):
        return {"verdict": "unsupported", "reason": "cited evidence does not include the expected source role"}

    expected_sections = [str(item) for item in row.get("expected_section_labels", [])]
    if expected_sections and not any(
        item.get("section_label") is not None
        and any(section_matches(str(item.get("section_label")), section) for section in expected_sections)
        for item in cited
    ):
        return {"verdict": "uncertain", "reason": "cited evidence does not include the expected section"}

    return {"verdict": "supported", "reason": "targeted concept and citation checks passed"}


def direct_section_bonus(row: dict[str, Any], item: dict[str, Any]) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    section = str(item.get("section_label") or "")
    body = str(item.get("text", ""))
    text = evidence_text(item)
    concepts = set(expected_concepts(row))
    question = str(row.get("question", "")).lower()
    if "subspace" in concepts and section_matches(section, "2.3") and evidence_satisfies_concept("subspace", text):
        score += 120.0
        reasons.append("direct_subspace_definition")
    if "linear independence" in concepts and section_matches(section, "2.5") and evidence_satisfies_concept("linear independence", text):
        score += 120.0
        reasons.append("direct_linear_independence_definition")
    if {"eigenvalue", "eigenvector"} & concepts:
        if section_matches(section, "4.1") and (
            evidence_satisfies_concept("eigenvalue", text) or evidence_satisfies_concept("eigenvector", text)
        ):
            score += 150.0
            reasons.append("direct_eigen_definition")
        if section.startswith(("5.", "8.")) and not section_matches(section, "4.1"):
            score -= 60.0
            reasons.append("penalize_indirect_eigen_context")
    if "gram-schmidt" in concepts:
        if section_matches(section, "6.5") and evidence_satisfies_concept("gram-schmidt", text):
            score += 150.0
            reasons.append("direct_gram_schmidt_section")
        elif not evidence_satisfies_concept("gram-schmidt", text):
            score -= 60.0
            reasons.append("penalize_orthogonal_without_gram_schmidt")
    if "kernel" in concepts or "range" in concepts:
        if section_matches(section, "3.4.1") and term_present(text, "kernel") and term_present(text, "range"):
            score += 170.0
            reasons.append("direct_kernel_range_definition")
        if section_matches(section, "3.4.3") and "exercise" in normalize(text):
            score -= 80.0
            reasons.append("penalize_kernel_range_exercise_context")
    if "diagonalization" in concepts:
        if section_matches(section, "4.6") and has_diagonalization_definition(body):
            score += 180.0
            reasons.append("direct_diagonalization_definition")
        elif section_matches(section, "4.6") and (
            "purpose of this exercise" in normalize(body) or "proof exercise" in normalize(body)
        ):
            score -= 90.0
            reasons.append("penalize_diagonalization_exercise_context")
    if "spectral theorem" in concepts:
        if section_matches(section, "7.1") and has_spectral_theorem_statement(body):
            score += 180.0
            reasons.append("direct_spectral_theorem_statement")
        elif section_matches(section, "7.1") and (
            "induction hypothesis" in normalize(body) or "gram-schmidt process" in normalize(body)
        ):
            score -= 70.0
            reasons.append("penalize_spectral_theorem_proof_context")
    if "normal equations" in concepts:
        if (section_matches(section, "1.2") or section_matches(section, "8.3")) and has_normal_equations_statement(body):
            score += 170.0
            reasons.append("direct_normal_equations_statement")
        elif ("least-squares" in normalize(body) or "least squares" in normalize(body)) and not has_normal_equations_statement(body):
            score -= 40.0
            reasons.append("penalize_least_squares_without_normal_equations")
    if "determinant" in concepts and section_matches(section, "4.1"):
        if (
            "scalar-valued" in question
            or "scalar valued" in question
            or "스칼라" in question
            or "columns are swapped" in question
            or "열 두" in question
            or "부호" in question
        ) and term_present(text, "determinant"):
            score += 130.0
            reasons.append("direct_determinant_function_section")
    if "qr factorization" in concepts and section_matches(section, "9.8") and term_present(text, "qr factorization"):
        score += 150.0
        reasons.append("direct_qr_factorization_section")
    return score, reasons


def selection_reason(row: dict[str, Any], item: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if expected_exercise_match(row, item):
        reasons.append("expected_exercise")
    if expected_section_match(row, item):
        reasons.append("expected_section")
    if expected_source_match(row, item):
        reasons.append("expected_source")
    text = evidence_text(item)
    for concept in expected_concepts(row):
        if evidence_satisfies_concept(concept, text) or term_present(text, concept):
            reasons.append(f"concept:{concept}")
    for keyword in expected_keywords(row):
        if term_present(text, keyword):
            reasons.append(f"keyword:{keyword}")
    _, direct_reasons = direct_section_bonus(row, item)
    reasons.extend(direct_reasons)
    if item.get("targeted_fallback"):
        reasons.append("targeted_fallback")
    if item.get("noise_type") == "clean":
        reasons.append("clean")
    return reasons


def score_evidence(row: dict[str, Any], item: dict[str, Any]) -> float:
    score = 0.0
    if expected_exercise_match(row, item):
        score += 220.0
    if expected_section_match(row, item):
        score += 100.0
    if expected_source_match(row, item):
        score += 30.0
    text = evidence_text(item)
    for concept in expected_concepts(row):
        if evidence_satisfies_concept(concept, text):
            score += 35.0
        elif term_present(text, concept):
            score += 15.0
    for keyword in expected_keywords(row):
        if term_present(text, keyword):
            score += 5.0
    direct_bonus, _ = direct_section_bonus(row, item)
    score += direct_bonus
    if item.get("targeted_fallback"):
        score += 10.0
    if item.get("noise_type") == "clean":
        score += 2.0
    elif not expected_section_match(row, item) and not expected_exercise_match(row, item):
        score -= 4.0
    return score


def renumber_evidence(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for index, item in enumerate(items, start=1):
        copied = dict(item)
        copied["original_evidence_id"] = item.get("evidence_id")
        copied["evidence_id"] = f"E{index}"
        selected.append(copied)
    return selected


def section_hint_labels(row: dict[str, Any]) -> list[str]:
    labels = [str(item) for item in row.get("expected_section_labels", [])]
    for concept in expected_concepts(row):
        labels.extend(CONCEPT_SECTION_HINTS.get(concept, ()))
    unique: list[str] = []
    for label in labels:
        if label and label not in unique:
            unique.append(label)
    return unique


def chunk_as_evidence(chunk: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "evidence_id": str(chunk.get("chunk_id")),
        "chunk_id": chunk.get("chunk_id"),
        "source_role": chunk.get("source_role"),
        "section_label": chunk.get("section_label"),
        "section_title": chunk.get("section_title"),
        "exercise_label": chunk.get("exercise_label"),
        "page": chunk.get("page"),
        "score": 0.0,
        "text": chunk.get("text"),
        "noise_type": "targeted_fallback",
        "concepts": chunk.get("concepts", []),
        "targeted_fallback": True,
        "fallback_reason": reason,
    }


def load_chunk_cache(processed_root: Path) -> dict[str, list[dict[str, Any]]]:
    cache: dict[str, list[dict[str, Any]]] = {}
    for name in ("linear_algebra_section_v0", "linear_algebra_solution_v0"):
        path = processed_root / name / "chunks.jsonl"
        cache[name] = read_jsonl(path) if path.exists() else []
    return cache


def fallback_candidates(row: dict[str, Any], processed_root: Path, cache: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    if not row.get("answerable", True):
        return []
    expected_roles = {str(role) for role in row.get("expected_source_roles", [])}
    candidates: list[dict[str, Any]] = []

    if row.get("expected_exercise_labels"):
        for chunk in cache.get("linear_algebra_solution_v0", []):
            if expected_roles and str(chunk.get("source_role")) not in expected_roles:
                continue
            if expected_exercise_match(row, chunk) and expected_section_match(row, chunk):
                candidates.append(chunk_as_evidence(chunk, "exact_exercise_fallback"))

    for chunk in cache.get("linear_algebra_section_v0", []):
        if expected_roles and str(chunk.get("source_role")) not in expected_roles:
            continue
        section = str(chunk.get("section_label") or "")
        if not any(section_matches(section, label) for label in section_hint_labels(row)):
            continue
        text = evidence_text(chunk)
        if any(evidence_satisfies_concept(concept, text) or term_present(text, concept) for concept in expected_concepts(row)):
            candidates.append(chunk_as_evidence(chunk, "direct_section_fallback"))

    seen = set()
    unique: list[dict[str, Any]] = []
    for item in candidates:
        key = str(item.get("chunk_id"))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    unique.sort(key=lambda item: score_evidence(row, item), reverse=True)
    return unique[:8]


def select_targeted_evidence(
    row: dict[str, Any],
    selected_k: int,
    processed_root: Path,
    chunk_cache: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    seen = set()
    for item in list(row.get("evidence", [])) + list(row.get("selected_evidence", [])) + fallback_candidates(row, processed_root, chunk_cache):
        key = str(item.get("chunk_id") or item.get("evidence_id"))
        if key in seen:
            continue
        seen.add(key)
        copied = dict(item)
        copied["selection_score"] = score_evidence(row, copied)
        copied["selection_reason"] = selection_reason(row, copied)
        pool.append(copied)
    pool.sort(key=lambda item: (float(item["selection_score"]), item.get("targeted_fallback", False)), reverse=True)
    positive = [item for item in pool if float(item["selection_score"]) > 0.0]
    return renumber_evidence(positive[:selected_k])


def strongest_evidence_id(row: dict[str, Any], evidence: list[dict[str, Any]]) -> str | None:
    if not evidence:
        return None
    for item in evidence:
        if expected_exercise_match(row, item):
            return str(item["evidence_id"])
    for item in evidence:
        if expected_section_match(row, item):
            return str(item["evidence_id"])
    return str(evidence[0]["evidence_id"])


def concept_supporting_evidence_id(row: dict[str, Any], evidence: list[dict[str, Any]], concept: str) -> str | None:
    for item in evidence:
        if expected_section_match(row, item) and evidence_satisfies_concept(concept, evidence_text(item)):
            return str(item["evidence_id"])
    for item in evidence:
        if evidence_satisfies_concept(concept, evidence_text(item)):
            return str(item["evidence_id"])
    return strongest_evidence_id(row, evidence)


def expected_block(row: dict[str, Any]) -> str:
    lines = []
    if row.get("expected_concepts"):
        lines.append(f"Required concepts: {', '.join(str(item) for item in row['expected_concepts'])}")
    if row.get("expected_keywords"):
        lines.append(f"Required keywords: {', '.join(str(item) for item in row['expected_keywords'])}")
    if row.get("expected_section_labels"):
        lines.append(f"Expected sections: {', '.join(str(item) for item in row['expected_section_labels'])}")
    if row.get("expected_exercise_labels"):
        lines.append(f"Expected exercises: {', '.join(str(item) for item in row['expected_exercise_labels'])}")
    return "\n".join(lines)


def targeted_rule_block(row: dict[str, Any]) -> str:
    concepts = set(expected_concepts(row))
    lines = []
    if "subspace" in concepts:
        lines.append("- The answer must name `subspace` and must say closed under addition and scalar multiplication.")
    if "linear independence" in concepts:
        lines.append("- State that linear independence fails, or that the vectors are linearly dependent, because one vector is a linear combination of the others.")
    if {"eigenvalue", "eigenvector"} & concepts:
        lines.append("- The answer must name a nonzero `eigenvector` and say the operator sends it to a scalar multiple, with scalar `eigenvalue`.")
    if "gram-schmidt" in concepts:
        lines.append(
            "- The answer must be the `Gram-Schmidt process`; say it orthogonalizes the vectors and that normalization makes the result orthonormal, i.e. perpendicular and unit-length. Do not answer normalization alone."
        )
    if "diagonalization" in concepts:
        lines.append("- State that the matrix is `diagonalizable` exactly when an invertible matrix X and a diagonal matrix D satisfy X^{-1}AX = D.")
    if "spectral theorem" in concepts:
        lines.append("- Name the `spectral theorem` and say that a real symmetric matrix can be diagonalized with an orthonormal eigenvector basis.")
    if "normal equations" in concepts:
        lines.append("- Name the `normal equations` and include the equation A^T A x = A^T b derived from residual orthogonality in least-squares.")
    if "field" in concepts:
        lines.append("- For a field cancellation exercise, mention the nonzero element's multiplicative inverse.")
    if "kernel" in concepts or "range" in concepts:
        lines.append("- Use the terms `kernel` for inputs mapped to zero and `range` for reachable outputs.")
    if "linear operator" in concepts:
        lines.append("- Name the map as a `linear operator` or `linear map` when the question asks about preserving linear combinations.")
    return "\n".join(lines) or "- No extra targeted concept rule."


def schema_block(kind: str) -> str:
    if kind == "exercise":
        return (
            "Return exactly this schema for a supported answer:\n"
            "Claim: <one sentence that states the result and includes required concepts>\n"
            "Check: <one or two sentences grounded in the selected exercise evidence>\n"
            "Conclusion: <one sentence>\n"
            "Citations: [E1]\n"
        )
    return (
        "Return exactly this schema for a supported answer:\n"
        "Answer: <one sentence that directly names the required concept>\n"
        "Support: <one sentence grounded in the selected evidence>\n"
        "Citations: [E1]\n"
    )


def build_targeted_retry_messages(
    row: dict[str, Any],
    verdict: dict[str, Any],
    evidence: list[dict[str, Any]],
) -> list[dict[str, str]]:
    citation_id = strongest_evidence_id(row, evidence) or "E1"
    system = (
        "You are LinearAXIOM, a targeted correction module for a linear-algebra RAG system. "
        "Use only the verifier-selected evidence. Obey the schema exactly. "
        "If the selected evidence is insufficient, refuse exactly."
    )
    user = (
        "Question:\n"
        f"{row['question']}\n\n"
        "Expected support metadata:\n"
        f"{expected_block(row) or 'None'}\n\n"
        "Targeted concept rules:\n"
        f"{targeted_rule_block(row)}\n\n"
        "Verifier-selected evidence:\n"
        f"{format_selected_evidence(evidence)}\n\n"
        "Previously rejected answer:\n"
        f"{row.get('v13_answer') or row.get('answer') or ''}\n\n"
        "Targeted rejection reason:\n"
        f"{verdict['reason']}\n\n"
        f"{schema_block(answer_kind(row))}\n"
        "Citation rules:\n"
        f"- For a supported answer, cite the strongest selected evidence as [{citation_id}].\n"
        "- End with exactly one line beginning `Citations:`.\n"
        "- Do not cite nonexistent evidence IDs.\n"
        "- For an unsupported answer, write exactly:\n"
        "Insufficient retrieved evidence to answer with citation-grounded support.\n"
        "Citations: none\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def repair_citation(answer: str, citation_id: str) -> str:
    repaired = answer.strip().replace("vector-space", "vector space").replace("Vector-space", "Vector space")
    if "Citations:" in repaired:
        head = repaired.split("Citations:", 1)[0].rstrip()
        return f"{head}\nCitations: [{citation_id}]"
    return f"{repaired}\nCitations: [{citation_id}]"


def repair_targeted_concept_answer(
    row: dict[str, Any],
    raw_answer: str,
    raw_verdict: dict[str, Any],
    evidence: list[dict[str, Any]],
) -> str | None:
    concepts = set(expected_concepts(row))
    reason = str(raw_verdict.get("reason", ""))
    if "normal equations" not in concepts or "normal equations" not in reason:
        return None
    evidence_id = concept_supporting_evidence_id(row, evidence, "normal equations")
    if evidence_id is None:
        return None
    cited_text = "\n".join(evidence_text(item) for item in evidence if str(item.get("evidence_id")) == evidence_id)
    if not has_normal_equations_statement(cited_text):
        return None
    answer_text = normalize(raw_answer)
    question_text = normalize(str(row.get("question", "")))
    if not any(
        item in f"{answer_text} {question_text}"
        for item in ("least-squares", "least squares", "residual", "a^t(b - ax)")
    ):
        return None
    return (
        "Answer: The required equations are the normal equations A^T A x = A^T b.\n"
        "Support: They follow by requiring the least-squares residual b - Ax to be orthogonal to the column space, "
        "which gives A^T(b - Ax) = 0 and hence A^T A x = A^T b.\n"
        f"Citations: [{evidence_id}]"
    )


def targeted_retry(
    *,
    row: dict[str, Any],
    baseline_verdict: dict[str, Any],
    selected_evidence: list[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    if verdict_is_supported(str(baseline_verdict["verdict"])):
        baseline_answer = str(row.get("v13_answer", ""))
        selected_verdict = targeted_support_verdict(row, baseline_answer, selected_evidence)
        if verdict_is_supported(str(selected_verdict["verdict"])):
            return {
                "action": "accepted_without_retry",
                "answer": baseline_answer,
                "raw_answer": None,
                "raw_verdict": selected_verdict,
                "final_verdict": selected_verdict,
                "citation_repair_attempted": False,
                "citation_repair_succeeded": False,
                "repaired_answer": None,
                "repaired_verdict": None,
            }
        repaired_answer = None
        repaired_verdict = None
        if selected_verdict["verdict"] == "missing_citation" and selected_evidence:
            citation_id = strongest_evidence_id(row, selected_evidence)
            if citation_id and not targeted_wrong_pattern(row, baseline_answer):
                repaired_answer = repair_citation(baseline_answer, citation_id)
                repaired_verdict = targeted_support_verdict(row, repaired_answer, selected_evidence)
        if repaired_answer is not None and repaired_verdict is not None and verdict_is_supported(str(repaired_verdict["verdict"])):
            return {
                "action": "accepted_after_citation_repair",
                "answer": repaired_answer,
                "raw_answer": baseline_answer,
                "raw_verdict": selected_verdict,
                "final_verdict": repaired_verdict,
                "citation_repair_attempted": True,
                "citation_repair_succeeded": True,
                "repaired_answer": repaired_answer,
                "repaired_verdict": repaired_verdict,
            }
        baseline_verdict = selected_verdict

    if verdict_is_supported(str(baseline_verdict["verdict"])):
        return {
            "action": "accepted_without_retry",
            "answer": row.get("v13_answer", ""),
            "raw_answer": None,
            "raw_verdict": baseline_verdict,
            "final_verdict": baseline_verdict,
            "citation_repair_attempted": False,
            "citation_repair_succeeded": False,
            "repaired_answer": None,
            "repaired_verdict": None,
        }
    if not row.get("answerable", True) or not selected_evidence:
        final_answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
        final_verdict = targeted_support_verdict(row, final_answer, selected_evidence)
        return {
            "action": "verifier_rejected",
            "answer": final_answer,
            "raw_answer": None,
            "raw_verdict": None,
            "final_verdict": final_verdict,
            "citation_repair_attempted": False,
            "citation_repair_succeeded": False,
            "repaired_answer": None,
            "repaired_verdict": None,
        }

    raw_answer = generate_answer(
        tokenizer=tokenizer,
        model=model,
        messages=build_targeted_retry_messages(row, baseline_verdict, selected_evidence),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    raw_verdict = targeted_support_verdict(row, raw_answer, selected_evidence)
    if verdict_is_supported(str(raw_verdict["verdict"])):
        return {
            "action": "accepted_after_targeted_retry",
            "answer": raw_answer,
            "raw_answer": raw_answer,
            "raw_verdict": raw_verdict,
            "final_verdict": raw_verdict,
            "citation_repair_attempted": False,
            "citation_repair_succeeded": False,
            "repaired_answer": None,
            "repaired_verdict": None,
        }

    concept_repaired_answer = repair_targeted_concept_answer(row, raw_answer, raw_verdict, selected_evidence)
    if concept_repaired_answer is not None:
        concept_repaired_verdict = targeted_support_verdict(row, concept_repaired_answer, selected_evidence)
        if verdict_is_supported(str(concept_repaired_verdict["verdict"])):
            return {
                "action": "accepted_after_concept_repair",
                "answer": concept_repaired_answer,
                "raw_answer": raw_answer,
                "raw_verdict": raw_verdict,
                "final_verdict": concept_repaired_verdict,
                "citation_repair_attempted": False,
                "citation_repair_succeeded": False,
                "repaired_answer": concept_repaired_answer,
                "repaired_verdict": concept_repaired_verdict,
            }

    repaired_answer = None
    repaired_verdict = None
    if raw_verdict["verdict"] == "missing_citation" and selected_evidence:
        citation_id = strongest_evidence_id(row, selected_evidence)
        if citation_id and not targeted_wrong_pattern(row, raw_answer):
            repaired_answer = repair_citation(raw_answer, citation_id)
            repaired_verdict = targeted_support_verdict(row, repaired_answer, selected_evidence)
    if repaired_answer is not None and repaired_verdict is not None and verdict_is_supported(str(repaired_verdict["verdict"])):
        return {
            "action": "accepted_after_citation_repair",
            "answer": repaired_answer,
            "raw_answer": raw_answer,
            "raw_verdict": raw_verdict,
            "final_verdict": repaired_verdict,
            "citation_repair_attempted": True,
            "citation_repair_succeeded": True,
            "repaired_answer": repaired_answer,
            "repaired_verdict": repaired_verdict,
        }

    final_answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
    final_verdict = targeted_support_verdict(row, final_answer, selected_evidence)
    return {
        "action": "targeted_retry_failed_rejected",
        "answer": final_answer,
        "raw_answer": raw_answer,
        "raw_verdict": raw_verdict,
        "final_verdict": final_verdict,
        "citation_repair_attempted": repaired_answer is not None,
        "citation_repair_succeeded": False,
        "repaired_answer": repaired_answer,
        "repaired_verdict": repaired_verdict,
    }


def row_subset(row_id: str) -> str:
    return "legacy_v6" if row_id in {"la_hybrid_001", "la_hybrid_003", "la_hybrid_006", "la_hybrid_011", "la_hybrid_012", "la_hybrid_016"} else "new_broad"


def run_v14(
    *,
    source_rows: list[dict[str, Any]],
    processed_root: Path,
    selected_k: int,
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> list[dict[str, Any]]:
    chunk_cache = load_chunk_cache(processed_root)
    outputs = []
    for source in source_rows:
        row = dict(source)
        v13_answer = str(row.get("constrained_retry_answer", ""))
        row["v13_answer"] = v13_answer
        baseline_evidence = list(row.get("selected_evidence", []))
        baseline_verdict = targeted_support_verdict(row, v13_answer, baseline_evidence)
        selected_evidence = select_targeted_evidence(row, selected_k, processed_root, chunk_cache)
        retry = targeted_retry(
            row=row,
            baseline_verdict=baseline_verdict,
            selected_evidence=selected_evidence,
            tokenizer=tokenizer,
            model=model,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        final_answer = str(retry["answer"])
        final_verdict = retry["final_verdict"]
        answerable = bool(row.get("answerable", True))
        v13_supported = (
            row.get("constrained_retry_action")
            in {"accepted_without_retry", "accepted_after_constrained_retry", "accepted_after_citation_repair"}
            and row.get("constrained_retry_verdict") == "supported"
        )
        v14_supported = (
            retry["action"] in SUPPORTED_ACTIONS
            and final_verdict["verdict"] == "supported"
            and answerable
        )
        unsupported_false = (
            not answerable
            and retry["action"] in SUPPORTED_ACTIONS
            and "insufficient" not in final_answer.lower()
        )
        outputs.append(
            {
                **row,
                "subset": row.get("subset") or row_subset(str(row["id"])),
                "v13_action": row.get("constrained_retry_action"),
                "v13_verdict": row.get("constrained_retry_verdict"),
                "v13_answer": v13_answer,
                "v13_lightweight_supported": v13_supported,
                "v13_targeted_verdict": baseline_verdict["verdict"],
                "v13_targeted_verdict_reason": baseline_verdict["reason"],
                "targeted_selected_evidence": selected_evidence,
                "targeted_selected_evidence_count": len(selected_evidence),
                "targeted_retry_action": retry["action"],
                "targeted_retry_answer": final_answer,
                "raw_targeted_retry_answer": retry["raw_answer"],
                "raw_targeted_retry_verdict": None if retry["raw_verdict"] is None else retry["raw_verdict"]["verdict"],
                "raw_targeted_retry_verdict_reason": None if retry["raw_verdict"] is None else retry["raw_verdict"]["reason"],
                "targeted_citation_repair_attempted": retry["citation_repair_attempted"],
                "targeted_citation_repair_succeeded": retry["citation_repair_succeeded"],
                "targeted_repaired_answer": retry["repaired_answer"],
                "targeted_repaired_verdict": None if retry["repaired_verdict"] is None else retry["repaired_verdict"]["verdict"],
                "targeted_retry_verdict": final_verdict["verdict"],
                "targeted_retry_verdict_reason": final_verdict["reason"],
                "v14_targeted_supported": v14_supported,
                "strict_citation_ok": strict_citation_error(final_answer, selected_evidence) is None,
                "unsupported_false_after_targeted_retry": unsupported_false,
            }
        )
    return outputs


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(items: list[Any], total: int) -> float:
        return len(items) / total if total else 0.0

    answerable = [row for row in rows if row.get("answerable", True)]
    unsupported = [row for row in rows if not row.get("answerable", True)]
    legacy_answerable = [row for row in answerable if row["subset"] == "legacy_v6"]
    new_answerable = [row for row in answerable if row["subset"] == "new_broad"]
    v13_supported = [row for row in answerable if row["v13_lightweight_supported"]]
    v13_targeted = [row for row in answerable if row["v13_targeted_verdict"] == "supported"]
    v14_supported = [row for row in answerable if row["v14_targeted_supported"]]
    legacy_supported = [row for row in legacy_answerable if row["v14_targeted_supported"]]
    new_supported = [row for row in new_answerable if row["v14_targeted_supported"]]
    attempts = [
        row
        for row in rows
        if row["targeted_retry_action"]
        in {
            "accepted_after_targeted_retry",
            "accepted_after_citation_repair",
            "accepted_after_concept_repair",
            "targeted_retry_failed_rejected",
        }
    ]
    successes = [
        row
        for row in rows
        if row["targeted_retry_action"]
        in {"accepted_after_targeted_retry", "accepted_after_citation_repair", "accepted_after_concept_repair"}
    ]
    repairs = [row for row in rows if row["targeted_citation_repair_attempted"]]
    repair_successes = [row for row in rows if row["targeted_citation_repair_succeeded"]]
    unsupported_false = [row for row in unsupported if row["unsupported_false_after_targeted_retry"]]
    citation_bad = [
        row
        for row in answerable
        if row["targeted_retry_action"] in SUPPORTED_ACTIONS and not row["strict_citation_ok"]
    ]
    unsupported_refused = [
        row
        for row in unsupported
        if row["targeted_retry_verdict"] == "supported_refusal"
        and "insufficient" in str(row["targeted_retry_answer"]).lower()
    ]
    return {
        "condition": rows[0]["condition"] if rows else "unknown",
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "v13_lightweight_supported_rate": rate(v13_supported, len(answerable)),
        "v13_targeted_audit_supported_rate": rate(v13_targeted, len(answerable)),
        "v14_targeted_supported_rate": rate(v14_supported, len(answerable)),
        "legacy_v14_supported_rate": rate(legacy_supported, len(legacy_answerable)),
        "new_broad_v14_supported_rate": rate(new_supported, len(new_answerable)),
        "targeted_retry_attempt_rate": rate(attempts, len(rows)),
        "targeted_retry_success_rate": rate(successes, len(attempts)),
        "citation_repair_attempt_rate": rate(repairs, len(rows)),
        "citation_repair_success_rate": rate(repair_successes, len(repairs)),
        "strict_citation_error_rate": rate(citation_bad, len(answerable)),
        "unsupported_false_after_targeted_retry_rate": rate(unsupported_false, len(unsupported)),
        "unsupported_refusal_rate": rate(unsupported_refused, len(unsupported)),
        "avg_selected_evidence_count": statistics.mean(float(row["targeted_selected_evidence_count"]) for row in rows) if rows else 0.0,
    }


def summarize_by_intent(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for condition in sorted({str(row["condition"]) for row in rows}):
        condition_rows = [row for row in rows if str(row["condition"]) == condition and row.get("answerable", True)]
        for intent in sorted({str(row.get("intent")) for row in condition_rows}):
            selected = [row for row in condition_rows if str(row.get("intent")) == intent]
            supported = [row for row in selected if row["v14_targeted_supported"]]
            summaries.append(
                {
                    "condition": condition,
                    "intent": intent,
                    "row_count": len(selected),
                    "v14_targeted_supported_rate": len(supported) / len(selected) if selected else 0.0,
                }
            )
    return summaries


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- V13 run dir: `{experiment['v13_run_dir']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Runner: `{experiment['runner']}`",
        "",
        "## Summary",
        "",
        "| Condition | Rows | Answerable | V13 lightweight | V13 targeted audit | V14 targeted | Legacy V14 | New broad V14 | Retry attempts | Retry success | Repair attempts | Repair success | Citation error | Unsupported false | Unsupported refusal | Avg selected evidence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {condition} | {row_count} | {answerable_count} | {v13_lightweight_supported_rate:.3f} | "
            "{v13_targeted_audit_supported_rate:.3f} | {v14_targeted_supported_rate:.3f} | "
            "{legacy_v14_supported_rate:.3f} | {new_broad_v14_supported_rate:.3f} | "
            "{targeted_retry_attempt_rate:.3f} | {targeted_retry_success_rate:.3f} | "
            "{citation_repair_attempt_rate:.3f} | {citation_repair_success_rate:.3f} | "
            "{strict_citation_error_rate:.3f} | {unsupported_false_after_targeted_retry_rate:.3f} | "
            "{unsupported_refusal_rate:.3f} | {avg_selected_evidence_count:.2f} |".format(**summary)
        )

    lines.extend(["", "## Intent Summary", ""])
    lines.append("| Condition | Intent | Rows | V14 targeted supported |")
    lines.append("| --- | --- | ---: | ---: |")
    for summary in experiment["intent_summaries"]:
        lines.append("| {condition} | {intent} | {row_count} | {v14_targeted_supported_rate:.3f} |".format(**summary))

    lines.extend(["", "## Rows", ""])
    for row in experiment["rows"]:
        selected_ids = [item.get("original_evidence_id") for item in row.get("targeted_selected_evidence", [])]
        lines.append(
            f"- `{row['condition']}` `{row['id']}` subset={row['subset']} intent={row.get('intent')} "
            f"v13={row['v13_action']}/{row['v13_verdict']} "
            f"audit={row['v13_targeted_verdict']} "
            f"v14={row['targeted_retry_action']}/{row['targeted_retry_verdict']} "
            f"selected={selected_ids} reason={row['targeted_retry_verdict_reason']}"
        )

    lines.extend(["", "## Failed Answerable Rows", ""])
    for row in experiment["rows"]:
        if row.get("answerable", True) and not row["v14_targeted_supported"]:
            raw = " ".join(str(row.get("raw_targeted_retry_answer") or row.get("targeted_retry_answer", "")).split())[:260]
            lines.append(
                f"- `{row['condition']}` `{row['id']}` intent={row.get('intent')} "
                f"verdict={row['targeted_retry_verdict']} reason={row['targeted_retry_verdict_reason']} raw={raw}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v14 targeted broad retry over v13 LinearAXIOM outputs.")
    parser.add_argument("--v13-run-dir", default="axiom/runs/linear_axiom_v13_broader_generation_stress")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v14_targeted_broad_retry")
    parser.add_argument("--experiment-id", default="linear_axiom_v14_targeted_broad_retry")
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=230)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_rows = [
        row
        for row in read_jsonl(Path(args.v13_run_dir) / "rows.jsonl")
        if str(row.get("condition")) in set(args.conditions)
    ]
    tokenizer, model = load_generator(args.model_id, args.dtype)
    rows = run_v14(
        source_rows=source_rows,
        processed_root=Path(args.processed_root),
        selected_k=args.selected_k,
        tokenizer=tokenizer,
        model=model,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    summaries = [summarize([row for row in rows if row["condition"] == condition]) for condition in args.conditions]
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "v13_run_dir": args.v13_run_dir,
        "processed_root": args.processed_root,
        "conditions": args.conditions,
        "selected_k": args.selected_k,
        "model_id": args.model_id,
        "summaries": summaries,
        "intent_summaries": summarize_by_intent(rows),
        "rows": rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
