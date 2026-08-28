from __future__ import annotations

import argparse
import functools
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from axiom.generation_experiment import generate_answer, load_generator, section_matches
from axiom.formula_ocr_normalization_experiment import target_matches_line
from axiom.io import read_jsonl
from axiom.metadata_ablation_experiment import (
    evidence_package_verdict,
    localized_registry_query_metadata,
    registry_query_metadata,
)
from axiom.localized_alias_induction_experiment import (
    DEFAULT_MODELS as DEFAULT_ALIAS_MODELS,
    LocalConceptMapper,
    metadata_from_concepts,
    query_signal_concepts,
    refine_concepts_for_question,
)
from axiom.parser_assisted_registry_experiment import build_seeded_parser_registry
from axiom.routed_retrieval_experiment import extract_section_exercise
from axiom.query_recovery_generation_experiment import generate_or_refuse
from axiom.targeted_broad_retry_experiment import (
    chunk_as_evidence,
    concept_supporting_evidence_id,
    evidence_text,
    expected_exercise_match,
    expected_section_match,
    expected_source_match,
    load_chunk_cache,
    renumber_evidence,
    score_evidence,
    select_targeted_evidence,
    strongest_evidence_id,
    strict_citation_error,
    targeted_support_verdict,
    targeted_wrong_pattern,
)


DEFAULT_PROCESSED_ROOT = Path("axiom/data/processed_exercise_anchor_guard_v0")
DEFAULT_SEARCH_INDEX = "linear_algebra_graph_section_v0"
DEFAULT_MODELS = (
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "gpt2",
)
DEFAULT_ALIAS_MODE = "v48_query_signal_model_alias_union"
WEB_CONCEPT_CANONICAL_ALIASES = {
    "gram schmidt": "gram-schmidt",
    "rank-nullity theorem": "rank",
    "rank nullity theorem": "rank",
}
OUT_OF_SCOPE_PATTERNS = (
    r"\bjordan\b",
    r"jordan\s+(canonical|normal)\s+form",
    r"\bfourier\b",
    r"\bmarkov\b",
    r"\blogistic\b",
    r"cross\s*entropy",
    r"\bp-?value\b",
    r"\bparseval\b",
    r"stationary\s+distribution",
    r"\btransformer\b",
    r"attention\s+head",
    r"\badamw\b",
    r"fine-?tuning",
    r"\bsolar\b",
    r"\bgrade\b",
    r"\bprofessor\b",
    r"\bhomework\b",
    r"\bsubmission\b",
    r"\bquantum\b",
    r"teleportation",
    r"\bcolbert\b",
    r"\bplaid\b",
    r"\bgraphrag\b",
    r"document\s+retrieval",
)
FORMULA_CONCEPT_TARGETS = {
    "eigenvalue": ("lambda",),
    "eigenvector": ("lambda",),
    "characteristic polynomial": ("det(rI - A)",),
    "cholesky factorization": ("R^T R",),
    "normal equations": ("A^T A", "A^T b"),
    "minimal polynomial": ("m_A(A)=0",),
    "orthogonal complement": ("S perp",),
    "singular value decomposition": ("Sigma",),
    "diagonalization": ("XDX",),
}
FORMULA_KEYWORD_TARGETS = {
    "a^t a": "A^T A",
    "a^t b": "A^T b",
    "r^t r": "R^T R",
    "sigma": "Sigma",
    "lambda": "lambda",
    "x d x": "XDX",
    "xdx": "XDX",
    "det(ri - a)": "det(rI - A)",
    "det(r i - a)": "det(rI - A)",
    "m_a(a)=0": "m_A(A)=0",
    "s perp": "S perp",
    "s^perp": "S perp",
}
BROAD_CHUNK_CONCEPT_ALIASES = {
    "rank-nullity theorem": (
        "rank-nullity",
        "rank nullity",
        "rank-nullity theorem",
        "rank nullity theorem",
        "rank theorem",
        "rank plus nullity",
        "rank(t) + nullity(t)",
        "rank t nullity t",
        "랭크 널리티",
        "랭크-널리티",
    ),
    "rank": (
        "rank",
        "rank-nullity",
        "rank nullity",
        "rank-nullity theorem",
        "rank nullity theorem",
        "rank theorem",
        "랭크",
        "널리티",
    ),
    "kernel": ("kernel", "null space", "nullspace", "영공간", "커널", "핵"),
    "range": ("range", "image", "column space", "col(a)", "치역", "상", "열공간"),
    "linear operator": (
        "linear operator",
        "linear transformation",
        "linear map",
        "선형변환",
        "선형 변환",
        "선형사상",
        "선형 사상",
    ),
    "inner product": ("inner product", "dot product", "내적"),
    "span": ("span", "spanning set", "spans", "span of", "생성", "생성집합"),
    "orthonormal": ("orthonormal", "orthonormal basis", "정규직교", "정규 직교"),
    "orthogonal complement": ("orthogonal complement", "s perp", "s^perp", "직교여공간", "직교 여공간"),
    "invertible": ("invertible matrix", "invertible operator", "nonsingular matrix", "inverse matrix", "가역", "역행렬"),
    "multiplicity": ("multiplicity", "algebraic multiplicity", "geometric multiplicity", "중복도"),
    "column space": ("column space", "col(a)", "열공간"),
}
DISPLAY_CHAR_REPLACEMENTS = {
    "\x02": "[",
    "\x03": "]",
    "\x04": "(",
    "\x05": ")",
    "\x13": "(",
    "\x14": ")",
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}
DISPLAY_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SEMANTIC_BLOCK_TYPE_LABELS = {
    "definition": "Definition",
    "theorem": "Theorem",
    "corollary": "Corollary",
    "lemma": "Lemma",
    "example": "Example",
}
SEMANTIC_BLOCK_RE = re.compile(
    r"\b(?P<kind>definition|theorem|corollary|lemma|example)\s+(?P<number>\d{1,4})\b",
    re.IGNORECASE,
)
SEMANTIC_BLOCK_OCR_NUMBER_RE = re.compile(
    r"\b(?P<kind>(?i:definition|theorem|corollary|lemma|example))\s+"
    r"(?P<number>[0-9ODIl|ZEASGTBg]{1,4})\b"
)
SEMANTIC_STATEMENT_OPENING_RE = re.compile(r"^\s*[\.:]?\s*(?:let|suppose|if|assume|given|for|there|every|a|an|the)\b")
SEMANTIC_REFERENCE_PREFIX_RE = re.compile(
    r"(\bby|\bprove|\bproves|\buse|\busing|\buses|\billustrates?|\bsee|\bfrom|\bsince|\bas|\bvia|\bapply|\bapplying)\s*$"
)
SEMANTIC_LABEL_OCR_PATTERNS = (
    (re.compile(r"\bdef\s*1\s*ni\s*tion\b", re.IGNORECASE), "definition"),
    (re.compile(r"\bthe\s*0\s*rem\b", re.IGNORECASE), "theorem"),
    (re.compile(r"\bcoro\s*11\s*ary\b", re.IGNORECASE), "corollary"),
    (re.compile(r"\blem\s+ma\b", re.IGNORECASE), "lemma"),
    (re.compile(r"\bexamp\s*1\s*e\b", re.IGNORECASE), "example"),
)
SEMANTIC_NUMBER_OCR_DIGITS = {
    "0": "0",
    "O": "0",
    "D": "0",
    "1": "1",
    "l": "1",
    "I": "1",
    "|": "1",
    "2": "2",
    "Z": "2",
    "3": "3",
    "E": "3",
    "4": "4",
    "A": "4",
    "5": "5",
    "S": "5",
    "6": "6",
    "G": "6",
    "7": "7",
    "T": "7",
    "8": "8",
    "B": "8",
    "9": "9",
    "g": "9",
}
EXPLICIT_SECTION_RE = re.compile(r"\bsection\s+(?P<section>\d+(?:\.\d+)*)\b", re.IGNORECASE)
FOCUS_STOPWORDS = {
    "about",
    "after",
    "also",
    "answer",
    "because",
    "before",
    "being",
    "called",
    "find",
    "from",
    "give",
    "given",
    "into",
    "matrix",
    "often",
    "question",
    "section",
    "show",
    "that",
    "their",
    "there",
    "these",
    "this",
    "used",
    "what",
    "when",
    "where",
    "which",
    "with",
}


def has_korean(text: str) -> bool:
    return bool(re.search(r"[가-힣]", text))


def sanitize_display_text(text: str) -> str:
    cleaned = str(text)
    for old, new in DISPLAY_CHAR_REPLACEMENTS.items():
        cleaned = cleaned.replace(old, new)
    return DISPLAY_CONTROL_RE.sub("", cleaned)


def semantic_search_text(text: str) -> str:
    return " ".join(sanitize_display_text(text).split()).lower()


def extract_explicit_section(question: str) -> str | None:
    match = EXPLICIT_SECTION_RE.search(question)
    return match.group("section") if match else None


def normalize_semantic_query_labels(question: str) -> str:
    normalized = sanitize_display_text(question)
    normalized = re.sub(r"([A-Za-z])-\s+([A-Za-z])", r"\1\2", normalized)
    for pattern, replacement in SEMANTIC_LABEL_OCR_PATTERNS:
        normalized = pattern.sub(replacement, normalized)
    return " ".join(normalized.split())


def normalize_semantic_ocr_number(raw_number: str) -> str | None:
    if len(raw_number) > 1 and raw_number.islower() and not any(char.isdigit() for char in raw_number):
        return None
    digits: list[str] = []
    for char in raw_number:
        digit = SEMANTIC_NUMBER_OCR_DIGITS.get(char)
        if digit is None:
            return None
        digits.append(digit)
    number = "".join(digits)
    return number if re.fullmatch(r"\d{1,4}", number) else None


def extract_semantic_block_target(question: str) -> dict[str, str] | None:
    normalized_question = normalize_semantic_query_labels(question)
    match = SEMANTIC_BLOCK_RE.search(normalized_question)
    number: str | None = None
    if match:
        number = match.group("number")
    else:
        match = SEMANTIC_BLOCK_OCR_NUMBER_RE.search(normalized_question)
        if match:
            number = normalize_semantic_ocr_number(match.group("number"))
    if not match or not number:
        return None
    kind = match.group("kind").lower()
    label = SEMANTIC_BLOCK_TYPE_LABELS[kind]
    return {
        "kind": kind,
        "label": label,
        "number": number,
        "marker": f"{label} {number}",
        "section": extract_explicit_section(question) or "",
    }


def semantic_block_matches_text(target: dict[str, str], text: str) -> bool:
    normalized = semantic_search_text(text)
    pattern = (
        r"(?<![a-z0-9])"
        + re.escape(str(target["label"]).lower())
        + r"\s+"
        + re.escape(str(target["number"]))
        + r"(?!\d)"
    )
    return any(semantic_marker_anchor_context_ok(normalized, match.start(), match.end()) for match in re.finditer(pattern, normalized))


def semantic_marker_anchor_context_ok(text: str, start: int, end: int) -> bool:
    if end < len(text) and text[end].isalnum():
        return False
    after = text[end : min(len(text), end + 80)]
    if SEMANTIC_STATEMENT_OPENING_RE.search(after):
        return True
    before = text[max(0, start - 60) : start]
    stripped_before = before.rstrip()
    lowered_before = stripped_before.lower()
    if lowered_before.endswith("("):
        return False
    if SEMANTIC_REFERENCE_PREFIX_RE.search(lowered_before):
        return False
    previous = stripped_before[-1:] if stripped_before else ""
    if previous and previous.isalpha() and not re.search(r"[.!?:;]\s*$", before):
        return False
    return True


def compact_text(text: str, limit: int) -> str:
    normalized = " ".join(sanitize_display_text(text).split())
    if len(normalized) <= limit:
        return normalized
    return normalized[:limit].rstrip() + "..."


def focus_markers(question: str, runtime_row: dict[str, Any], evidence_item: dict[str, Any]) -> list[str]:
    markers: list[str] = []
    semantic_target = runtime_row.get("expected_semantic_block")
    if isinstance(semantic_target, dict):
        markers.append(str(semantic_target.get("marker", "")))
    for field in ("expected_concepts", "expected_keywords"):
        markers.extend(str(item) for item in runtime_row.get(field, []) if str(item).strip())
    markers.extend(str(item) for item in evidence_item.get("formula_target_hits", []) if str(item).strip())
    for token in re.findall(r"[A-Za-z][A-Za-z0-9^_*+-]{2,}|[가-힣]{2,}", question):
        lower = token.lower()
        if lower not in FOCUS_STOPWORDS:
            markers.append(token)
    deduped: list[str] = []
    seen: set[str] = set()
    for marker in markers:
        cleaned = " ".join(sanitize_display_text(marker).split())
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cleaned)
    return sorted(deduped, key=len, reverse=True)


def focused_evidence_snippet(
    question: str,
    runtime_row: dict[str, Any],
    evidence_item: dict[str, Any],
    *,
    limit: int = 420,
) -> str:
    normalized = " ".join(sanitize_display_text(evidence_text(evidence_item)).split())
    if len(normalized) <= limit:
        return normalized
    lower = normalized.lower()
    best_index: int | None = None
    best_score = -1
    for marker in focus_markers(question, runtime_row, evidence_item):
        marker_lower = marker.lower()
        if len(marker_lower) < 3 and marker_lower not in {"qr", "svd"}:
            continue
        index = lower.find(marker_lower)
        if index < 0:
            continue
        score = len(marker_lower)
        if score > best_score:
            best_score = score
            best_index = index
    if best_index is None:
        return compact_text(normalized, limit)
    start = max(0, best_index - limit // 3)
    end = min(len(normalized), start + limit)
    if end - start < limit:
        start = max(0, end - limit)
    snippet = normalized[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(normalized):
        snippet = snippet.rstrip() + "..."
    return snippet


def concept_explanation(concepts: list[str], *, korean: bool) -> str:
    concept_set = {concept.lower() for concept in concepts}
    if korean:
        if {"eigenvalue", "eigenvector"} & concept_set:
            return "짧은 답: 고유값 λ와 0이 아닌 고유벡터 x는 선형변환이나 행렬이 x의 방향을 보존해 T(x)=λx 또는 Ax=λx를 만족할 때의 스칼라와 벡터입니다."
        if "subspace" in concept_set:
            return "짧은 답: 부분공간은 영벡터를 포함하고 덧셈과 스칼라배에 대해 닫혀 있는 벡터공간의 부분집합입니다."
        if "linear independence" in concept_set:
            return "짧은 답: 선형독립은 어떤 벡터도 다른 벡터들의 선형결합으로 표현되지 않고, 영벡터를 만드는 선형결합이 자명한 경우뿐이라는 뜻입니다."
        if "rank-nullity theorem" in concept_set or ("rank" in concept_set and "kernel" in concept_set):
            return "짧은 답: rank-nullity 정리는 선형변환의 정의역 차원이 rank와 nullity의 합으로 분해된다는 정리입니다."
        if "orthonormal" in concept_set:
            return "짧은 답: 정규직교 기저는 서로 직교하고 길이가 1인 벡터들로 이루어진 기저입니다."
        if "change of basis" in concept_set:
            return "짧은 답: change of basis는 같은 벡터나 선형변환을 다른 기저 좌표로 표현하도록 좌표계를 바꾸는 과정입니다."
        if "basis" in concept_set:
            return "짧은 답: 기저는 공간을 span하면서 동시에 선형독립인 벡터들의 목록입니다."
        if "dimension" in concept_set:
            return "짧은 답: 차원은 그 공간의 기저를 이루는 벡터의 개수입니다."
        if "rank" in concept_set:
            return "짧은 답: rank는 선형변환의 range 또는 행렬의 column space가 갖는 차원입니다."
        if "linear operator" in concept_set:
            return "짧은 답: 선형변환은 덧셈과 스칼라배를 보존하여 T(αx+βy)=αT(x)+βT(y)를 만족하는 함수입니다."
        if "inner product" in concept_set:
            return "짧은 답: 내적은 두 벡터를 스칼라로 보내 길이, 각도, 직교성을 정의하게 해주는 연산입니다."
        if "span" in concept_set:
            return "짧은 답: span은 주어진 벡터들로 만들 수 있는 모든 선형결합의 집합입니다."
        if "orthogonal complement" in concept_set:
            return "짧은 답: 직교여공간은 주어진 부분공간의 모든 벡터와 내적이 0인 벡터들의 집합입니다."
        if "column space" in concept_set:
            return "짧은 답: column space는 행렬의 열벡터들이 span하는 공간이며, 행렬이 만들 수 있는 출력들의 공간입니다."
        if "invertible" in concept_set:
            return "짧은 답: 가역 행렬은 역행렬이 존재하는 정방행렬이며, 동치로 kernel이 자명하고 full rank입니다."
        if "multiplicity" in concept_set:
            return "짧은 답: 고유값의 multiplicity는 그 고유값이 특성다항식의 근으로 나타나는 횟수나 대응 고유공간의 차원을 말할 때 쓰입니다."
        if {"kernel", "range"} <= concept_set:
            return "짧은 답: kernel은 0으로 보내지는 입력들의 집합이고, range는 선형변환이 실제로 만들어낼 수 있는 출력들의 집합입니다."
        if "kernel" in concept_set:
            return "짧은 답: kernel은 선형변환이 영벡터로 보내는 모든 입력 벡터들의 집합입니다."
        if "range" in concept_set:
            return "짧은 답: range는 선형변환의 가능한 모든 출력 벡터들의 집합입니다."
        if "determinant" in concept_set:
            return "짧은 답: determinant는 정방행렬이 공간의 부피와 방향을 어떻게 스케일하는지 나타내며, 값이 0이면 행렬이 singular입니다."
        if "gram-schmidt" in concept_set:
            return "짧은 답: Gram-Schmidt 과정은 선형독립인 벡터 목록을 같은 span을 갖는 직교 또는 직교정규 목록으로 바꾸는 절차입니다."
        if "normal equations" in concept_set:
            return "짧은 답: 정규방정식은 최소제곱 문제에서 잔차가 A의 column space에 직교한다는 조건으로부터 나오는 A^T A x = A^T b 형태의 방정식입니다."
        if "least squares" in concept_set:
            return "짧은 답: 최소제곱은 잔차의 길이를 최소화하는 해를 찾는 방법이며, 기하적으로는 column space로의 projection과 연결됩니다."
        if "characteristic polynomial" in concept_set:
            return "짧은 답: characteristic polynomial은 det(rI-A)로 정의되며, 그 근을 통해 행렬의 고유값을 찾습니다."
        if "minimal polynomial" in concept_set:
            return "짧은 답: minimal polynomial은 행렬이나 선형변환에 대입했을 때 0이 되는 monic polynomial 중 차수가 가장 낮은 것입니다."
        if "spectral theorem" in concept_set:
            return "짧은 답: 스펙트럼 정리는 실대칭 행렬이 직교정규 고유벡터 기저로 대각화될 수 있음을 말합니다."
        if "singular value decomposition" in concept_set:
            return "짧은 답: SVD는 행렬을 singular value들이 들어 있는 직사각 대각행렬 Σ와 직교 또는 unitary factor들로 분해하는 방법입니다."
        if "diagonalization" in concept_set:
            return "짧은 답: 대각화는 어떤 행렬이나 선형변환을 적절한 기저에서 대각행렬 형태로 표현하는 것입니다."
        if "projection" in concept_set:
            return "짧은 답: projection은 벡터를 주어진 부분공간에 가장 가깝게 근사하는 성분으로 보내는 연산입니다."
    else:
        if {"eigenvalue", "eigenvector"} & concept_set:
            return "Answer: An eigenvalue lambda and a nonzero eigenvector x satisfy T(x)=lambda x, or Ax=lambda x for a matrix."
        if "subspace" in concept_set:
            return "Answer: A subspace is a subset of a vector space that contains the zero vector and is closed under addition and scalar multiplication."
        if "linear independence" in concept_set:
            return "Answer: Linear independence means no vector in the list can be written as a linear combination of the others; equivalently, only the trivial combination gives zero."
        if "rank-nullity theorem" in concept_set or ("rank" in concept_set and "kernel" in concept_set):
            return "Answer: The rank-nullity theorem says the dimension of the domain equals rank plus nullity for a linear map."
        if "orthonormal" in concept_set:
            return "Answer: An orthonormal basis is a basis whose vectors are mutually orthogonal and each have length one."
        if "change of basis" in concept_set:
            return "Answer: Change of basis rewrites vectors or linear maps using coordinates from a different basis."
        if "basis" in concept_set:
            return "Answer: A basis is a list of vectors that spans the space and is linearly independent."
        if "dimension" in concept_set:
            return "Answer: The dimension of a vector space is the number of vectors in any basis for that space."
        if "rank" in concept_set:
            return "Answer: The rank is the dimension of the range of a linear map, or equivalently the dimension of a matrix column space."
        if "linear operator" in concept_set:
            return "Answer: A linear transformation preserves addition and scalar multiplication, so T(alpha x + beta y)=alpha T(x)+beta T(y)."
        if "inner product" in concept_set:
            return "Answer: An inner product assigns a scalar to two vectors and lets the space define length, angle, and orthogonality."
        if "span" in concept_set:
            return "Answer: The span of a list of vectors is the set of all linear combinations of those vectors."
        if "orthogonal complement" in concept_set:
            return "Answer: The orthogonal complement is the set of all vectors orthogonal to every vector in a given subspace."
        if "column space" in concept_set:
            return "Answer: The column space of a matrix is the span of its columns, which is the range of the associated matrix map."
        if "invertible" in concept_set:
            return "Answer: An invertible matrix has an inverse; equivalently, its kernel is trivial and it has full rank."
        if "multiplicity" in concept_set:
            return "Answer: Eigenvalue multiplicity describes how often an eigenvalue appears as a root, or the dimension of its eigenspace depending on context."
        if {"kernel", "range"} <= concept_set:
            return "Answer: The kernel is the set of inputs mapped to zero, while the range is the set of outputs the linear map can produce."
        if "kernel" in concept_set:
            return "Answer: The kernel is the set of all input vectors that a linear map sends to the zero vector."
        if "range" in concept_set:
            return "Answer: The range is the set of all output vectors actually produced by a linear map."
        if "determinant" in concept_set:
            return "Answer: The determinant measures how a square matrix scales oriented volume; determinant zero means the matrix is singular."
        if "gram-schmidt" in concept_set:
            return "Answer: The Gram-Schmidt process converts a linearly independent list into an orthogonal or orthonormal list with the same span."
        if "normal equations" in concept_set:
            return "Answer: The normal equations are A^T A x = A^T b, derived from the least-squares residual being orthogonal to the column space of A."
        if "least squares" in concept_set:
            return "Answer: Least squares chooses the vector that minimizes the residual norm, geometrically projecting onto the column space."
        if "characteristic polynomial" in concept_set:
            return "Answer: The characteristic polynomial is det(rI-A), whose roots give the eigenvalues of the matrix."
        if "minimal polynomial" in concept_set:
            return "Answer: The minimal polynomial is the lowest-degree monic polynomial that becomes zero when evaluated at the matrix or operator."
        if "spectral theorem" in concept_set:
            return "Answer: The spectral theorem says a real symmetric matrix can be diagonalized using an orthonormal basis of eigenvectors."
        if "singular value decomposition" in concept_set:
            return "Answer: Singular value decomposition writes a matrix using singular values in a rectangular diagonal Sigma together with unitary or orthogonal factors."
        if "diagonalization" in concept_set:
            return "Answer: Diagonalization represents a matrix or linear operator as a diagonal matrix after changing to a suitable basis."
        if "projection" in concept_set:
            return "Answer: A projection maps a vector to its closest component in a chosen subspace."
    return ""


def is_probable_out_of_scope(question: str) -> bool:
    lower = question.lower()
    return any(re.search(pattern, lower) for pattern in OUT_OF_SCOPE_PATTERNS)


def has_runtime_targets(row: dict[str, Any]) -> bool:
    return any(
        row.get(field)
        for field in (
            "expected_concepts",
            "expected_keywords",
            "expected_section_labels",
            "expected_exercise_labels",
            "expected_source_roles",
            "expected_semantic_block",
        )
    )


def formula_units(text: str) -> list[str]:
    units: list[str] = []
    for line in str(text).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        pieces = [piece.strip() for piece in stripped.replace(";", ".").split(".") if piece.strip()]
        units.extend(pieces or [stripped])
    return units or [str(text)]


def formula_target_in_text(target: str, text: str) -> bool:
    return any(target_matches_line(target, unit, "formula_alias") for unit in formula_units(text))


def query_has_formula_signal(question: str) -> bool:
    lower = question.lower()
    compact = re.sub(r"\s+", "", lower)
    markers = (
        "^",
        "=",
        "sigma",
        "lambda",
        "svd",
        "x d x",
        "xdx",
        "r^t",
        "a^t",
        "det(",
        "m_a",
        "s^perp",
        "s perp",
        "v^*",
        "v transpose",
        "u sigma",
    )
    return any(marker in lower or marker in compact for marker in markers)


def runtime_formula_targets(row: dict[str, Any]) -> list[str]:
    targets: list[str] = []
    question = str(row.get("question", ""))
    concepts = [str(concept).lower() for concept in row.get("expected_concepts", [])]
    allow_concept_targets = len(concepts) <= 2 or query_has_formula_signal(question)
    if allow_concept_targets:
        for concept in concepts:
            targets.extend(FORMULA_CONCEPT_TARGETS.get(concept, ()))
    for keyword in row.get("expected_keywords", []):
        lower = str(keyword).lower()
        for marker, target in FORMULA_KEYWORD_TARGETS.items():
            if marker in lower:
                targets.append(target)
    return list(dict.fromkeys(targets))


def formula_hits(item: dict[str, Any], targets: list[str]) -> list[str]:
    text = evidence_text(item)
    return [target for target in targets if formula_target_in_text(target, text)]


def primary_section_match(runtime_row: dict[str, Any], item: dict[str, Any]) -> bool:
    sections = [str(section) for section in runtime_row.get("expected_section_labels", [])]
    if not sections or item.get("section_label") is None:
        return False

    return section_matches(str(item.get("section_label")), sections[0])


def formula_aware_score(runtime_row: dict[str, Any], item: dict[str, Any], targets: list[str]) -> float:
    score = score_evidence(runtime_row, item)
    hits = formula_hits(item, targets)
    score += 90.0 * len(hits)
    if targets and len(hits) == len(targets):
        score += 120.0
    if expected_source_match(runtime_row, item):
        score += 20.0
    if primary_section_match(runtime_row, item):
        score += 180.0
    if expected_section_match(runtime_row, item):
        score += 60.0
    if expected_exercise_match(runtime_row, item):
        score += 120.0
    return score


def formula_fallback_candidates(
    runtime_row: dict[str, Any],
    *,
    processed_root: str,
    targets: list[str],
    max_candidates: int = 16,
) -> list[dict[str, Any]]:
    if not targets:
        return []
    expected_roles = {str(role) for role in runtime_row.get("expected_source_roles", [])}
    candidates: list[dict[str, Any]] = []
    for collection_name, chunks in get_chunk_cache(processed_root).items():
        for chunk in chunks:
            if expected_roles and str(chunk.get("source_role")) not in expected_roles:
                continue
            hits = formula_hits(chunk, targets)
            if not hits:
                continue
            evidence = chunk_as_evidence(chunk, f"formula_alias_fallback:{collection_name}")
            evidence["formula_target_hits"] = hits
            candidates.append(evidence)
    candidates.sort(
        key=lambda item: (
            len(item.get("formula_target_hits", [])),
            primary_section_match(runtime_row, item),
            expected_section_match(runtime_row, item),
            expected_exercise_match(runtime_row, item),
            score_evidence(runtime_row, item),
        ),
        reverse=True,
    )
    return candidates[:max_candidates]


def select_formula_aware_evidence(
    runtime_row: dict[str, Any],
    current_selected: list[dict[str, Any]],
    *,
    selected_k: int,
    processed_root: str,
) -> list[dict[str, Any]]:
    targets = runtime_formula_targets(runtime_row)
    if not targets:
        return current_selected
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    source_items = (
        list(current_selected)
        + list(runtime_row.get("evidence", []))
        + formula_fallback_candidates(runtime_row, processed_root=processed_root, targets=targets)
    )
    for item in source_items:
        key = str(item.get("chunk_id") or item.get("evidence_id"))
        if key in seen:
            continue
        seen.add(key)
        copied = dict(item)
        copied["formula_target_hits"] = formula_hits(copied, targets)
        copied["selection_score"] = formula_aware_score(runtime_row, copied, targets)
        copied["selection_reason"] = list(copied.get("selection_reason", [])) + [
            f"formula:{target}" for target in copied["formula_target_hits"]
        ]
        pool.append(copied)
    pool.sort(key=lambda item: float(item.get("selection_score", 0.0)), reverse=True)
    positive = [item for item in pool if float(item.get("selection_score", 0.0)) > 0.0]
    return renumber_evidence(positive[:selected_k])


def semantic_block_score(target: dict[str, str], item: dict[str, Any]) -> float:
    if not semantic_block_matches_text(target, evidence_text(item)):
        return 0.0
    score = 1000.0
    if str(item.get("source_role")) == "textbook":
        score += 25.0
    expected_section = target.get("section") or ""
    if expected_section and section_matches(item.get("section_label"), expected_section):
        score += 250.0
    if item.get("section_label") is not None:
        score += 10.0
    return score


def semantic_block_fallback_candidates(
    target: dict[str, str],
    *,
    processed_root: str,
    max_candidates: int = 24,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    expected_section = target.get("section") or ""
    for collection_name, chunks in get_chunk_cache(processed_root).items():
        for chunk in chunks:
            if str(chunk.get("source_role")) != "textbook":
                continue
            if expected_section and not section_matches(chunk.get("section_label"), expected_section):
                continue
            if not semantic_block_matches_text(target, str(chunk.get("text", ""))):
                continue
            evidence = chunk_as_evidence(chunk, f"semantic_block:{collection_name}")
            evidence["semantic_block_target"] = dict(target)
            evidence["selection_reason"] = list(evidence.get("selection_reason", [])) + [
                f"semantic_block:{target['marker']}"
            ]
            evidence["selection_score"] = semantic_block_score(target, evidence)
            candidates.append(evidence)
    candidates.sort(key=lambda item: float(item.get("selection_score", 0.0)), reverse=True)
    return candidates[:max_candidates]


def select_semantic_block_evidence(
    runtime_row: dict[str, Any],
    current_selected: list[dict[str, Any]],
    *,
    selected_k: int,
    processed_root: str,
) -> list[dict[str, Any]]:
    target = runtime_row.get("expected_semantic_block")
    if not isinstance(target, dict):
        return current_selected
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in (
        list(current_selected)
        + list(runtime_row.get("evidence", []))
        + semantic_block_fallback_candidates(target, processed_root=processed_root)
    ):
        key = str(item.get("chunk_id") or item.get("evidence_id"))
        if key in seen:
            continue
        score = semantic_block_score(target, item)
        if score <= 0:
            continue
        seen.add(key)
        copied = dict(item)
        copied["semantic_block_target"] = dict(target)
        copied["selection_score"] = score
        copied["selection_reason"] = list(copied.get("selection_reason", [])) + [
            f"semantic_block:{target['marker']}"
        ]
        pool.append(copied)
    pool.sort(key=lambda item: float(item.get("selection_score", 0.0)), reverse=True)
    if not pool:
        runtime_row["web_refusal_reason"] = "semantic_block_not_found"
        return []
    return renumber_evidence(pool[:selected_k])


def explicit_target_failure_reason(runtime_row: dict[str, Any], processed_root: str) -> str | None:
    question = str(runtime_row.get("question", ""))
    explicit_section, explicit_exercise = extract_section_exercise(question)
    if not explicit_section:
        return None
    roles = {str(role) for role in runtime_row.get("expected_source_roles", []) if str(role).strip()}
    section_seen = False
    for chunks in get_chunk_cache(processed_root).values():
        for chunk in chunks:
            if roles and str(chunk.get("source_role")) not in roles:
                continue
            if not section_matches(chunk.get("section_label"), explicit_section):
                continue
            section_seen = True
            if explicit_exercise is None or str(chunk.get("exercise_label")) == explicit_exercise:
                return None
    if not section_seen:
        return "invalid_section_target"
    return "invalid_exercise_target"


def evidence_markdown(evidence: list[dict[str, Any]], max_chars: int = 900) -> str:
    if not evidence:
        return "_No verifier-selected evidence._"
    blocks: list[str] = []
    for item in evidence:
        meta = [
            f"**{item.get('evidence_id')}** `{item.get('chunk_id')}`",
            f"role=`{item.get('source_role')}`",
            f"section=`{item.get('section_label') or '-'}`",
        ]
        if item.get("exercise_label") is not None:
            meta.append(f"exercise=`{item.get('exercise_label')}`")
        meta.append(f"page=`{item.get('page') or '-'}`")
        reasons = ", ".join(str(reason) for reason in item.get("selection_reason", []))
        if reasons:
            meta.append(f"reason=`{reasons}`")
        blocks.append(
            " | ".join(meta)
            + "\n\n"
            + compact_text(str(item.get("text", "")), max_chars)
        )
    return "\n\n---\n\n".join(blocks)


def metadata_markdown(row: dict[str, Any], retrieved: list[dict[str, Any]]) -> str:
    lines = [
        "### Runtime Query Metadata",
        f"- concepts: `{row.get('expected_concepts', [])}`",
        f"- keywords: `{row.get('expected_keywords', [])}`",
        f"- semantic block: `{row.get('expected_semantic_block', {})}`",
        f"- sections: `{row.get('expected_section_labels', [])}`",
        f"- exercises: `{row.get('expected_exercise_labels', [])}`",
        f"- source roles: `{row.get('expected_source_roles', [])}`",
        "",
        "### Initial Retrieval Candidates",
    ]
    if not retrieved:
        lines.append("- none")
    for item in retrieved:
        lines.append(
            "- `{chunk_id}` score={score:.4f} role=`{role}` section=`{section}` exercise=`{exercise}` page=`{page}`".format(
                chunk_id=item.get("chunk_id"),
                score=float(item.get("score") or 0.0),
                role=item.get("source_role"),
                section=item.get("section_label") or "-",
                exercise=item.get("exercise_label") or "-",
                page=item.get("page") or "-",
            )
        )
    return "\n".join(lines)


class MetadataTfidfRetriever:
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=80000,
            stop_words="english",
        )
        self.matrix = self.vectorizer.fit_transform(self._document_text(row) for row in chunks)

    @staticmethod
    def _document_text(row: dict[str, Any]) -> str:
        return "\n".join(
            [
                str(row.get("section_title", "")),
                " ".join(str(item) for item in row.get("concepts", [])),
                str(row.get("text", "")),
            ]
        )

    @classmethod
    def from_processed_root(cls, processed_root: Path, index_name: str) -> "MetadataTfidfRetriever":
        chunks_path = processed_root / index_name / "chunks.jsonl"
        if not chunks_path.exists():
            raise FileNotFoundError(f"Missing chunk index: {chunks_path}")
        return cls(read_jsonl(chunks_path))

    def search(self, query: str, top_k: int, max_chars: int) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        query_vec = self.vectorizer.transform([query])
        scores = (self.matrix @ query_vec.T).toarray().ravel()
        if len(scores) == 0:
            return []
        indices = np.argsort(scores)[::-1][:top_k]
        evidence: list[dict[str, Any]] = []
        for rank, index in enumerate(indices, start=1):
            chunk = dict(self.chunks[int(index)])
            text = compact_text(str(chunk.get("text", "")), max_chars)
            evidence.append(
                {
                    "evidence_id": f"R{rank}",
                    "chunk_id": chunk.get("chunk_id"),
                    "source_role": chunk.get("source_role"),
                    "section_label": chunk.get("section_label"),
                    "section_title": chunk.get("section_title"),
                    "exercise_label": chunk.get("exercise_label"),
                    "page": chunk.get("page"),
                    "score": float(scores[int(index)]),
                    "text": text,
                    "noise_type": "clean",
                    "concepts": chunk.get("concepts", []),
                }
            )
        return evidence


@functools.lru_cache(maxsize=4)
def get_retriever(processed_root: str, index_name: str) -> MetadataTfidfRetriever:
    return MetadataTfidfRetriever.from_processed_root(Path(processed_root), index_name)


@functools.lru_cache(maxsize=4)
def get_chunk_cache(processed_root: str) -> dict[str, list[dict[str, Any]]]:
    return load_chunk_cache(Path(processed_root))


def normalize_broad_phrase(text: str) -> str:
    lowered = str(text).lower().replace("-", " ")
    lowered = re.sub(r"[^\w\s가-힣]+", " ", lowered)
    return " ".join(lowered.split())


def broad_phrase_matches(phrase: str, text: str) -> bool:
    normalized_phrase = normalize_broad_phrase(phrase)
    if len(normalized_phrase) < 2:
        return False
    normalized_text = normalize_broad_phrase(text)
    if not normalized_phrase or not normalized_text:
        return False
    has_ascii_word = any("a" <= char <= "z" or char.isdigit() for char in normalized_phrase)
    if has_ascii_word and " " not in normalized_phrase:
        return re.search(rf"(?<![a-z0-9]){re.escape(normalized_phrase)}(?![a-z0-9])", normalized_text) is not None
    return normalized_phrase in normalized_text


def concept_aliases(concept: str) -> list[str]:
    aliases = [concept]
    aliases.extend(str(item) for item in BROAD_CHUNK_CONCEPT_ALIASES.get(concept.lower(), ()))
    return list(dict.fromkeys(alias for alias in aliases if alias.strip()))


@functools.lru_cache(maxsize=4)
def build_chunk_concept_registry(processed_root: str) -> dict[str, dict[str, Any]]:
    root = Path(processed_root)
    section_counts: dict[str, Counter[str]] = {}
    role_counts: dict[str, Counter[str]] = {}
    term_counts: dict[str, Counter[str]] = {}

    def add_hit(concept: str, row: dict[str, Any]) -> None:
        normalized = normalize_broad_phrase(concept)
        if not normalized:
            return
        section_counts.setdefault(normalized, Counter())
        role_counts.setdefault(normalized, Counter())
        term_counts.setdefault(normalized, Counter())
        if row.get("section_label") is not None:
            section_counts[normalized][str(row.get("section_label"))] += 1
        if row.get("source_role") is not None:
            role_counts[normalized][str(row.get("source_role"))] += 1
        for alias in concept_aliases(normalized):
            term_counts[normalized][alias] += 1

    chunk_paths = sorted(root.glob("*/chunks.jsonl"))
    for path in chunk_paths:
        for row in read_jsonl(path):
            text = " ".join(
                [
                    str(row.get("section_title") or ""),
                    str(row.get("text") or ""),
                    " ".join(str(item) for item in row.get("concepts", []) or []),
                ]
            )
            for concept in row.get("concepts", []) or []:
                add_hit(str(concept), row)
            for concept, aliases in BROAD_CHUNK_CONCEPT_ALIASES.items():
                if any(broad_phrase_matches(alias, text) for alias in aliases):
                    add_hit(concept, row)

    registry: dict[str, dict[str, Any]] = {}
    for concept in sorted(section_counts):
        sections = [section for section, _count in section_counts[concept].most_common(10)]
        roles = [role for role, _count in role_counts[concept].most_common(3)]
        aliases = list(dict.fromkeys([concept] + [alias for alias, _count in term_counts[concept].most_common(16)]))
        registry[concept] = {
            "sections": sections,
            "seed_sections": sections[:3],
            "roles": roles or ["textbook"],
            "terms": aliases,
            "aliases": aliases,
        }
    return registry


def merge_registry_entries(base: dict[str, Any], addition: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for field in ("sections", "seed_sections", "roles", "terms", "aliases"):
        values = [str(item) for item in base.get(field, [])] + [str(item) for item in addition.get(field, [])]
        merged[field] = list(dict.fromkeys(item for item in values if item))
    return merged


@functools.lru_cache(maxsize=4)
def get_seeded_registry(processed_root: str) -> dict[str, dict[str, Any]]:
    root = Path(processed_root)
    chunks_path = root / "linear_algebra_solution_v0" / "chunks.jsonl"
    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing solution chunks for parser registry: {chunks_path}")
    registry = build_seeded_parser_registry(read_jsonl(chunks_path))
    for concept, entry in build_chunk_concept_registry(processed_root).items():
        registry[concept] = merge_registry_entries(registry.get(concept, {}), entry)
    return registry


def broad_chunk_signal_concepts(question: str, processed_root: str) -> list[str]:
    registry = get_seeded_registry(processed_root)
    concepts: list[str] = []
    for concept, entry in registry.items():
        aliases = [str(concept)] + [str(item) for item in entry.get("aliases", [])]
        if any(broad_phrase_matches(alias, question) for alias in aliases):
            concepts.append(str(concept))
    lower = question.lower()
    if "rank-nullity" in lower or "rank nullity" in lower or "널리티" in lower:
        concepts = ["rank nullity theorem"] + concepts + ["rank", "kernel", "dimension"]
    if "null space" in lower or "nullspace" in lower or "영공간" in lower:
        concepts.append("kernel")
    if "column space" in lower or "열공간" in lower:
        concepts.extend(["column space", "range"])
    if "linearly dependent" in lower or "선형종속" in lower or "선형 종속" in lower:
        concepts.append("linear independence")
    unique = list(dict.fromkeys(concepts))
    if "rank nullity theorem" in unique:
        priority = ["rank nullity theorem", "rank", "kernel", "dimension"]
        unique = [item for item in priority if item in unique] + [item for item in unique if item not in priority]
    return unique


def canonicalize_web_query_concepts(concepts: list[str], question: str) -> list[str]:
    lower = question.lower()
    compact = re.sub(r"\s+", "", lower)
    canonical: list[str] = []
    for concept in concepts:
        normalized = str(concept).strip()
        if not normalized:
            continue
        normalized = WEB_CONCEPT_CANONICAL_ALIASES.get(normalized.lower(), normalized)
        canonical.append(normalized)

    unique = list(dict.fromkeys(canonical))

    diagonalization_svd_compare_query = (
        any(signal in lower for signal in ("compare", "difference", "different", "related", "relate"))
        or any(signal in lower for signal in ("비교", "차이", "관계"))
    ) and (
        any(signal in lower for signal in ("diagonalization", "diagonalisation", "diagonalizable", "대각화"))
        and any(signal in lower for signal in ("svd", "singular value", "특이값", "특잇값"))
    )
    if diagonalization_svd_compare_query:
        return ["diagonalization", "singular value decomposition"]

    if "normal equations" in lower or "normal equation" in lower or "정규방정식" in lower or "정규 방정식" in lower:
        return ["normal equations"]

    diagonalization_formula_query = (
        "diagonalization" in lower
        or "diagonalizable" in lower
        or "대각화" in lower
        or "x d x" in lower
        or "x d x^" in lower
        or "x d x^{-1}" in lower
        or "x d x^-1" in lower
        or "a = x d" in lower
        or "a=xd" in compact
        or "xdx" in compact
    )
    if diagonalization_formula_query and not any(signal in lower for signal in ("svd", "singular value", "특이값", "특잇값")):
        unique = ["diagonalization"] + [
            item
            for item in unique
            if item.lower() not in {"diagonalization", "qr factorization", "singular value decomposition"}
        ]

    rank_nullity_query = "rank-nullity" in lower or "rank nullity" in lower or "널리티" in lower
    if rank_nullity_query:
        unique = ["rank", "kernel", "dimension"] + [
            item
            for item in unique
            if item.lower()
            not in {"rank", "kernel", "dimension", "rank-nullity theorem", "rank nullity theorem", "characteristic polynomial"}
        ]

    explicit_subspace_query = (
        re.search(r"\bsubspace\b", lower)
        or re.search(r"\bsubspaces\b", lower)
        or "부분공간" in lower
        or "부분 공간" in lower
    )
    if explicit_subspace_query and not any(signal in lower for signal in ("orthogonal", "complement", "직교")):
        unique = ["subspace"]

    explicit_dimension_query = "dimension" in lower or "차원" in lower
    if explicit_dimension_query and "rank-nullity" not in lower and "rank nullity" not in lower:
        unique = ["dimension"] + [item for item in unique if item.lower() not in {"dimension", "vector space"}]

    explicit_orthonormal_basis_query = (
        "orthonormal basis" in lower
        or "orthonormal bases" in lower
        or "정규직교 기저" in lower
        or "정규 직교 기저" in lower
    )
    if explicit_orthonormal_basis_query:
        unique = ["orthonormal", "basis"]

    explicit_diagonalization_query = (
        "what is diagonalization" in lower
        or "what is diagonalisation" in lower
        or "diagonalization?" in lower
        or "diagonalisation?" in lower
        or "대각화" in lower
    )
    if explicit_diagonalization_query and not any(signal in lower for signal in ("svd", "singular value", "특이값", "특잇값")):
        unique = ["diagonalization"] + [
            item
            for item in unique
            if item.lower() not in {"diagonalization", "qr factorization", "singular value decomposition"}
        ]

    if "minimal polynomial" in lower or "최소다항식" in lower or "최소 다항식" in lower:
        unique = ["minimal polynomial"] + [
            item for item in unique if item.lower() not in {"minimal polynomial", "characteristic polynomial"}
        ]

    projection_least_squares_query = (
        "least squares" in lower
        and any(signal in lower for signal in ("projection", "projecting", "projected", "column space"))
        and not any(signal in lower for signal in ("qr", "factorization", "factorisation"))
    )
    if projection_least_squares_query:
        unique = ["least squares", "projection"] + [
            item
            for item in unique
            if item.lower() not in {"least squares", "projection", "qr factorization", "normal equations"}
        ]

    qr_least_squares_query = (
        "least squares" in lower
        and ("no exact solution" in lower or "solve" in lower or "qr" in lower or "overdetermined" in lower)
    )
    if qr_least_squares_query and "normal equation" not in lower and not projection_least_squares_query:
        unique = ["QR factorization"] + [item for item in unique if item.lower() not in {"qr factorization", "least squares"}]

    explicit_basis_query = (
        re.search(r"\bbasis\b", lower)
        or re.search(r"\bbases\b", lower)
        or "기저" in lower
    )
    richer_basis_query = any(
        signal in lower
        for signal in (
            "orthonormal",
            "orthogonal",
            "change of basis",
            "eigenvector basis",
        )
    ) or any(signal in compact for signal in ("정규직교", "직교", "기저변환"))
    if explicit_basis_query and not richer_basis_query:
        allowed = {"basis", "span", "linear independence", "dimension"}
        unique = [item for item in unique if item.lower() in allowed]
        if "basis" not in {item.lower() for item in unique}:
            unique.insert(0, "basis")

    return refine_concepts_for_question(unique, question)


def apply_broad_target_overrides(runtime: dict[str, Any], question: str, processed_root: str) -> dict[str, Any]:
    lower = question.lower()
    if "rank-nullity" in lower or "rank nullity" in lower or "널리티" in lower:
        entry = get_seeded_registry(processed_root).get("rank nullity theorem", {})
        sections = [str(item) for item in entry.get("seed_sections", []) or entry.get("sections", [])]
        if sections:
            runtime["expected_section_labels"] = sections[:4]
        runtime["expected_keywords"] = list(
            dict.fromkeys(
                [str(item) for item in runtime.get("expected_keywords", [])]
                + ["rank", "nullity", "dim(X)", "kernel"]
            )
        )
        runtime["expected_source_roles"] = ["textbook"]
    return runtime


@functools.lru_cache(maxsize=2)
def get_generator(model_id: str, dtype: str) -> tuple[Any, Any]:
    return load_generator(model_id, dtype)


@functools.lru_cache(maxsize=4)
def get_alias_mapper(model_id: str, dtype: str) -> LocalConceptMapper:
    return LocalConceptMapper(model_id, dtype=dtype, max_new_tokens=64)


def alias_model_concepts(question: str, dtype: str) -> tuple[list[str], list[str]]:
    concepts: list[str] = []
    raw_outputs: list[str] = []
    for model_id in DEFAULT_ALIAS_MODELS:
        mapper = get_alias_mapper(model_id, dtype)
        model_concepts, raw, _latency = mapper.map_question(question)
        concepts.extend(model_concepts)
        raw_outputs.append(f"{model_id}: {raw}")
    return canonicalize_web_query_concepts(list(dict.fromkeys(concepts)), question), raw_outputs


def runtime_row_for_question(
    question: str,
    mode: str,
    retrieved: list[dict[str, Any]],
    *,
    processed_root: str,
    alias_dtype: str,
) -> dict[str, Any]:
    base = {
        "id": "interactive",
        "task": "qa",
        "intent": "interactive",
        "answerable": True,
        "question": question,
        "evidence": retrieved,
        "selected_evidence": [],
        "v13_answer": "",
    }
    if mode == "localized_registry_query":
        runtime = localized_registry_query_metadata(base)
    elif mode == "query_signal_guard":
        concepts = list(
            dict.fromkeys(
                query_signal_concepts(question)
                + broad_chunk_signal_concepts(question, processed_root)
            )
        )
        runtime = metadata_from_concepts(
            base,
            concepts=canonicalize_web_query_concepts(concepts, question),
            seeded_registry=get_seeded_registry(processed_root),
        )
    elif mode == DEFAULT_ALIAS_MODE:
        signal_concepts = list(
            dict.fromkeys(
                query_signal_concepts(question)
                + broad_chunk_signal_concepts(question, processed_root)
            )
        )
        model_concepts, raw_outputs = alias_model_concepts(question, alias_dtype)
        runtime = metadata_from_concepts(
            base,
            concepts=canonicalize_web_query_concepts(
                list(dict.fromkeys(signal_concepts + model_concepts)),
                question,
            ),
            seeded_registry=get_seeded_registry(processed_root),
        )
        runtime["alias_model_outputs"] = raw_outputs
    elif mode == "registry_query":
        runtime = registry_query_metadata(base)
    else:
        runtime = base
    runtime = apply_broad_target_overrides(runtime, question, processed_root)
    semantic_target = extract_semantic_block_target(question)
    if semantic_target:
        runtime["expected_semantic_block"] = semantic_target
    runtime["id"] = "interactive"
    runtime["task"] = "qa"
    runtime["intent"] = "interactive"
    runtime["answerable"] = True
    runtime["question"] = question
    runtime["evidence"] = retrieved
    runtime["selected_evidence"] = []
    runtime["v13_answer"] = ""
    runtime["metadata_mode"] = mode
    return runtime


def select_web_evidence(
    runtime_row: dict[str, Any],
    *,
    selected_k: int,
    processed_root: str,
    safety_gate: bool = True,
    formula_aware: bool = True,
) -> list[dict[str, Any]]:
    if safety_gate and is_probable_out_of_scope(str(runtime_row.get("question", ""))):
        runtime_row["web_refusal_reason"] = "out_of_scope_guard"
        return []
    if safety_gate:
        target_failure_reason = explicit_target_failure_reason(runtime_row, processed_root)
        if target_failure_reason:
            runtime_row["web_refusal_reason"] = target_failure_reason
            return []
    if safety_gate and runtime_row.get("metadata_mode") != "blind" and not has_runtime_targets(runtime_row):
        runtime_row["web_refusal_reason"] = "no_structured_query_targets"
        return []
    selected = select_targeted_evidence(
        runtime_row,
        selected_k=selected_k,
        processed_root=Path(processed_root),
        chunk_cache=get_chunk_cache(processed_root),
    )
    selected = select_semantic_block_evidence(
        runtime_row,
        selected,
        selected_k=selected_k,
        processed_root=processed_root,
    )
    if runtime_row.get("web_refusal_reason") == "semantic_block_not_found":
        return []
    if isinstance(runtime_row.get("expected_semantic_block"), dict):
        return selected
    if formula_aware:
        return select_formula_aware_evidence(
            runtime_row,
            selected,
            selected_k=selected_k,
            processed_root=processed_root,
        )
    return selected


def extractive_answer(question: str, runtime_row: dict[str, Any], evidence: list[dict[str, Any]]) -> str:
    if not evidence:
        return "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"

    cited = evidence[0]
    concepts = [str(item) for item in runtime_row.get("expected_concepts", [])]
    section = cited.get("section_label")
    title = cited.get("section_title")
    exercise = cited.get("exercise_label")
    role = str(cited.get("source_role") or "")
    snippet = focused_evidence_snippet(question, runtime_row, cited)
    citation = f"[{cited.get('evidence_id')}]"
    concept_text = ", ".join(concepts) if concepts else ""
    semantic_target = runtime_row.get("expected_semantic_block")
    semantic_label = ""
    if isinstance(semantic_target, dict):
        semantic_label = str(semantic_target.get("marker", "")).strip()
    location = f"Section {section} {title or ''}".strip() if section else "the selected evidence"
    explanatory_lead = concept_explanation(concepts, korean=has_korean(question))
    if has_korean(question):
        if semantic_label:
            lead = f"답변: `{semantic_label}`에 대한 근거입니다."
        elif role == "solution_manual" and exercise is not None:
            if concept_text:
                lead = f"답변: {location} Exercise {exercise}의 `{concept_text}` worked solution입니다."
            else:
                lead = f"답변: {location} Exercise {exercise}의 worked solution입니다."
        elif explanatory_lead:
            lead = explanatory_lead
        elif concept_text:
            lead = f"짧은 답: `{concept_text}`입니다."
        else:
            lead = "답변: 선택된 근거에서 확인할 수 있습니다."
        return (
            f"{lead}\n"
            f"근거: {location}. {snippet} {citation}\n"
            f"Citations: {citation}"
        )
    if semantic_label:
        lead = f"Answer: {semantic_label}."
    elif role == "solution_manual" and exercise is not None:
        if concept_text:
            lead = f"Answer: {concept_text}; the worked solution is in {location} Exercise {exercise}."
        else:
            lead = f"Answer: The worked solution is in {location} Exercise {exercise}."
    elif explanatory_lead:
        lead = explanatory_lead
    elif concept_text:
        lead = f"Answer: {concept_text}."
    else:
        lead = "Answer: The selected evidence supports the response."
    return (
        f"{lead}\n"
        f"Evidence: {location}. {snippet} {citation}\n"
        f"Citations: {citation}"
    )


def canonical_generation_sentence(concepts: list[str]) -> str | None:
    concept_set = {str(item).lower() for item in concepts}
    if {"diagonalization", "singular value decomposition"} <= concept_set:
        return (
            "Diagonalization represents a diagonalizable matrix as A = X D X^{-1} "
            "with an invertible matrix X and a diagonal matrix D, while singular value "
            "decomposition writes a matrix using singular values in a rectangular diagonal "
            "Sigma between unitary or orthogonal factors."
        )
    if {"rank", "kernel", "range"} <= concept_set:
        return (
            "Rank-nullity connects these objects by saying the domain dimension equals "
            "rank plus nullity; the kernel determines nullity, and the range determines "
            "rank as the dimension of reachable outputs."
        )
    if "subspace" in concept_set:
        return (
            "A subspace is a subset of a vector space that contains the zero vector, "
            "is closed under addition, and is closed under scalar multiplication."
        )
    if "linear independence" in concept_set:
        return (
            "A list is linearly dependent when one vector can be written as a linear combination "
            "of the others; linear independence means only the trivial linear combination gives zero."
        )
    if "orthonormal" in concept_set and "basis" in concept_set:
        return "An orthonormal basis is a basis whose vectors are mutually orthogonal and each have length one."
    if "normal equations" in concept_set:
        return (
            "The normal equations for the least-squares problem Ax = b are "
            "A^T A x = A^T b, obtained from the condition that the residual b - Ax "
            "is orthogonal to the column space of A."
        )
    if "basis" in concept_set:
        return "A basis is a set of vectors that spans the vector space and is linearly independent."
    if {"kernel", "range"} <= concept_set:
        return (
            "The kernel is the set of input vectors mapped to the zero vector, while "
            "the range is the set of output vectors the linear map can produce."
        )
    if "rank" in concept_set:
        return (
            "The rank-nullity theorem says dim(V) = rank(T) + nullity(T), where nullity "
            "is the dimension of the kernel."
        )
    if "kernel" in concept_set:
        return (
            "The kernel or null space is the set of all input vectors x that a linear map "
            "sends to the zero vector, meaning T(x) = 0."
        )
    if "dimension" in concept_set:
        return "The dimension of a vector space is the number of vectors in any basis for that space."
    if "linear operator" in concept_set:
        return "A linear operator or linear transformation preserves addition and scalar multiplication."
    if "inner product" in concept_set:
        return "An inner product is a scalar-valued pairing on vectors used to define length and orthogonality."
    if "orthogonal complement" in concept_set:
        return "The orthogonal complement is the set of all vectors orthogonal to every vector in a given subspace."
    if "column space" in concept_set:
        return "The column space of a matrix is the span of its columns, which is the range of the associated matrix map."
    if "range" in concept_set:
        return "The range is the set of all output vectors actually produced by a linear map."
    if "multiplicity" in concept_set:
        return (
            "Eigenvalue multiplicity is how often an eigenvalue appears as a root of the "
            "characteristic polynomial, or the dimension of its eigenspace depending on context."
        )
    if {"eigenvalue", "eigenvector"} & concept_set:
        return (
            "An eigenvector is a nonzero vector x such that a linear operator sends it to "
            "a scalar multiple lambda x, and that scalar lambda is the eigenvalue."
        )
    if "gram-schmidt" in concept_set:
        return "The Gram-Schmidt process turns a linearly independent list into an orthogonal or orthonormal list."
    if "qr factorization" in concept_set:
        return "QR factorization writes A as QR and is useful for solving least-squares problems stably."
    if "least squares" in concept_set:
        return "Least squares chooses the vector that minimizes the residual norm, often by projection onto the column space."
    if "minimal polynomial" in concept_set:
        return "The minimal polynomial is the lowest-degree monic polynomial that becomes zero when evaluated at the matrix or operator."
    if "spectral theorem" in concept_set:
        return "The spectral theorem says a real symmetric matrix can be diagonalized using an orthonormal basis of eigenvectors."
    if "singular value decomposition" in concept_set:
        return (
            "Singular value decomposition writes a matrix using singular values in a "
            "rectangular diagonal Sigma together with unitary or orthogonal factors."
        )
    if "diagonalization" in concept_set:
        return (
            "A matrix is diagonalizable when it is similar to a diagonal matrix, meaning "
            "A = X D X^{-1} for an invertible matrix X and a diagonal matrix D."
        )
    if "projection" in concept_set:
        return "A projection maps a vector to its closest component in a chosen subspace."
    return None


def local_model_citation_ids(runtime_row: dict[str, Any], evidence: list[dict[str, Any]]) -> list[str]:
    ids: list[str] = []
    strongest = strongest_evidence_id(runtime_row, evidence)
    if strongest:
        ids.append(strongest)
    primary_sections = [str(item) for item in runtime_row.get("expected_section_labels", []) if str(item).strip()]
    if primary_sections:
        primary = primary_sections[0]
        for item in evidence:
            section = item.get("section_label")
            if section is not None and section_matches(str(section), primary):
                citation_id = str(item.get("evidence_id"))
                if citation_id not in ids:
                    ids.append(citation_id)
                break
    for concept in [str(item).lower() for item in runtime_row.get("expected_concepts", [])]:
        citation_id = concept_supporting_evidence_id(runtime_row, evidence, concept)
        if citation_id and citation_id not in ids:
            ids.append(citation_id)
    return ids


def local_model_citation_line(citation_ids: list[str]) -> str:
    return ", ".join(f"[{citation_id}]" for citation_id in citation_ids)


def asks_for_diagonalization_values(runtime_row: dict[str, Any]) -> bool:
    question = str(runtime_row.get("question", "")).lower()
    compact = re.sub(r"\s+", "", question)
    return (
        ("d and x" in question or "d와 x" in question or "d랑 x" in question)
        or "x d x" in question
        or "x d x^" in question
        or "x d x^{-1}" in question
        or "x d x^-1" in question
        or "a = x d" in question
        or "a=xd" in compact
        or "xdx" in compact
    )


def matrix_literal_from_entries(entries: list[str]) -> str | None:
    if not entries:
        return None
    normalized = [entry.replace("−", "-").strip() for entry in entries if entry.strip()]
    if len(normalized) == 4:
        return f"[[{normalized[0]}, {normalized[1]}], [{normalized[2]}, {normalized[3]}]]"
    if len(normalized) == 9:
        return (
            f"[[{normalized[0]}, {normalized[1]}, {normalized[2]}], "
            f"[{normalized[3]}, {normalized[4]}, {normalized[5]}], "
            f"[{normalized[6]}, {normalized[7]}, {normalized[8]}]]"
        )
    return "[" + ", ".join(normalized) + "]"


def extract_named_matrix(text: str, name: str) -> str | None:
    cleaned = sanitize_display_text(text).replace("−", "-")
    pattern = re.compile(rf"\b{re.escape(name)}\s*=\s*\[\s*(?P<body>[^\]]+?)\s*\]", re.IGNORECASE | re.DOTALL)
    match = pattern.search(cleaned)
    if not match:
        return None
    entries = re.findall(r"-?\d+(?:\.\d+)?", match.group("body"))
    return matrix_literal_from_entries(entries)


def solution_value_template_answer(runtime_row: dict[str, Any], evidence: list[dict[str, Any]]) -> str | None:
    if not asks_for_diagonalization_values(runtime_row):
        return None
    for item in evidence:
        if item.get("source_role") != "solution_manual":
            continue
        text = evidence_text(item)
        d_value = extract_named_matrix(text, "D")
        x_value = extract_named_matrix(text, "X")
        if not d_value or not x_value:
            continue
        citation_id = str(item.get("evidence_id") or "E1")
        section = str(item.get("section_label") or "").strip()
        exercise = str(item.get("exercise_label") or "").strip()
        location = "the selected solution-manual evidence"
        if section and exercise:
            location = f"Section {section} Exercise {exercise}"
        answer = (
            f"Answer: In {location}, A = X D X^{{-1}} with D = {d_value} and X = {x_value}.\n"
            f"Support: The selected solution-manual evidence states the diagonalization; D is a diagonal matrix and X is invertible.\n"
            f"Citations: [{citation_id}]"
        )
        return answer
    return None


def local_model_surface_requirements(concepts: list[str]) -> list[list[str]]:
    concept_set = {str(item).lower() for item in concepts}
    if {"diagonalization", "singular value decomposition"} <= concept_set:
        return [
            ["diagonalization", "diagonalizable"],
            ["singular value decomposition", "svd"],
            ["diagonal"],
            ["invertible"],
            ["singular values", "sigma"],
        ]
    if "normal equations" in concept_set:
        return [["a^t a x = a^t b", "a^tax=a^tb"], ["orthogonal"]]
    if {"rank", "kernel", "range"} <= concept_set:
        return [["rank"], ["nullity"], ["kernel"], ["range"], ["dimension"], ["output", "outputs", "reachable"]]
    if "rank" in concept_set:
        return [["rank"], ["nullity"], ["kernel"]]
    if {"kernel", "range"} <= concept_set:
        return [["kernel"], ["range"], ["zero"], ["output", "produce", "produced"]]
    if "kernel" in concept_set:
        return [["kernel", "null space"], ["zero"], ["vectors", "inputs"]]
    if "qr factorization" in concept_set:
        return [["a as qr", "a = qr", "a=qr"], ["least squares", "least-squares"]]
    if "least squares" in concept_set:
        return [["least squares", "least-squares"], ["residual"], ["projection", "column space"]]
    if "subspace" in concept_set:
        return [["zero vector"], ["addition"], ["scalar multiplication"]]
    if "basis" in concept_set and "orthonormal" not in concept_set:
        return [["basis"], ["span", "spans"], ["linearly independent", "linear independent"]]
    if "orthonormal" in concept_set and "basis" in concept_set:
        return [["orthonormal"], ["basis"], ["orthogonal"], ["length one", "norm one"]]
    if "minimal polynomial" in concept_set:
        return [["minimal polynomial"], ["lowest-degree", "least degree"], ["zero"]]
    if "singular value decomposition" in concept_set:
        return [["singular value decomposition", "svd"], ["singular values"], ["sigma"], ["unitary", "orthogonal"]]
    if "diagonalization" in concept_set:
        return [["diagonal"], ["similar", "a = x d x^{-1}", "a=xdx^{-1}"]]
    if "gram-schmidt" in concept_set:
        return [["gram-schmidt", "gram schmidt"], ["orthogonal", "orthonormal"]]
    return []


def local_model_surface_requirements_for_row(runtime_row: dict[str, Any]) -> list[list[str]]:
    concepts = [str(item) for item in runtime_row.get("expected_concepts", [])]
    question = str(runtime_row.get("question", "")).lower()
    if "qr factorization" in {item.lower() for item in concepts} and not re.search(r"\bqr\b|factorization", question):
        concepts = [item for item in concepts if item.lower() != "qr factorization"]
    if "least squares" in {item.lower() for item in concepts} and any(
        signal in question for signal in ("projection", "projecting", "projected", "column space")
    ):
        concepts = [item for item in concepts if item.lower() != "normal equations"]
    return local_model_surface_requirements(concepts)


def local_model_surface_precise(runtime_row: dict[str, Any], answer: str) -> bool:
    requirements = local_model_surface_requirements_for_row(runtime_row)
    if not requirements:
        return True
    normalized = sanitize_display_text(answer).lower()
    row_concepts = {str(item).lower() for item in runtime_row.get("expected_concepts", [])}
    question = str(runtime_row.get("question", "")).lower()
    if "least squares" in row_concepts and any(
        signal in question for signal in ("projection", "projecting", "projected", "column space")
    ):
        if any(signal in normalized for signal in ("fit a model", "lower-dimensional", "lower dimensional")):
            return False
    if "diagonalization" in row_concepts:
        diagonalization_overclaims = (
            "upper triangular matrix x",
            "upper triangular matrix \\( x",
            "x is upper triangular",
            "x as an upper triangular",
        )
        if any(signal in normalized for signal in diagonalization_overclaims):
            return False
    if "kernel" in row_concepts and not any(
        signal in question for signal in ("trivial", "injective", "one-to-one", "one to one", "invertible")
    ):
        bad_kernel_generalization = (
            "consists entirely of the zero vector",
            "simply the zero vector",
            "the zero vector itself",
            "only the zero vector",
            "null(l) = {0}",
            "null(l)={0}",
            "null(a) = {0}",
            "null(a)={0}",
        )
        if any(signal in normalized for signal in bad_kernel_generalization):
            return False
    compact = re.sub(r"[^a-z0-9^=+\-]+", "", normalized)

    def has(term: str) -> bool:
        term_norm = term.lower()
        term_compact = re.sub(r"[^a-z0-9^=+\-]+", "", term_norm)
        return term_norm in normalized or (bool(term_compact) and term_compact in compact)

    return all(any(has(term) for term in alternatives) for alternatives in requirements)


def local_model_template_answer(runtime_row: dict[str, Any], evidence: list[dict[str, Any]]) -> str | None:
    value_answer = solution_value_template_answer(runtime_row, evidence)
    if value_answer:
        return value_answer
    concepts = [str(item) for item in runtime_row.get("expected_concepts", [])]
    answer = canonical_generation_sentence(concepts)
    if not answer:
        roles = {str(item) for item in runtime_row.get("expected_source_roles", [])}
        exercises = [str(item) for item in runtime_row.get("expected_exercise_labels", []) if str(item).strip()]
        sections = [str(item) for item in runtime_row.get("expected_section_labels", []) if str(item).strip()]
        if "solution_manual" in roles and exercises:
            location = f"Section {sections[0]} " if sections else ""
            answer = f"The selected solution-manual evidence is the worked solution for {location}Exercise {exercises[0]}."
    citation_ids = local_model_citation_ids(runtime_row, evidence)
    if not answer or not citation_ids:
        return None
    cited = set(citation_ids)
    sections = [
        str(item.get("section_label"))
        for item in evidence
        if str(item.get("evidence_id")) in cited and item.get("section_label") is not None
    ]
    support = "The selected evidence provides the relevant textbook support"
    if sections:
        support += f" in Section {', '.join(dict.fromkeys(sections))}"
    support += "."
    return f"Answer: {answer}\nSupport: {support}\nCitations: {local_model_citation_line(citation_ids)}"


def local_model_surface_template_override(
    runtime_row: dict[str, Any],
    evidence: list[dict[str, Any]],
    answer: str,
) -> tuple[str, dict[str, Any]] | None:
    if local_model_surface_precise(runtime_row, answer):
        return None
    package_supported, _missing = evidence_package_verdict(runtime_row, evidence)
    if not package_supported:
        return None
    templated = local_model_template_answer(runtime_row, evidence)
    if not templated:
        return None
    template_verdict = targeted_support_verdict(runtime_row, templated, evidence)
    if template_verdict["verdict"] != "supported":
        return None
    return templated, template_verdict


def template_first_local_model(model_id: str) -> bool:
    """Avoid wasting generation budget on non-instruction, short-context baselines."""
    return str(model_id).lower().strip() in {"gpt2", "openai-community/gpt2"}


def format_local_model_evidence(evidence: list[dict[str, Any]]) -> str:
    blocks = []
    for item in evidence:
        text = " ".join(sanitize_display_text(evidence_text(item)).split())
        if len(text) > 850:
            text = text[:850].rstrip() + "..."
        meta = [
            f"Evidence ID: {item.get('evidence_id')}",
            f"Role: {item.get('source_role')}",
            f"Section: {item.get('section_label')} {item.get('section_title') or ''}".strip(),
        ]
        if item.get("exercise_label") is not None:
            meta.append(f"Exercise: {item.get('exercise_label')}")
        meta.append(f"Text: {text}")
        blocks.append("\n".join(meta))
    return "\n\n".join(blocks) if blocks else "No evidence was selected."


def build_local_model_scaffold_messages(runtime_row: dict[str, Any], evidence: list[dict[str, Any]]) -> list[dict[str, str]]:
    question = str(runtime_row.get("question", ""))
    concepts = [str(item) for item in runtime_row.get("expected_concepts", [])]
    canonical = canonical_generation_sentence(concepts)
    citation_ids = local_model_citation_ids(runtime_row, evidence) or ["E1"]
    citations = local_model_citation_line(citation_ids)
    scaffold = []
    if concepts:
        scaffold.append(f"Canonical concepts: {', '.join(concepts)}")
    if canonical:
        scaffold.append(f"Required answer facts: {canonical}")
    if runtime_row.get("expected_keywords"):
        scaffold.append("Useful evidence keywords: " + ", ".join(str(item) for item in runtime_row["expected_keywords"]))
    scaffold_text = "\n".join(f"- {line}" for line in scaffold) or "- No scaffold available."
    system = (
        "You are LinearAXIOM, a citation-grounded linear algebra tutor. "
        "Use only the selected evidence and the provided structure scaffold. "
        "The scaffold is derived from document structure and query analysis."
    )
    user = (
        f"Question:\n{question}\n\n"
        f"Structure scaffold:\n{scaffold_text}\n\n"
        f"Selected evidence:\n{format_local_model_evidence(evidence)}\n\n"
        "Return exactly three lines:\n"
        "Answer: <one direct sentence using all required answer facts>\n"
        "Support: <one sentence grounded in the selected evidence>\n"
        f"Citations: {citations}\n\n"
        "Rules:\n"
        f"- The final line must be exactly `Citations: {citations}` for supported answers.\n"
        "- Do not write `Citations: none` if the selected evidence supports the scaffold.\n"
        "- If the evidence is insufficient, write exactly:\n"
        "Insufficient retrieved evidence to answer with citation-grounded support.\n"
        "Citations: none\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def scaffolded_local_model_answer(
    *,
    runtime_row: dict[str, Any],
    selected_evidence: list[dict[str, Any]],
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    if not selected_evidence:
        answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
        return {
            "action": "refused_no_selected_evidence",
            "answer": answer,
            "final_verdict": {"verdict": "refusal", "reason": "no selected evidence"},
        }

    value_template = solution_value_template_answer(runtime_row, selected_evidence)
    if value_template:
        value_verdict = targeted_support_verdict(runtime_row, value_template, selected_evidence)
        if value_verdict["verdict"] == "supported":
            return {
                "action": "accepted_after_solution_value_template",
                "answer": sanitize_display_text(value_template),
                "final_verdict": value_verdict,
            }

    raw_answer = generate_answer(
        tokenizer=tokenizer,
        model=model,
        messages=build_local_model_scaffold_messages(runtime_row, selected_evidence),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    raw_verdict = targeted_support_verdict(runtime_row, raw_answer, selected_evidence)
    if raw_verdict["verdict"] == "supported":
        surface_override = local_model_surface_template_override(runtime_row, selected_evidence, raw_answer)
        if surface_override:
            templated, template_verdict = surface_override
            return {
                "action": "accepted_after_surface_precision_template",
                "answer": sanitize_display_text(templated),
                "final_verdict": template_verdict,
            }
        return {
            "action": "accepted_after_scaffold_generation",
            "answer": sanitize_display_text(raw_answer),
            "final_verdict": raw_verdict,
        }

    if raw_verdict["verdict"] == "missing_citation" and not targeted_wrong_pattern(runtime_row, raw_answer):
        citation_ids = local_model_citation_ids(runtime_row, selected_evidence)
        if citation_ids:
            head = raw_answer.split("Citations:", 1)[0].strip()
            repaired = f"{head}\nCitations: {local_model_citation_line(citation_ids)}"
            repaired_verdict = targeted_support_verdict(runtime_row, repaired, selected_evidence)
            if repaired_verdict["verdict"] == "supported":
                surface_override = local_model_surface_template_override(runtime_row, selected_evidence, repaired)
                if surface_override:
                    templated, template_verdict = surface_override
                    return {
                        "action": "accepted_after_surface_precision_template",
                        "answer": sanitize_display_text(templated),
                        "final_verdict": template_verdict,
                    }
                return {
                    "action": "accepted_after_scaffold_citation_repair",
                    "answer": sanitize_display_text(repaired),
                    "final_verdict": repaired_verdict,
                }

    package_supported, _missing = evidence_package_verdict(runtime_row, selected_evidence)
    templated = local_model_template_answer(runtime_row, selected_evidence) if package_supported else None
    if templated:
        template_verdict = targeted_support_verdict(runtime_row, templated, selected_evidence)
        if template_verdict["verdict"] == "supported":
            return {
                "action": "accepted_after_template_scaffold",
                "answer": sanitize_display_text(templated),
                "final_verdict": template_verdict,
            }

    answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
    return {
        "action": "scaffold_generation_failed_rejected",
        "answer": answer,
        "final_verdict": targeted_support_verdict(runtime_row, answer, selected_evidence),
    }


def answer_question(
    question: str,
    answer_mode: str,
    metadata_mode: str,
    model_id: str,
    dtype: str,
    top_k: int,
    selected_k: int,
    max_chars_per_candidate: int,
    max_new_tokens: int,
    temperature: float,
    processed_root: str,
    index_name: str,
) -> tuple[str, str, str, str]:
    started = time.perf_counter()
    top_k = int(top_k)
    selected_k = int(selected_k)
    max_chars_per_candidate = int(max_chars_per_candidate)
    max_new_tokens = int(max_new_tokens)
    temperature = float(temperature)
    if not question.strip():
        return "질문을 입력해 주세요.", "_No evidence._", "_No metadata._", "status: empty question"

    retriever = get_retriever(processed_root, index_name)
    retrieved = retriever.search(question, top_k=top_k, max_chars=max_chars_per_candidate)
    runtime_row = runtime_row_for_question(
        question,
        metadata_mode,
        retrieved,
        processed_root=processed_root,
        alias_dtype=dtype,
    )
    selected = select_web_evidence(
        runtime_row,
        selected_k=selected_k,
        processed_root=processed_root,
    )

    if answer_mode == "Evidence-only":
        answer = extractive_answer(question, runtime_row, selected)
        action = "evidence_only"
        verdict = "not_run"
    else:
        if not selected:
            answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
            action = "refused_no_selected_evidence"
            verdict = "refusal"
        else:
            if template_first_local_model(model_id):
                package_supported, _missing = evidence_package_verdict(runtime_row, selected)
                templated = local_model_template_answer(runtime_row, selected) if package_supported else None
                template_verdict = targeted_support_verdict(runtime_row, templated, selected) if templated else None
                if templated and template_verdict and template_verdict["verdict"] == "supported":
                    answer = sanitize_display_text(templated)
                    action = "accepted_after_template_first_scaffold"
                    verdict = str(template_verdict["verdict"])
                else:
                    answer = "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none"
                    action = "template_first_scaffold_failed_rejected"
                    verdict = "unsupported"
            else:
                tokenizer, model = get_generator(model_id, dtype)
                result = scaffolded_local_model_answer(
                    runtime_row=runtime_row,
                    selected_evidence=selected,
                    tokenizer=tokenizer,
                    model=model,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
                answer = str(result["answer"])
                action = str(result["action"])
                verdict = str(result["final_verdict"]["verdict"])

    citation_error = strict_citation_error(answer, selected)
    elapsed = time.perf_counter() - started
    status = [
        f"status: {action}",
        f"verdict: {verdict}",
        f"selected_evidence: {len(selected)}",
        f"latency_sec: {elapsed:.2f}",
    ]
    if runtime_row.get("web_refusal_reason"):
        status.append(f"web_refusal_reason: {runtime_row['web_refusal_reason']}")
    if runtime_row.get("alias_model_outputs"):
        status.append("alias_mapper: qwen_0.5b+1.5b")
    if citation_error:
        status.append(f"citation_warning: {citation_error}")
    return answer, evidence_markdown(selected), metadata_markdown(runtime_row, retrieved), "\n".join(status)


def build_demo(
    *,
    processed_root: str,
    index_name: str,
    default_model: str,
) -> Any:
    import gradio as gr

    with gr.Blocks(title="LinearAXIOM") as demo:
        gr.Markdown(
            "# LinearAXIOM\n"
            "Structure-aware, citation-grounded RAG over the linear algebra textbook and solution manual."
        )
        with gr.Row():
            with gr.Column(scale=2):
                question = gr.Textbox(
                    label="Question",
                    lines=4,
                    placeholder="예: 실대칭 행렬이 직교정규 고유벡터 basis로 대각화된다는 정리는 무엇인가?",
                )
                with gr.Row():
                    answer_mode = gr.Radio(
                        ["Evidence-only", "Local model"],
                        label="Answer mode",
                        value="Evidence-only",
                    )
                    metadata_mode = gr.Radio(
                        [DEFAULT_ALIAS_MODE, "query_signal_guard", "localized_registry_query", "registry_query", "blind"],
                        label="Query structure mode",
                        value=DEFAULT_ALIAS_MODE,
                    )
                with gr.Accordion("Advanced", open=False):
                    model_id = gr.Dropdown(
                        list(DEFAULT_MODELS),
                        label="Local model",
                        value=default_model,
                        allow_custom_value=True,
                    )
                    dtype = gr.Dropdown(["auto", "float16", "bfloat16", "float32"], label="dtype", value="float16")
                    top_k = gr.Slider(1, 10, value=5, step=1, label="Initial retrieval top-k")
                    selected_k = gr.Slider(1, 5, value=3, step=1, label="Verifier-selected evidence k")
                    max_chars = gr.Slider(300, 2400, value=1400, step=100, label="Max chars per retrieval candidate")
                    max_new_tokens = gr.Slider(64, 512, value=230, step=16, label="Max new tokens")
                    temperature = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Temperature")
                    root = gr.Textbox(label="Processed root", value=processed_root)
                    index = gr.Textbox(label="Search index", value=index_name)
                submit = gr.Button("Ask", variant="primary")
            with gr.Column(scale=2):
                answer = gr.Markdown(label="Answer")
                status = gr.Textbox(label="Status", lines=5)
        with gr.Tabs():
            with gr.Tab("Evidence"):
                evidence = gr.Markdown()
            with gr.Tab("Pipeline Metadata"):
                metadata = gr.Markdown()

        examples = [
            ["실대칭 행렬이 직교정규 고유벡터 basis로 대각화된다는 정리는 무엇인가?"],
            ["Find the worked solution in Section 4.6 Exercise 2 that reports A = X D X^{-1}."],
            ["What are the normal equations derived from A^T(b - Ax)=0?"],
        ]
        gr.Examples(examples=examples, inputs=[question])
        submit.click(
            answer_question,
            inputs=[
                question,
                answer_mode,
                metadata_mode,
                model_id,
                dtype,
                top_k,
                selected_k,
                max_chars,
                max_new_tokens,
                temperature,
                root,
                index,
            ],
            outputs=[answer, evidence, metadata, status],
            queue=False,
        )
    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the LinearAXIOM interactive web app.")
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--model-id", default=DEFAULT_MODELS[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    demo = build_demo(
        processed_root=args.processed_root,
        index_name=args.index_name,
        default_model=args.model_id,
    )
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
