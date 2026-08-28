from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import (
    LOCALIZED_REGISTRY_QUERY_HINTS,
    REGISTRY_QUERY_HINTS,
    disambiguate_query_concepts,
    evidence_package_verdict,
    localized_registry_query_metadata,
)
from axiom.parser_assisted_registry_experiment import build_seeded_parser_registry, runtime_metadata_for_mode
from axiom.routed_retrieval_experiment import extract_section_exercise
from axiom.targeted_broad_retry_experiment import load_chunk_cache, select_targeted_evidence


DEFAULT_MODELS = ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct")
DEFAULT_EVAL_SET = "axiom/data/eval_sets/linear_algebra_v37_multilingual_retrieval_v0.jsonl"
DEFAULT_UNSUPPORTED_SET = "axiom/data/eval_sets/linear_algebra_v37_multilingual_unsupported_v0.jsonl"
DEFAULT_PROCESSED_ROOT = "axiom/runs/linear_axiom_v46_real_parser_registry_stress/processed/pypdf_inline"


CONCEPT_ALIASES = {
    "cayley hamilton theorem": "Cayley-Hamilton theorem",
    "cholesky factorization": "Cholesky factorization",
    "characteristic polynomial": "characteristic polynomial",
    "determinant": "determinant",
    "diagonalization": "diagonalization",
    "diagonalisation": "diagonalization",
    "eigenvalue": "eigenvalue",
    "eigenvector": "eigenvector",
    "gram schmidt": "gram-schmidt",
    "gram-schmidt": "gram-schmidt",
    "kernel": "kernel",
    "linear independence": "linear independence",
    "minimal polynomial": "minimal polynomial",
    "normal matrix": "normal matrix",
    "normal equations": "normal equations",
    "orthogonal complement": "orthogonal complement",
    "orthogonal_complement": "orthogonal complement",
    "projection": "projection",
    "qr factorization": "QR factorization",
    "range": "range",
    "singular value decomposition": "singular value decomposition",
    "spectral theorem": "spectral theorem",
    "subspace": "subspace",
}
CANONICAL_CONCEPTS = sorted(REGISTRY_QUERY_HINTS.keys())
MODEL_CONCEPTS = sorted({CONCEPT_ALIASES[key] for key in CONCEPT_ALIASES})


QUERY_SIGNAL_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "eigenvalue",
        (
            r"\beigenvalues?\b",
            r"고유값",
        ),
    ),
    (
        "eigenvector",
        (
            r"\beigenvectors?\b",
            r"고유벡터",
        ),
    ),
    (
        "diagonalization",
        (
            r"p\^?\{-?1\}\s*a\s*p",
            r"p\^-?1\s*a\s*p",
            r"x\s*d\s*x\^?\{-?1\}",
            r"x\s*d\s*x\^-?1",
            r"대각행렬",
            r"비슷해",
        ),
    ),
    (
        "characteristic polynomial",
        (
            r"det\s*\(\s*[a-z]\s*i\s*-\s*a\s*\)",
            r"det\s*\(\s*[a-z]i\s*-\s*a\s*\)",
            r"고유값을\s*구",
            r"방정식.*다항식",
        ),
    ),
    (
        "normal equations",
        (
            r"normal\s+equations?",
            r"a\^t\s*a\s*x\s*=\s*a\^t\s*b",
            r"a\^t\s*a",
            r"a\^t\s*b",
            r"잔차",
            r"column space",
        ),
    ),
    (
        "minimal polynomial",
        (
            r"monic polynomial",
            r"least degree",
            r"차수가\s*가장\s*낮",
            r"대입하면\s*0",
        ),
    ),
    (
        "subspace",
        (
            r"\bsubspaces?\b",
            r"부분\s*공간",
            r"덧셈.*스칼라",
            r"스칼라.*덧셈",
            r"닫혀",
            r"부분집합",
        ),
    ),
    (
        "basis",
        (
            r"\bbasis\b",
            r"\bbases\b",
            r"기저",
            r"span(?:ning)?.*independent",
            r"independent.*span(?:ning)?",
        ),
    ),
    (
        "dimension",
        (
            r"\bdimensions?\b",
            r"차원",
        ),
    ),
    (
        "linear independence",
        (
            r"linear\s+independence",
            r"linearly\s+independent",
            r"linearly\s+dependent",
            r"linear\s+combination\s+of\s+the\s+others",
            r"선형\s*독립",
            r"선형\s*종속",
        ),
    ),
    (
        "determinant",
        (
            r"열\s*두\s*개",
            r"부호가\s*바뀌",
            r"종속이면\s*0",
            r"스칼라\s*함수",
        ),
    ),
)


def load_rows(eval_set: Path, unsupported_set: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(eval_set) + read_jsonl(unsupported_set)
    for row in rows:
        row["eval_dataset"] = "korean_mixed"
    return rows


def normalize_name(text: str) -> str:
    text = text.strip().lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9+\- ]+", " ", text)
    return " ".join(text.split())


def parse_model_concepts(output: str) -> list[str]:
    concepts: list[str] = []
    try:
        parsed = json.loads(output)
        if isinstance(parsed, str):
            parsed = [parsed]
        if isinstance(parsed, list):
            for item in parsed:
                name = CONCEPT_ALIASES.get(normalize_name(str(item)))
                if name:
                    concepts.append(name)
    except json.JSONDecodeError:
        pass

    lower = output.lower().replace("_", " ")
    for alias, concept in CONCEPT_ALIASES.items():
        if re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", lower):
            concepts.append(concept)
    return disambiguate_query_concepts(list(dict.fromkeys(concepts)))


def refine_concepts_for_question(concepts: list[str], question: str) -> list[str]:
    unique = list(dict.fromkeys(concepts))
    concept_set = set(unique)
    lower = question.lower()
    compact = re.sub(r"\s+", "", lower)
    suppressions: set[str] = set()

    if "diagonalization" in concept_set and (
        re.search(r"p\^?\{-?1\}ap", compact)
        or re.search(r"x\s*d\s*x\^?\{-?1\}", lower)
        or "대각행렬" in lower
    ):
        suppressions.update({"Cholesky factorization", "orthogonal complement", "singular value decomposition"})
    if "singular value decomposition" in concept_set and (
        "svd" in lower
        or "sigma" in lower
        or "singular value" in lower
        or "unitary matrices" in lower
        or "rectangular diagonal" in lower
        or "v^*" in lower
        or "v transpose" in lower
        or "특이값" in lower
        or "특잇값" in lower
    ):
        suppressions.add("diagonalization")
    if "projection" in concept_set and (
        "오차" in lower
        or "가깝" in lower
        or "최적 근사" in lower
        or "best approximation" in lower
        or "v-w" in compact
        or "v−w" in compact
    ):
        suppressions.update(
            {
                "eigenvector",
                "subspace",
                "normal equations",
                "normal matrix",
                "orthogonal complement",
                "gram-schmidt",
            }
        )
    if "orthogonal complement" in concept_set and (
        "orthogonal complement" in lower
        or "s perp" in lower
        or "s^perp" in lower
        or "직교여공간" in lower
        or "직교 여공간" in lower
    ):
        suppressions.update(
            {
                "normal equations",
                "normal matrix",
                "projection",
                "gram-schmidt",
                "spectral theorem",
                "basis",
            }
        )
    if "linear independence" in concept_set and (
        "linearly dependent" in lower
        or "linearly independent" in lower
        or "linear independence" in lower
        or "선형종속" in lower
        or "선형 종속" in lower
        or "선형독립" in lower
        or "선형 독립" in lower
    ):
        suppressions.update({"determinant", "eigenvalue", "eigenvector"})
    if "determinant" in concept_set and (
        "determinant" in lower
        or "det(" in lower
        or "행렬식" in lower
    ):
        suppressions.update({"kernel", "diagonalization", "linear independence"})
    if "orthonormal" in concept_set and ("orthonormal basis" in lower or "정규직교" in lower):
        suppressions.update({"normal matrix", "gram-schmidt", "spectral theorem", "QR factorization"})
    if "column space" in concept_set and ("column space" in lower or "열공간" in lower):
        suppressions.update({"normal equations", "projection", "QR factorization"})
    if "invertible" in concept_set and ("invertible" in lower or "nonsingular" in lower or "가역" in lower):
        suppressions.update({"diagonalization", "singular value decomposition"})
    if "gram-schmidt" in concept_set and (
        "gram-schmidt" in lower
        or "gram schmidt" in lower
        or "orthogonal or orthonormal" in lower
        or "orthonormal list" in lower
        or "orthogonal list" in lower
        or "직교화" in lower
        or "정규직교" in lower
    ):
        suppressions.update(
            {
                "normal matrix",
                "normal equations",
                "orthogonal complement",
                "projection",
                "spectral theorem",
                "eigenvalue",
                "eigenvector",
            }
        )
    if "spectral theorem" in concept_set and ("대칭" in lower or "symmetric" in lower):
        suppressions.update(
            {
                "Cholesky factorization",
                "diagonalization",
                "eigenvector",
                "normal matrix",
                "gram-schmidt",
                "singular value decomposition",
            }
        )
    if "Cholesky factorization" in concept_set and (
        "r^t r" in lower or "양의 정부호" in lower or "positive definite" in lower
    ):
        suppressions.add("QR factorization")
    if "QR factorization" in concept_set and (
        "qr" in lower
        or "orthogonal q" in lower
        or "upper triangular r" in lower
        or ("least squares" in lower and "q" in lower and "r" in lower)
    ):
        suppressions.update(
            {
                "normal equations",
                "Cholesky factorization",
                "gram-schmidt",
                "projection",
                "orthogonal complement",
            }
        )
    if "normal equations" in concept_set and (
        "normal equation" in lower
        or "a^t a" in lower
        or "a^ta" in compact
        or "잔차" in lower
    ):
        suppressions.update({"QR factorization", "characteristic polynomial", "normal matrix"})
    if "minimal polynomial" in concept_set and (
        "monic polynomial" in lower or "least degree" in lower or "차수가 가장" in lower
    ):
        suppressions.update({"characteristic polynomial", "Cholesky factorization"})
    if {"eigenvalue", "eigenvector"} & concept_set and (
        "what are eigen" in lower
        or "eigenvalues and eigenvectors" in lower
        or "eigenvalue and eigenvector" in lower
        or "고유값" in lower
        or "고유벡터" in lower
    ):
        suppressions.update({"characteristic polynomial", "spectral theorem", "diagonalization"})
    if "subspace" in concept_set and (
        "닫혀" in lower
        or "스칼라곱" in lower
        or "closed under" in lower
        or ("contain zero" in lower and "scalar multiplication" in lower)
        or "what a subspace is" in lower
        or "what is a subspace" in lower
        or "explain what a subspace" in lower
        or "subspace is" in lower
    ):
        suppressions.update({"orthogonal complement", "kernel", "projection"})
    if "determinant" in concept_set and ("부호" in lower or "열 두" in lower or "columns are swapped" in lower):
        suppressions.update({"characteristic polynomial", "Cholesky factorization", "kernel", "linear independence"})
    if "linear independence" in concept_set and (
        "linear combination of the others" in lower
        or "one vector" in lower and "linear combination" in lower
        or "나머지" in lower and "선형결합" in lower
    ):
        suppressions.update({"eigenvalue", "eigenvector"})
    if {"kernel", "range"} <= concept_set and ("도달" in lower or "outputs" in lower):
        suppressions.discard("range")

    return disambiguate_query_concepts([concept for concept in unique if concept not in suppressions])


def query_term_matches(term: str, *, normalized_question: str, lower_question: str) -> bool:
    term = str(term).strip()
    if not term:
        return False
    normalized_term = normalize_name(term)
    if len(normalized_term) >= 3 and normalized_term in normalized_question:
        return True
    lower_term = term.lower()
    has_non_ascii = any(ord(char) > 127 for char in lower_term)
    return has_non_ascii and len(lower_term) >= 2 and lower_term in lower_question


def query_signal_concepts(question: str) -> list[str]:
    normalized = normalize_name(question)
    lower = question.lower()
    concepts: list[str] = []
    for concept, hint in LOCALIZED_REGISTRY_QUERY_HINTS.items():
        terms = tuple(hint.get("aliases", ())) + tuple(hint.get("keywords", ()))
        if any(query_term_matches(str(term), normalized_question=normalized, lower_question=lower) for term in terms):
            concepts.append(concept)

    compact = re.sub(r"\s+", "", lower)
    for concept, patterns in QUERY_SIGNAL_RULES:
        if any(re.search(pattern, lower) or re.search(pattern, compact) for pattern in patterns):
            concepts.append(concept)
    return refine_concepts_for_question(list(dict.fromkeys(concepts)), question)


def metadata_from_concepts(
    row: dict[str, Any],
    *,
    concepts: list[str],
    seeded_registry: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    runtime = dict(row)
    for field in (
        "expected_concepts",
        "expected_keywords",
        "expected_section_labels",
        "expected_source_roles",
        "expected_exercise_labels",
    ):
        runtime[field] = []

    explicit_section, explicit_exercise = extract_section_exercise(str(row.get("question", "")))
    sections: list[str] = []
    roles: list[str] = []
    keywords: list[str] = []
    if explicit_section:
        sections.append(explicit_section)
    for concept in concepts:
        entry = seeded_registry.get(concept, {})
        sections.extend(str(item) for item in entry.get("seed_sections", []))
        sections.extend(str(item) for item in entry.get("sections", [])[:4])
        roles.extend(str(item) for item in entry.get("roles", [])[:2])
        keywords.extend([concept] + [str(item) for item in entry.get("aliases", [])[:8]])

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


def build_prompt(question: str) -> list[dict[str, str]]:
    descriptions = []
    for concept in CANONICAL_CONCEPTS:
        hint = REGISTRY_QUERY_HINTS[concept]
        aliases = ", ".join(str(item) for item in hint.get("aliases", ())[:4])
        keywords = ", ".join(str(item) for item in hint.get("keywords", ())[:4])
        descriptions.append(f"- {concept}: aliases [{aliases}], keywords [{keywords}]")
    concept_block = "\n".join(descriptions)
    return [
        {
            "role": "system",
            "content": (
                "You map Korean or English linear-algebra questions to canonical concept names. "
                "Use only the provided concept descriptions. If no concept matches, return []. "
                "Return only a JSON array of concept names."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Concept descriptions:\n{concept_block}\n\n"
                f"Question: {question}\n"
                "JSON array:"
            ),
        },
    ]


class LocalConceptMapper:
    def __init__(self, model_id: str, dtype: str, max_new_tokens: int) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        dtype_map = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            local_files_only=True,
            torch_dtype=dtype_map[dtype],
            device_map="auto",
        )
        self.load_sec = time.perf_counter() - started

    def map_question(self, question: str) -> tuple[list[str], str, float]:
        import torch

        messages = build_prompt(question)
        if getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = "\n\n".join(f"{row['role']}: {row['content']}" for row in messages)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        first_device = next(self.model.parameters()).device
        inputs = {key: value.to(first_device) for key, value in inputs.items()}
        started = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - started
        new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return refine_concepts_for_question(parse_model_concepts(raw), question), raw, elapsed


def evaluate_runtime_rows(
    *,
    mode: str,
    rows: list[dict[str, Any]],
    processed_root: Path,
    seeded_registry: dict[str, dict[str, Any]],
    model_predictions: dict[str, dict[str, Any]] | None = None,
    selected_k: int,
) -> list[dict[str, Any]]:
    chunk_cache = load_chunk_cache(processed_root)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        if mode == "seeded_parser_validated":
            runtime = runtime_metadata_for_mode(
                row,
                mode="seeded_parser_validated",
                naive_registry={},
                phrase_registry={},
                seeded_registry=seeded_registry,
                threshold=0.9,
            )
            raw_model_output = ""
            mapper_latency_sec = 0.0
        elif mode == "localized_registry_query":
            runtime = localized_registry_query_metadata(row)
            raw_model_output = ""
            mapper_latency_sec = 0.0
        else:
            assert model_predictions is not None
            prediction = model_predictions[str(row["id"])]
            runtime = metadata_from_concepts(row, concepts=prediction["concepts"], seeded_registry=seeded_registry)
            raw_model_output = prediction["raw_output"]
            mapper_latency_sec = float(prediction["latency_sec"])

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
                "question": row.get("question"),
                "raw_model_output": raw_model_output,
                "mapper_latency_sec": mapper_latency_sec,
                "runtime_concepts": runtime.get("expected_concepts", []),
                "runtime_sections": runtime.get("expected_section_labels", []),
                "runtime_roles": runtime.get("expected_source_roles", []),
                "runtime_exercises": runtime.get("expected_exercise_labels", []),
                "selected_chunk_ids": [item.get("chunk_id") for item in evidence],
                "selected_sections": [item.get("section_label") for item in evidence],
                "selected_roles": [item.get("source_role") for item in evidence],
                "evidence_package_supported": supported,
                "evidence_package_missing": missing,
            }
        )
    return outputs


def evaluate_hybrid_rows(
    *,
    mode: str,
    rows: list[dict[str, Any]],
    processed_root: Path,
    seeded_registry: dict[str, dict[str, Any]],
    model_predictions: dict[str, dict[str, Any]],
    selected_k: int,
) -> list[dict[str, Any]]:
    chunk_cache = load_chunk_cache(processed_root)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        deterministic = runtime_metadata_for_mode(
            row,
            mode="seeded_parser_validated",
            naive_registry={},
            phrase_registry={},
            seeded_registry=seeded_registry,
            threshold=0.9,
        )
        prediction = model_predictions[str(row["id"])]
        if deterministic.get("expected_concepts"):
            runtime = deterministic
            used_model = False
        else:
            runtime = metadata_from_concepts(row, concepts=prediction["concepts"], seeded_registry=seeded_registry)
            used_model = True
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
                "question": row.get("question"),
                "raw_model_output": prediction["raw_output"] if used_model else "",
                "mapper_latency_sec": float(prediction["latency_sec"]) if used_model else 0.0,
                "runtime_concepts": runtime.get("expected_concepts", []),
                "runtime_sections": runtime.get("expected_section_labels", []),
                "runtime_roles": runtime.get("expected_source_roles", []),
                "runtime_exercises": runtime.get("expected_exercise_labels", []),
                "selected_chunk_ids": [item.get("chunk_id") for item in evidence],
                "selected_sections": [item.get("section_label") for item in evidence],
                "selected_roles": [item.get("source_role") for item in evidence],
                "evidence_package_supported": supported,
                "evidence_package_missing": missing,
            }
        )
    return outputs


def evaluate_merged_hybrid_rows(
    *,
    mode: str,
    rows: list[dict[str, Any]],
    processed_root: Path,
    seeded_registry: dict[str, dict[str, Any]],
    model_predictions: dict[str, dict[str, Any]],
    selected_k: int,
) -> list[dict[str, Any]]:
    chunk_cache = load_chunk_cache(processed_root)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        deterministic = runtime_metadata_for_mode(
            row,
            mode="seeded_parser_validated",
            naive_registry={},
            phrase_registry={},
            seeded_registry=seeded_registry,
            threshold=0.9,
        )
        prediction = model_predictions[str(row["id"])]
        concepts = list(deterministic.get("expected_concepts", [])) + list(prediction["concepts"])
        runtime = metadata_from_concepts(
            row,
            concepts=refine_concepts_for_question(list(dict.fromkeys(str(item) for item in concepts)), str(row.get("question", ""))),
            seeded_registry=seeded_registry,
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
                "question": row.get("question"),
                "raw_model_output": prediction["raw_output"],
                "mapper_latency_sec": float(prediction["latency_sec"]),
                "runtime_concepts": runtime.get("expected_concepts", []),
                "runtime_sections": runtime.get("expected_section_labels", []),
                "runtime_roles": runtime.get("expected_source_roles", []),
                "runtime_exercises": runtime.get("expected_exercise_labels", []),
                "selected_chunk_ids": [item.get("chunk_id") for item in evidence],
                "selected_sections": [item.get("section_label") for item in evidence],
                "selected_roles": [item.get("source_role") for item in evidence],
                "evidence_package_supported": supported,
                "evidence_package_missing": missing,
            }
        )
    return outputs


def summarize(rows: list[dict[str, Any]], mode: str, model_load_sec: float = 0.0) -> dict[str, Any]:
    selected = [row for row in rows if row["mode"] == mode]
    answerable = [row for row in selected if row["answerable"]]
    unsupported = [row for row in selected if not row["answerable"]]
    supported = [row for row in answerable if row["evidence_package_supported"]]
    unsupported_empty = [row for row in unsupported if not row["selected_chunk_ids"]]
    concept_coverage = [row for row in answerable if row["runtime_concepts"]]
    concept_exact = [
        row
        for row in answerable
        if set(str(item) for item in row["runtime_concepts"])
        == set(str(item) for item in next(src for src in selected if src["id"] == row["id"]).get("runtime_concepts", []))
    ]
    failed = [row for row in answerable if not row["evidence_package_supported"]]
    missing_counter = Counter(reason for row in failed for reason in row["evidence_package_missing"])
    latencies = [float(row["mapper_latency_sec"]) for row in selected if float(row["mapper_latency_sec"]) > 0]
    return {
        "mode": mode,
        "row_count": len(selected),
        "answerable_count": len(answerable),
        "runtime_concept_coverage": len(concept_coverage) / len(answerable) if answerable else 0.0,
        "evidence_package_supported_rate": len(supported) / len(answerable) if answerable else 0.0,
        "unsupported_empty_selection_rate": len(unsupported_empty) / len(unsupported) if unsupported else 0.0,
        "avg_selected": statistics.mean(len(row["selected_chunk_ids"]) for row in selected) if selected else 0.0,
        "avg_mapper_latency_sec": statistics.mean(latencies) if latencies else 0.0,
        "model_load_sec": model_load_sec,
        "missing_reasons": dict(missing_counter),
        "failed_answerable_ids": [str(row["id"]) for row in failed],
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Unsupported eval set: `{experiment['unsupported_eval_set']}`",
        "",
        "## Summary",
        "",
        "| Mode | Runtime concept | Evidence support | Unsupported empty | Avg mapper sec | Load sec | Failed answerable |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {mode} | {runtime_concept_coverage:.3f} | {evidence_package_supported_rate:.3f} | "
            "{unsupported_empty_selection_rate:.3f} | {avg_mapper_latency_sec:.2f} | {model_load_sec:.2f} | {failed_answerable_ids} |".format(
                **row
            )
        )
    lines.extend(["", "## Model Outputs", ""])
    for row in experiment["rows"]:
        if row["raw_model_output"]:
            lines.append(
                f"- `{row['mode']}` `{row['id']}` concepts={row['runtime_concepts']} raw={row['raw_model_output']!r}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate automatic localized alias induction with free local models.")
    parser.add_argument("--processed-root", default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--unsupported-eval-set", default=DEFAULT_UNSUPPORTED_SET)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--include-query-signal", action="store_true")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v47_localized_alias_induction")
    parser.add_argument("--experiment-id", default="linear_axiom_v47_localized_alias_induction")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    rows = load_rows(Path(args.eval_set), Path(args.unsupported_eval_set))
    parser_chunks = read_jsonl(processed_root / "linear_algebra_solution_v0" / "chunks.jsonl")
    seeded_registry = build_seeded_parser_registry(parser_chunks)

    all_rows: list[dict[str, Any]] = []
    model_load_times: dict[str, float] = {}
    baseline_rows = evaluate_runtime_rows(
        mode="seeded_parser_validated",
        rows=rows,
        processed_root=processed_root,
        seeded_registry=seeded_registry,
        selected_k=args.selected_k,
    )
    localized_rows = evaluate_runtime_rows(
        mode="localized_registry_query",
        rows=rows,
        processed_root=processed_root,
        seeded_registry=seeded_registry,
        selected_k=args.selected_k,
    )
    all_rows.extend(baseline_rows)
    all_rows.extend(localized_rows)

    query_signal_predictions: dict[str, dict[str, Any]] = {}
    if args.include_query_signal:
        for row in rows:
            concepts = query_signal_concepts(str(row.get("question", "")))
            query_signal_predictions[str(row["id"])] = {
                "concepts": concepts,
                "raw_output": "query_signal: " + json.dumps(concepts, ensure_ascii=False),
                "latency_sec": 0.0,
            }
        all_rows.extend(
            evaluate_runtime_rows(
                mode="query_signal_guard",
                rows=rows,
                processed_root=processed_root,
                seeded_registry=seeded_registry,
                model_predictions=query_signal_predictions,
                selected_k=args.selected_k,
            )
        )

    all_model_predictions: dict[str, dict[str, dict[str, Any]]] = {}
    for model_id in args.models:
        mapper = LocalConceptMapper(model_id, dtype=args.dtype, max_new_tokens=args.max_new_tokens)
        model_load_times[model_id] = mapper.load_sec
        predictions: dict[str, dict[str, Any]] = {}
        for row in rows:
            concepts, raw, latency = mapper.map_question(str(row.get("question", "")))
            predictions[str(row["id"])] = {
                "concepts": concepts,
                "raw_output": raw,
                "latency_sec": latency,
            }
        all_model_predictions[model_id] = predictions
        mode = "model_alias_" + model_id.replace("/", "__")
        all_rows.extend(
            evaluate_runtime_rows(
                mode=mode,
                rows=rows,
                processed_root=processed_root,
                seeded_registry=seeded_registry,
                model_predictions=predictions,
                selected_k=args.selected_k,
            )
        )
        hybrid_mode = "hybrid_seeded_model_alias_" + model_id.replace("/", "__")
        all_rows.extend(
            evaluate_hybrid_rows(
                mode=hybrid_mode,
                rows=rows,
                processed_root=processed_root,
                seeded_registry=seeded_registry,
                model_predictions=predictions,
                selected_k=args.selected_k,
            )
        )

    union_mode = ""
    if len(all_model_predictions) > 1:
        union_mode = "hybrid_seeded_model_alias_union"
        union_predictions: dict[str, dict[str, Any]] = {}
        query_signal_union_predictions: dict[str, dict[str, Any]] = {}
        for row in rows:
            concepts: list[str] = []
            raw_parts: list[str] = []
            latency = 0.0
            for model_id, predictions in all_model_predictions.items():
                prediction = predictions[str(row["id"])]
                concepts.extend(str(item) for item in prediction["concepts"])
                raw_parts.append(f"{model_id}: {prediction['raw_output']}")
                latency += float(prediction["latency_sec"])
            union_predictions[str(row["id"])] = {
                "concepts": refine_concepts_for_question(list(dict.fromkeys(concepts)), str(row.get("question", ""))),
                "raw_output": " | ".join(raw_parts),
                "latency_sec": latency,
            }
            if args.include_query_signal:
                signal_concepts = list(query_signal_predictions[str(row["id"])]["concepts"])
                query_signal_union_predictions[str(row["id"])] = {
                    "concepts": refine_concepts_for_question(
                        list(dict.fromkeys(signal_concepts + concepts)),
                        str(row.get("question", "")),
                    ),
                    "raw_output": query_signal_predictions[str(row["id"])]["raw_output"] + " | " + " | ".join(raw_parts),
                    "latency_sec": latency,
                }
        all_rows.extend(
            evaluate_hybrid_rows(
                mode=union_mode,
                rows=rows,
                processed_root=processed_root,
                seeded_registry=seeded_registry,
                model_predictions=union_predictions,
                selected_k=args.selected_k,
            )
        )
        if args.include_query_signal:
            all_rows.extend(
                evaluate_merged_hybrid_rows(
                    mode="hybrid_query_signal_model_alias_union",
                    rows=rows,
                    processed_root=processed_root,
                    seeded_registry=seeded_registry,
                    model_predictions=query_signal_union_predictions,
                    selected_k=args.selected_k,
                )
            )

    modes = ["seeded_parser_validated", "localized_registry_query"]
    if args.include_query_signal:
        modes.append("query_signal_guard")
    modes += [
        "model_alias_" + model_id.replace("/", "__") for model_id in args.models
    ] + [
        "hybrid_seeded_model_alias_" + model_id.replace("/", "__") for model_id in args.models
    ]
    if union_mode:
        modes.append(union_mode)
        if args.include_query_signal:
            modes.append("hybrid_query_signal_model_alias_union")
    summaries = [
        summarize(
            all_rows,
            mode,
            model_load_sec=model_load_times.get(mode.removeprefix("model_alias_").replace("__", "/"), 0.0),
        )
        for mode in modes
    ]
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "processed_root": str(processed_root),
        "eval_set": args.eval_set,
        "unsupported_eval_set": args.unsupported_eval_set,
        "models": args.models,
        "selected_k": args.selected_k,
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
