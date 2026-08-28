from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from axiom.generation_experiment import section_matches
from axiom.io import read_jsonl, write_jsonl
from axiom.routed_retrieval_experiment import extract_section_exercise
from axiom.targeted_broad_retry_experiment import (
    evidence_satisfies_concept,
    evidence_text,
    load_chunk_cache,
    select_targeted_evidence,
    targeted_support_verdict,
)


DEFAULT_RUNS = {
    "v20b_baseline": "axiom/runs/linear_axiom_v20b_normal_equations_concept_repair_generation_server/rows.jsonl",
    "v21_revalidation": "axiom/runs/linear_axiom_v21_unseen_holdout_generation/rows.jsonl",
}
DEFAULT_CONDITIONS = ("clean_adaptive", "same_source_noise_adaptive", "cross_source_noise_adaptive")
EXPECTED_FIELDS = (
    "expected_concepts",
    "expected_keywords",
    "expected_section_labels",
    "expected_source_roles",
    "expected_exercise_labels",
)


SELECTIVE_QUERY_HINTS = {
    "normal matrix": {
        "aliases": ("commutes with its conjugate transpose", "unitarily diagonalized", "normal matrix"),
        "keywords": ("normal matrix", "normal", "unitarily diagonalized"),
        "sections": ("7.2",),
    },
    "minimal polynomial": {
        "aliases": ("minimal polynomial", "least degree", "p(a) = 0", "p(a)=0"),
        "keywords": ("minimal polynomial", "least degree", "p(A)"),
        "sections": ("5.2.1",),
    },
}

EXPANDED_QUERY_HINTS = {
    **SELECTIVE_QUERY_HINTS,
    "normal equations": {
        "aliases": (
            "normal equations",
            "residual b - ax",
            "residual b-ax",
            "orthogonal to the column space",
            "least-squares problem",
        ),
        "keywords": ("normal equations", "least-squares", "orthogonal", "A^T A", "A^T b"),
        "sections": ("1.2", "8.3"),
    },
    "Cayley-Hamilton theorem": {
        "aliases": (
            "cayley-hamilton",
            "satisfies its own characteristic polynomial",
            "p_a(a)",
            "zero matrix",
        ),
        "keywords": ("Cayley-Hamilton theorem", "characteristic polynomial", "zero matrix"),
        "sections": ("5.2.2",),
    },
    "QR factorization": {
        "aliases": (
            "qr factorization",
            "q times an upper triangular r",
            "upper triangular r",
            "stable least-squares",
        ),
        "keywords": ("QR factorization", "orthogonal matrix", "upper triangular", "least-squares"),
        "sections": ("9.8",),
    },
}

REFINED_QUERY_HINTS = {
    **EXPANDED_QUERY_HINTS,
    "normal equations": {
        "aliases": (
            "normal equations",
            "residual b - ax",
            "residual b-ax",
            "orthogonal to the column space",
            "least-squares problem",
        ),
        "keywords": ("normal equations", "least-squares", "orthogonal", "A^T A", "A^T b"),
        "sections": ("1.2",),
    },
    "orthogonal complement": {
        "aliases": (
            "orthogonal complement",
            "vectors orthogonal to every vector",
            "orthogonal to every vector in a given subspace",
            "s perp",
            "s^perp",
        ),
        "keywords": ("orthogonal complement", "orthogonal", "subspace"),
        "sections": ("6.6",),
    },
}

REGISTRY_QUERY_HINTS = {
    **REFINED_QUERY_HINTS,
    "diagonalization": {
        "aliases": (
            "diagonalization",
            "diagonalizable",
            "x d x^{-1}",
            "x d x",
            "d diagonal",
            "similar to a diagonal matrix",
        ),
        "keywords": ("diagonalizable", "diagonalization", "invertible", "diagonal matrix", "X", "D"),
        "sections": ("4.6",),
    },
    "eigenvalue": {
        "aliases": (
            "eigenvalue",
            "lambda times x",
            "operator sends it to lambda",
            "linear operator sends",
            "scalar multiple",
        ),
        "keywords": ("eigenvalue", "lambda", "scalar multiple"),
        "sections": ("4.1",),
    },
    "eigenvector": {
        "aliases": (
            "eigenvector",
            "nonzero vector x",
            "non-zero vector x",
            "lambda times x",
            "operator sends it to lambda",
            "linear operator sends",
        ),
        "keywords": ("eigenvector", "nonzero", "lambda", "scalar multiple"),
        "sections": ("4.1",),
    },
    "characteristic polynomial": {
        "aliases": (
            "characteristic polynomial",
            "det(ri - a)",
            "det(r i - a)",
            "turn the eigenvalue problem",
            "polynomial equation",
        ),
        "keywords": ("characteristic polynomial", "det(rI - A)", "eigenvalue", "polynomial"),
        "sections": ("4.5",),
    },
    "projection": {
        "aliases": (
            "projection",
            "best approximation",
            "error v - w",
            "orthogonal to the subspace",
        ),
        "keywords": ("projection", "orthogonal", "best approximation", "subspace"),
        "sections": ("6.4",),
    },
    "gram-schmidt": {
        "aliases": (
            "gram-schmidt",
            "gram schmidt",
            "converts a linearly independent list",
            "orthogonal or orthonormal list",
            "orthogonal basis",
        ),
        "keywords": ("Gram-Schmidt", "orthogonal", "orthonormal", "linearly independent"),
        "sections": ("6.5",),
    },
    "spectral theorem": {
        "aliases": (
            "spectral theorem",
            "real symmetric matrices",
            "symmetric matrices can be diagonalized",
            "orthonormal eigenvector basis",
        ),
        "keywords": ("spectral theorem", "symmetric matrix", "orthonormal", "eigenvector", "diagonalized"),
        "sections": ("7.1",),
    },
    "singular value decomposition": {
        "aliases": (
            "singular value decomposition",
            "svd",
            "unitary matrices",
            "rectangular diagonal matrix",
            "singular values",
        ),
        "keywords": ("singular value decomposition", "SVD", "unitary", "singular values", "diagonal"),
        "sections": ("8.2",),
    },
    "Cholesky factorization": {
        "aliases": (
            "cholesky factorization",
            "symmetric positive definite",
            "r^t r",
            "upper triangular",
        ),
        "keywords": ("Cholesky factorization", "symmetric positive definite", "R^T R", "upper triangular"),
        "sections": ("9.3",),
    },
    "normal equations": {
        "aliases": (
            "normal equations",
            "normal equation",
            "a^t(b - ax)",
            "a^t (b - ax)",
            "least-squares derivation",
            "residual b - ax",
            "orthogonal to the column space",
        ),
        "keywords": ("normal equations", "least-squares", "orthogonal", "A^T A", "A^T b"),
        "sections": ("1.2",),
    },
    "kernel": {
        "aliases": (
            "kernel",
            "inputs mapped to zero",
            "mapped to zero",
            "terms name the inputs",
        ),
        "keywords": ("kernel", "zero", "inputs"),
        "sections": ("3.4.1",),
    },
    "range": {
        "aliases": (
            "range",
            "set of outputs",
            "outputs that are reached",
            "reachable outputs",
        ),
        "keywords": ("range", "outputs", "reached"),
        "sections": ("3.4.1",),
    },
    "subspace": {
        "aliases": (
            "subspace",
            "contain zero",
            "contains zero",
            "closed under addition",
            "scalar multiplication",
        ),
        "keywords": ("subspace", "zero vector", "closed under addition", "scalar multiplication"),
        "sections": ("2.3",),
    },
    "linear independence": {
        "aliases": (
            "linear independence",
            "linearly dependent",
            "linear combination of the others",
            "one vector in a list",
        ),
        "keywords": ("linear independence", "linearly dependent", "linear combination"),
        "sections": ("2.5",),
    },
    "determinant": {
        "aliases": (
            "determinant",
            "scalar-valued function",
            "changes sign",
            "columns are swapped",
            "linearly dependent columns",
        ),
        "keywords": ("determinant", "changes sign", "columns", "linearly dependent"),
        "sections": ("4.1",),
    },
}

LOCALIZED_REGISTRY_QUERY_HINTS = {
    **REGISTRY_QUERY_HINTS,
    "diagonalization": {
        **REGISTRY_QUERY_HINTS["diagonalization"],
        "aliases": REGISTRY_QUERY_HINTS["diagonalization"]["aliases"]
        + ("대각화", "대각 가능", "대각행렬", "x d x^{-1}", "x d x"),
    },
    "eigenvalue": {
        **REGISTRY_QUERY_HINTS["eigenvalue"],
        "aliases": REGISTRY_QUERY_HINTS["eigenvalue"]["aliases"] + ("고유값", "고윳값", "람다", "lambda"),
    },
    "eigenvector": {
        **REGISTRY_QUERY_HINTS["eigenvector"],
        "aliases": REGISTRY_QUERY_HINTS["eigenvector"]["aliases"] + ("고유벡터", "고유 벡터", "영벡터가 아닌", "0이 아닌 벡터"),
    },
    "characteristic polynomial": {
        **REGISTRY_QUERY_HINTS["characteristic polynomial"],
        "aliases": REGISTRY_QUERY_HINTS["characteristic polynomial"]["aliases"] + ("특성다항식", "특성 다항식"),
    },
    "projection": {
        **REGISTRY_QUERY_HINTS["projection"],
        "aliases": REGISTRY_QUERY_HINTS["projection"]["aliases"] + ("정사영", "사영", "최적근사", "최적 근사"),
    },
    "gram-schmidt": {
        **REGISTRY_QUERY_HINTS["gram-schmidt"],
        "aliases": REGISTRY_QUERY_HINTS["gram-schmidt"]["aliases"] + ("그람 슈미트", "그람-슈미트", "직교화"),
    },
    "spectral theorem": {
        **REGISTRY_QUERY_HINTS["spectral theorem"],
        "aliases": REGISTRY_QUERY_HINTS["spectral theorem"]["aliases"] + ("스펙트럼 정리", "실대칭", "실 대칭", "직교정규 고유벡터"),
    },
    "singular value decomposition": {
        **REGISTRY_QUERY_HINTS["singular value decomposition"],
        "aliases": REGISTRY_QUERY_HINTS["singular value decomposition"]["aliases"] + ("특이값 분해", "특잇값 분해"),
    },
    "Cholesky factorization": {
        **REGISTRY_QUERY_HINTS["Cholesky factorization"],
        "aliases": REGISTRY_QUERY_HINTS["Cholesky factorization"]["aliases"] + ("콜레스키", "촐레스키", "양의 정부호"),
    },
    "QR factorization": {
        **REGISTRY_QUERY_HINTS["QR factorization"],
        "aliases": REGISTRY_QUERY_HINTS["QR factorization"]["aliases"] + ("qr 분해", "qr factorization", "직교 q", "상삼각 r"),
    },
    "normal equations": {
        **REGISTRY_QUERY_HINTS["normal equations"],
        "aliases": REGISTRY_QUERY_HINTS["normal equations"]["aliases"] + ("정규방정식", "정규 방정식", "최소제곱", "최소 제곱"),
    },
    "minimal polynomial": {
        **REGISTRY_QUERY_HINTS["minimal polynomial"],
        "aliases": REGISTRY_QUERY_HINTS["minimal polynomial"]["aliases"] + ("최소다항식", "최소 다항식", "소거하는", "annihilate"),
    },
    "orthogonal complement": {
        **REGISTRY_QUERY_HINTS["orthogonal complement"],
        "aliases": REGISTRY_QUERY_HINTS["orthogonal complement"]["aliases"] + ("직교여공간", "직교 여공간", "수직인 벡터"),
    },
    "kernel": {
        **REGISTRY_QUERY_HINTS["kernel"],
        "aliases": REGISTRY_QUERY_HINTS["kernel"]["aliases"] + ("핵", "커널", "영으로 가는", "0으로 가는"),
    },
    "range": {
        **REGISTRY_QUERY_HINTS["range"],
        "aliases": REGISTRY_QUERY_HINTS["range"]["aliases"] + ("치역", "상", "도달 가능한 출력", "출력 집합"),
    },
    "subspace": {
        **REGISTRY_QUERY_HINTS["subspace"],
        "aliases": REGISTRY_QUERY_HINTS["subspace"]["aliases"] + ("부분공간", "부분 공간", "덧셈에 닫혀", "스칼라배에 닫혀"),
    },
    "linear independence": {
        **REGISTRY_QUERY_HINTS["linear independence"],
        "aliases": REGISTRY_QUERY_HINTS["linear independence"]["aliases"] + ("선형독립", "선형 독립", "일차독립", "일차 독립", "선형종속", "선형 종속"),
    },
    "determinant": {
        **REGISTRY_QUERY_HINTS["determinant"],
        "aliases": REGISTRY_QUERY_HINTS["determinant"]["aliases"] + ("행렬식", "열을 바꾸면 부호", "열이 선형종속"),
    },
}


def final_answer(row: dict[str, Any]) -> str:
    return str(row.get("targeted_retry_answer") or row.get("answer") or "")


def strip_expected_metadata(row: dict[str, Any]) -> dict[str, Any]:
    stripped = dict(row)
    for field in EXPECTED_FIELDS:
        stripped[field] = []
    return stripped


def oracle_metadata(row: dict[str, Any]) -> dict[str, Any]:
    return dict(row)


def query_metadata_from_hints(row: dict[str, Any], hints: dict[str, dict[str, tuple[str, ...]]]) -> dict[str, Any]:
    selected = strip_expected_metadata(row)
    question = str(row.get("question", "")).lower()
    concepts: list[str] = []
    keywords: list[str] = []
    sections: list[str] = []
    for concept, hint in hints.items():
        if any(str(alias).lower() in question for alias in hint["aliases"]):
            concepts.append(concept)

    concepts = disambiguate_query_concepts(concepts)
    for concept in concepts:
        hint = hints[concept]
        keywords.extend(str(item) for item in hint["keywords"])
        sections.extend(str(item) for item in hint["sections"])

    explicit_section, explicit_exercise = extract_section_exercise(str(row.get("question", "")))
    if explicit_section:
        sections.insert(0, explicit_section)
    if explicit_exercise:
        selected["expected_exercise_labels"] = [explicit_exercise]

    if sections:
        selected["expected_section_labels"] = list(dict.fromkeys(sections))

    if concepts:
        selected["expected_concepts"] = list(dict.fromkeys(concepts))
        selected["expected_keywords"] = list(dict.fromkeys(keywords))
        selected["expected_source_roles"] = ["solution_manual"] if explicit_exercise else ["textbook"]
    elif explicit_exercise:
        selected["expected_source_roles"] = ["solution_manual"]
    return selected


def disambiguate_query_concepts(concepts: list[str]) -> list[str]:
    unique = list(dict.fromkeys(concepts))
    concept_set = set(unique)
    suppressions: set[str] = set()

    if {"projection", "subspace"} <= concept_set:
        suppressions.add("subspace")
    if {"orthogonal complement", "subspace"} <= concept_set:
        suppressions.add("subspace")
    if {"determinant", "linear independence"} <= concept_set:
        suppressions.add("linear independence")
    if "characteristic polynomial" in concept_set:
        suppressions.update({"eigenvalue", "eigenvector"})
    if "spectral theorem" in concept_set:
        suppressions.update({"diagonalization", "eigenvalue", "eigenvector"})
    if "gram-schmidt" in concept_set:
        suppressions.add("linear independence")

    return [concept for concept in unique if concept not in suppressions]


def selective_query_metadata(row: dict[str, Any]) -> dict[str, Any]:
    return query_metadata_from_hints(row, SELECTIVE_QUERY_HINTS)


def expanded_query_metadata(row: dict[str, Any]) -> dict[str, Any]:
    return query_metadata_from_hints(row, EXPANDED_QUERY_HINTS)


def refined_query_metadata(row: dict[str, Any]) -> dict[str, Any]:
    return query_metadata_from_hints(row, REFINED_QUERY_HINTS)


def registry_query_metadata(row: dict[str, Any]) -> dict[str, Any]:
    return query_metadata_from_hints(row, REGISTRY_QUERY_HINTS)


def localized_registry_query_metadata(row: dict[str, Any]) -> dict[str, Any]:
    return query_metadata_from_hints(row, LOCALIZED_REGISTRY_QUERY_HINTS)


TRANSFORMS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "oracle": oracle_metadata,
    "blind": strip_expected_metadata,
    "selective_query": selective_query_metadata,
    "expanded_query": expanded_query_metadata,
    "refined_query": refined_query_metadata,
    "registry_query": registry_query_metadata,
    "localized_registry_query": localized_registry_query_metadata,
}


def selected_text(evidence: list[dict[str, Any]]) -> str:
    return "\n".join(evidence_text(item) for item in evidence)


def evidence_package_verdict(gold_row: dict[str, Any], evidence: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    if not bool(gold_row.get("answerable", True)):
        return True, []

    missing: list[str] = []
    text = selected_text(evidence)
    for concept in [str(item).lower() for item in gold_row.get("expected_concepts", [])]:
        if not evidence_satisfies_concept(concept, text):
            missing.append(f"concept:{concept}")

    roles = [str(item) for item in gold_row.get("expected_source_roles", [])]
    if roles and not any(str(item.get("source_role")) in roles for item in evidence):
        missing.append("source_role")

    sections = [str(item) for item in gold_row.get("expected_section_labels", [])]
    if sections and not any(
        item.get("section_label") is not None
        and any(section_matches(str(item.get("section_label")), section) for section in sections)
        for item in evidence
    ):
        missing.append("section")

    exercises = [str(item) for item in gold_row.get("expected_exercise_labels", [])]
    if exercises and not any(str(item.get("exercise_label")) in exercises for item in evidence):
        missing.append("exercise")

    return not missing, missing


def run_mode(
    *,
    mode: str,
    source_run: str,
    rows: list[dict[str, Any]],
    processed_root: Path,
    selected_k: int,
) -> list[dict[str, Any]]:
    transform = TRANSFORMS[mode]
    chunk_cache = load_chunk_cache(processed_root)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        runtime_row = transform(row)
        evidence = select_targeted_evidence(
            runtime_row,
            selected_k=selected_k,
            processed_root=processed_root,
            chunk_cache=chunk_cache,
        )
        package_supported, package_missing = evidence_package_verdict(row, evidence)
        proxy_verdict = targeted_support_verdict(row, final_answer(row), evidence)
        outputs.append(
            {
                "mode": mode,
                "source_run": source_run,
                "condition": row.get("condition"),
                "id": row.get("id"),
                "intent": row.get("intent") if row.get("answerable", True) else "unsupported",
                "answerable": bool(row.get("answerable", True)),
                "question": row.get("question"),
                "runtime_expected_concepts": runtime_row.get("expected_concepts", []),
                "runtime_expected_keywords": runtime_row.get("expected_keywords", []),
                "runtime_expected_sections": runtime_row.get("expected_section_labels", []),
                "runtime_expected_roles": runtime_row.get("expected_source_roles", []),
                "gold_expected_concepts": row.get("expected_concepts", []),
                "gold_expected_sections": row.get("expected_section_labels", []),
                "gold_expected_roles": row.get("expected_source_roles", []),
                "selected_evidence_count": len(evidence),
                "selected_chunk_ids": [item.get("chunk_id") for item in evidence],
                "selected_sections": [item.get("section_label") for item in evidence],
                "selected_roles": [item.get("source_role") for item in evidence],
                "selection_scores": [item.get("selection_score") for item in evidence],
                "selection_reasons": [item.get("selection_reason") for item in evidence],
                "evidence_package_supported": package_supported,
                "evidence_package_missing": package_missing,
                "proxy_verdict": proxy_verdict["verdict"],
                "proxy_reason": proxy_verdict["reason"],
            }
        )
    return outputs


def summarize_mode(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    selected = [row for row in rows if row["mode"] == mode]
    answerable = [row for row in selected if row["answerable"]]
    unsupported = [row for row in selected if not row["answerable"]]
    package_supported = [row for row in answerable if row["evidence_package_supported"]]
    proxy_supported = [row for row in answerable if row["proxy_verdict"] == "supported"]
    unsupported_refused = [row for row in unsupported if row["proxy_verdict"] == "supported_refusal"]
    missing_counter = Counter(
        missing
        for row in answerable
        for missing in row.get("evidence_package_missing", [])
        if not row["evidence_package_supported"]
    )
    return {
        "mode": mode,
        "row_count": len(selected),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "evidence_package_supported_rate": len(package_supported) / len(answerable) if answerable else 0.0,
        "proxy_answer_supported_rate": len(proxy_supported) / len(answerable) if answerable else 0.0,
        "unsupported_refusal_proxy_rate": len(unsupported_refused) / len(unsupported) if unsupported else 0.0,
        "avg_selected_evidence_count": sum(float(row["selected_evidence_count"]) for row in selected) / len(selected)
        if selected
        else 0.0,
        "missing_reasons": dict(missing_counter),
        "failed_answerable_ids": [
            f"{row['source_run']}:{row['condition']}:{row['id']}"
            for row in answerable
            if not row["evidence_package_supported"]
        ],
    }


def summarize_by_condition(rows: list[dict[str, Any]], modes: list[str]) -> list[dict[str, Any]]:
    summaries = []
    for mode in modes:
        for condition in sorted({str(row["condition"]) for row in rows if row["mode"] == mode}):
            selected = [row for row in rows if row["mode"] == mode and str(row["condition"]) == condition]
            answerable = [row for row in selected if row["answerable"]]
            package = [row for row in answerable if row["evidence_package_supported"]]
            proxy = [row for row in answerable if row["proxy_verdict"] == "supported"]
            summaries.append(
                {
                    "mode": mode,
                    "condition": condition,
                    "row_count": len(selected),
                    "answerable_count": len(answerable),
                    "evidence_package_supported_rate": len(package) / len(answerable) if answerable else 0.0,
                    "proxy_answer_supported_rate": len(proxy) / len(answerable) if answerable else 0.0,
                }
            )
    return summaries


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Modes: `{', '.join(experiment['modes'])}`",
        f"- Rows per mode: `{experiment['rows_per_mode']}`",
        "",
        "## Mode Summary",
        "",
        "| Mode | Rows | Answerable | Evidence-package support | Proxy answer support | Unsupported refusal | Avg evidence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {mode} | {row_count} | {answerable_count} | {evidence_package_supported_rate:.3f} | "
            "{proxy_answer_supported_rate:.3f} | {unsupported_refusal_proxy_rate:.3f} | "
            "{avg_selected_evidence_count:.2f} |".format(**summary)
        )
    lines.extend(["", "## Condition Summary", ""])
    lines.append("| Mode | Condition | Rows | Evidence-package support | Proxy answer support |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for summary in experiment["condition_summaries"]:
        lines.append(
            "| {mode} | {condition} | {row_count} | {evidence_package_supported_rate:.3f} | "
            "{proxy_answer_supported_rate:.3f} |".format(**summary)
        )
    lines.extend(["", "## Failed Evidence-Package Rows", ""])
    for row in experiment["rows"]:
        if row["answerable"] and not row["evidence_package_supported"]:
            lines.append(
                f"- `{row['mode']}` `{row['source_run']}` `{row['condition']}` `{row['id']}` "
                f"missing={row['evidence_package_missing']} selected={row['selected_chunk_ids']} "
                f"runtime_concepts={row['runtime_expected_concepts']} runtime_sections={row['runtime_expected_sections']}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run oracle/blind/query-derived metadata ablation for LinearAXIOM.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v25_oracle_blind_metadata_ablation")
    parser.add_argument("--experiment-id", default="linear_axiom_v25_oracle_blind_metadata_ablation")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--modes", nargs="+", choices=sorted(TRANSFORMS), default=["oracle", "blind"])
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--selected-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    conditions = set(args.conditions)
    all_rows: list[dict[str, Any]] = []
    rows_per_mode = 0
    for source_run, path in DEFAULT_RUNS.items():
        source_rows = [row for row in read_jsonl(Path(path)) if str(row.get("condition")) in conditions]
        rows_per_mode += len(source_rows)
        for mode in args.modes:
            all_rows.extend(
                run_mode(
                    mode=mode,
                    source_run=source_run,
                    rows=source_rows,
                    processed_root=processed_root,
                    selected_k=args.selected_k,
                )
            )
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "modes": args.modes,
        "source_runs": DEFAULT_RUNS,
        "conditions": args.conditions,
        "rows_per_mode": rows_per_mode,
        "selected_k": args.selected_k,
        "summaries": [summarize_mode(all_rows, mode) for mode in args.modes],
        "condition_summaries": summarize_by_condition(all_rows, args.modes),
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
