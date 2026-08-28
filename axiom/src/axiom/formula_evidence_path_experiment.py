from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.formula_ocr_normalization_experiment import formula_keywords, target_matches_line
from axiom.generation_experiment import section_matches
from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import evidence_package_verdict
from axiom.targeted_broad_retry_experiment import (
    chunk_as_evidence,
    evidence_text,
    expected_exercise_match,
    expected_section_match,
    expected_source_match,
    load_chunk_cache,
    renumber_evidence,
    score_evidence,
)
from axiom.web_app import (
    DEFAULT_ALIAS_MODE,
    get_retriever,
    is_probable_out_of_scope,
    runtime_row_for_question,
    select_web_evidence,
)


DEFAULT_EVAL_SPECS = (
    ("english_fresh", "axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl"),
    ("korean_mixed", "axiom/data/eval_sets/linear_algebra_v37_multilingual_retrieval_v0.jsonl"),
    ("fresh_localized", "axiom/data/eval_sets/linear_algebra_v48_fresh_localized_alias_retrieval_v0.jsonl"),
)
DEFAULT_PROCESSED_ROOT = "axiom/data/processed"
DEFAULT_INDEX_NAME = "linear_algebra_graph_section_v0"
DEFAULT_CONDITIONS = (
    "current_guarded",
    "formula_only_alias_unguarded",
    "formula_only_alias_guarded",
    "current_plus_formula_alias",
)
UNSUPPORTED_FORMULA_ROWS = (
    {
        "id": "v53_unsupported_jordan_xdx",
        "eval_dataset": "unsupported_formula",
        "answerable": False,
        "question": "Jordan canonical form에서 A = X D X^{-1}로 분해하는 증명을 찾아줘.",
        "expected_keywords": ["XDX"],
        "expected_concepts": ["jordan canonical form"],
    },
    {
        "id": "v53_unsupported_fourier_sigma",
        "eval_dataset": "unsupported_formula",
        "answerable": False,
        "question": "Fourier series에서 Sigma 표기로 쓰는 Parseval identity 증명을 찾아줘.",
        "expected_keywords": ["Sigma"],
        "expected_concepts": ["parseval identity"],
    },
    {
        "id": "v53_unsupported_markov_lambda",
        "eval_dataset": "unsupported_formula",
        "answerable": False,
        "question": "Markov chain stationary distribution에서 lambda=1 고유값 논의를 찾아줘.",
        "expected_keywords": ["lambda"],
        "expected_concepts": ["markov chain"],
    },
)

CONCEPT_FORMULA_TARGETS = {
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


def parse_eval_specs(values: list[str]) -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Eval spec must be label=path: {value}")
        label, path = value.split("=", 1)
        specs.append((label, Path(path)))
    return specs


def load_formula_rows(eval_specs: list[tuple[str, Path]], include_unsupported: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, path in eval_specs:
        for row in read_jsonl(path):
            if not bool(row.get("answerable", True)):
                continue
            targets = formula_targets_for_row(row)
            if not targets:
                continue
            copied = dict(row)
            copied["eval_dataset"] = label
            copied["formula_targets"] = targets
            rows.append(copied)
    if include_unsupported:
        for row in UNSUPPORTED_FORMULA_ROWS:
            copied = dict(row)
            copied["formula_targets"] = formula_targets_for_row(copied)
            rows.append(copied)
    return rows


def formula_targets_for_row(row: dict[str, Any]) -> list[str]:
    targets = list(formula_keywords(row))
    for concept in row.get("expected_concepts", []):
        targets.extend(CONCEPT_FORMULA_TARGETS.get(str(concept).lower(), ()))
    return list(dict.fromkeys(targets))


def formula_units(text: str) -> list[str]:
    units: list[str] = []
    for line in str(text).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        pieces = [piece.strip() for piece in stripped.replace(";", ".").split(".") if piece.strip()]
        units.extend(pieces or [stripped])
    return units or [str(text)]


def target_in_text(target: str, text: str) -> bool:
    return any(target_matches_line(target, unit, "formula_alias") for unit in formula_units(text))


def formula_hits(item: dict[str, Any], targets: list[str]) -> list[str]:
    text = evidence_text(item)
    return [target for target in targets if target_in_text(target, text)]


def primary_section_match(runtime_row: dict[str, Any], item: dict[str, Any]) -> bool:
    sections = [str(section) for section in runtime_row.get("expected_section_labels", [])]
    if not sections or item.get("section_label") is None:
        return False
    return section_matches(str(item.get("section_label")), sections[0])


def formula_all_targets_hit(evidence: list[dict[str, Any]], targets: list[str]) -> bool:
    if not targets:
        return True
    text = "\n".join(evidence_text(item) for item in evidence)
    return all(target_in_text(target, text) for target in targets)


def top1_supported(row: dict[str, Any], evidence: list[dict[str, Any]]) -> bool:
    if not bool(row.get("answerable", True)):
        return not evidence
    if not evidence:
        return False
    supported, _missing = evidence_package_verdict(row, evidence[:1])
    return supported


def formula_fallback_candidates(
    *,
    targets: list[str],
    runtime_row: dict[str, Any],
    chunk_cache: dict[str, list[dict[str, Any]]],
    max_candidates: int,
) -> list[dict[str, Any]]:
    if not targets:
        return []
    expected_roles = {str(role) for role in runtime_row.get("expected_source_roles", [])}
    candidates: list[dict[str, Any]] = []
    for collection_name, chunks in chunk_cache.items():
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


def select_formula_aware(
    *,
    runtime_row: dict[str, Any],
    retrieved: list[dict[str, Any]],
    current_selected: list[dict[str, Any]],
    targets: list[str],
    chunk_cache: dict[str, list[dict[str, Any]]],
    selected_k: int,
    max_formula_candidates: int,
    use_current_structure: bool,
) -> list[dict[str, Any]]:
    if not targets:
        return current_selected if use_current_structure else []

    pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    formula_candidates = formula_fallback_candidates(
        targets=targets,
        runtime_row=runtime_row,
        chunk_cache=chunk_cache,
        max_candidates=max_formula_candidates,
    )
    source_items = formula_candidates if not use_current_structure else list(current_selected) + list(retrieved) + formula_candidates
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


def run_condition(
    *,
    condition: str,
    row: dict[str, Any],
    runtime_row: dict[str, Any],
    retrieved: list[dict[str, Any]],
    current_selected: list[dict[str, Any]],
    targets: list[str],
    chunk_cache: dict[str, list[dict[str, Any]]],
    selected_k: int,
    max_formula_candidates: int,
) -> list[dict[str, Any]]:
    if condition == "current_guarded":
        return current_selected
    uses_web_guard = condition in {
        "formula_only_alias_guarded",
        "current_plus_formula_alias",
    }
    if uses_web_guard and is_probable_out_of_scope(str(row.get("question", ""))):
        runtime_row["web_refusal_reason"] = "out_of_scope_guard"
        return []
    if condition == "formula_only_alias_unguarded":
        return select_formula_aware(
            runtime_row=runtime_row,
            retrieved=retrieved,
            current_selected=[],
            targets=targets,
            chunk_cache=chunk_cache,
            selected_k=selected_k,
            max_formula_candidates=max_formula_candidates,
            use_current_structure=False,
        )
    if condition == "formula_only_alias_guarded":
        return select_formula_aware(
            runtime_row=runtime_row,
            retrieved=retrieved,
            current_selected=[],
            targets=targets,
            chunk_cache=chunk_cache,
            selected_k=selected_k,
            max_formula_candidates=max_formula_candidates,
            use_current_structure=False,
        )
    if condition == "current_plus_formula_alias":
        return select_formula_aware(
            runtime_row=runtime_row,
            retrieved=retrieved,
            current_selected=current_selected,
            targets=targets,
            chunk_cache=chunk_cache,
            selected_k=selected_k,
            max_formula_candidates=max_formula_candidates,
            use_current_structure=True,
        )
    raise ValueError(f"Unknown condition: {condition}")


def run_experiment_rows(
    *,
    rows: list[dict[str, Any]],
    conditions: list[str],
    processed_root: str,
    index_name: str,
    alias_dtype: str,
    top_k: int,
    selected_k: int,
    max_chars_per_candidate: int,
    max_formula_candidates: int,
) -> list[dict[str, Any]]:
    retriever = get_retriever(processed_root, index_name)
    chunk_cache = load_chunk_cache(Path(processed_root))
    outputs: list[dict[str, Any]] = []
    for row in rows:
        question = str(row.get("question", ""))
        targets = list(row.get("formula_targets") or formula_targets_for_row(row))
        started = time.perf_counter()
        retrieved = retriever.search(question, top_k=top_k, max_chars=max_chars_per_candidate)
        runtime = runtime_row_for_question(
            question,
            DEFAULT_ALIAS_MODE,
            retrieved,
            processed_root=processed_root,
            alias_dtype=alias_dtype,
        )
        current_selected = select_web_evidence(
            runtime,
            selected_k=selected_k,
            processed_root=processed_root,
            safety_gate=True,
            formula_aware=False,
        )
        setup_sec = time.perf_counter() - started
        for condition in conditions:
            condition_started = time.perf_counter()
            runtime_for_condition = dict(runtime)
            selected = run_condition(
                condition=condition,
                row=row,
                runtime_row=runtime_for_condition,
                retrieved=retrieved,
                current_selected=current_selected,
                targets=targets,
                chunk_cache=chunk_cache,
                selected_k=selected_k,
                max_formula_candidates=max_formula_candidates,
            )
            supported, missing = evidence_package_verdict(row, selected)
            answerable = bool(row.get("answerable", True))
            formula_all_hit = formula_all_targets_hit(selected, targets) if answerable else False
            top1_formula_hit = formula_all_targets_hit(selected[:1], targets) if answerable else False
            elapsed = setup_sec + (time.perf_counter() - condition_started)
            outputs.append(
                {
                    "condition": condition,
                    "eval_dataset": row.get("eval_dataset"),
                    "id": row.get("id"),
                    "answerable": answerable,
                    "question": question,
                    "formula_targets": targets,
                    "runtime_concepts": runtime_for_condition.get("expected_concepts", []),
                    "runtime_sections": runtime_for_condition.get("expected_section_labels", []),
                    "runtime_roles": runtime_for_condition.get("expected_source_roles", []),
                    "web_refusal_reason": runtime_for_condition.get("web_refusal_reason", ""),
                    "retrieved_chunk_ids": [item.get("chunk_id") for item in retrieved],
                    "selected_chunk_ids": [item.get("chunk_id") for item in selected],
                    "selected_sections": [item.get("section_label") for item in selected],
                    "selected_exercises": [item.get("exercise_label") for item in selected],
                    "selected_roles": [item.get("source_role") for item in selected],
                    "selected_formula_hits": [item.get("formula_target_hits", []) for item in selected],
                    "evidence_package_supported": supported,
                    "evidence_package_missing": missing,
                    "top1_supported": top1_supported(row, selected),
                    "formula_all_targets_hit": formula_all_hit,
                    "top1_formula_all_targets_hit": top1_formula_hit,
                    "latency_sec": elapsed,
                }
            )
    return outputs


def summarize(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    selected = [row for row in rows if row["condition"] == condition]
    answerable = [row for row in selected if row["answerable"]]
    unsupported = [row for row in selected if not row["answerable"]]
    supported = [row for row in answerable if row["evidence_package_supported"]]
    top1 = [row for row in answerable if row["top1_supported"]]
    formula_hit = [row for row in answerable if row["formula_all_targets_hit"]]
    top1_formula_hit = [row for row in answerable if row["top1_formula_all_targets_hit"]]
    unsupported_empty = [row for row in unsupported if not row["selected_chunk_ids"]]
    latencies = [float(row["latency_sec"]) for row in selected]
    return {
        "condition": condition,
        "row_count": len(selected),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "answerable_evidence_support_rate": len(supported) / len(answerable) if answerable else 0.0,
        "answerable_top1_support_rate": len(top1) / len(answerable) if answerable else 0.0,
        "answerable_formula_all_target_rate": len(formula_hit) / len(answerable) if answerable else 0.0,
        "answerable_top1_formula_all_target_rate": len(top1_formula_hit) / len(answerable) if answerable else 0.0,
        "unsupported_empty_selection_rate": len(unsupported_empty) / len(unsupported) if unsupported else 0.0,
        "unsupported_false_evidence_rate": 1.0 - (len(unsupported_empty) / len(unsupported) if unsupported else 0.0),
        "avg_latency_sec": statistics.mean(latencies) if latencies else 0.0,
        "failed_answerable_ids": [str(row["id"]) for row in answerable if not row["evidence_package_supported"]],
        "failed_top1_ids": [str(row["id"]) for row in answerable if not row["top1_supported"]],
        "failed_formula_ids": [str(row["id"]) for row in answerable if not row["formula_all_targets_hit"]],
        "failed_top1_formula_ids": [
            str(row["id"]) for row in answerable if not row["top1_formula_all_targets_hit"]
        ],
        "unsupported_with_evidence_ids": [str(row["id"]) for row in unsupported if row["selected_chunk_ids"]],
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Index: `{experiment['index_name']}`",
        f"- Eval sets: `{', '.join(label + '=' + path for label, path in experiment['eval_sets'])}`",
        "",
        "## Summary",
        "",
        "| Condition | Evidence support | Top-1 support | Formula all-target | Top-1 formula | Unsupported empty | Unsupported false evidence | Avg sec | Failed support | Failed top-1 | Failed formula | Unsupported with evidence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {condition} | {answerable_evidence_support_rate:.3f} | "
            "{answerable_top1_support_rate:.3f} | {answerable_formula_all_target_rate:.3f} | "
            "{answerable_top1_formula_all_target_rate:.3f} | {unsupported_empty_selection_rate:.3f} | "
            "{unsupported_false_evidence_rate:.3f} | {avg_latency_sec:.2f} | "
            "{failed_answerable_ids} | {failed_top1_ids} | {failed_formula_ids} | "
            "{unsupported_with_evidence_ids} |".format(**row)
        )
    lines.extend(["", "## Interpretation", ""])
    lines.append(
        "- `formula_only_alias_unguarded` measures the danger of trusting formula matches without web safety gates."
    )
    lines.append(
        "- `formula_only_alias_guarded` keeps the same formula matching but refuses known out-of-scope formula distractors."
    )
    lines.append(
        "- `current_plus_formula_alias` tests whether formula-aware candidates improve the current guarded web evidence path."
    )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate formula-aware evidence selection in the web QA path.")
    parser.add_argument("--processed-root", default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--index-name", default=DEFAULT_INDEX_NAME)
    parser.add_argument(
        "--eval-set",
        action="append",
        default=[f"{label}={path}" for label, path in DEFAULT_EVAL_SPECS],
        help="Evaluation set in label=path form. May be repeated.",
    )
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--include-unsupported", action="store_true", default=True)
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--max-formula-candidates", type=int, default=16)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v53_formula_evidence_path")
    parser.add_argument("--experiment-id", default="linear_axiom_v53_formula_evidence_path")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eval_specs = parse_eval_specs(args.eval_set)
    rows = load_formula_rows(eval_specs, args.include_unsupported)
    all_rows = run_experiment_rows(
        rows=rows,
        conditions=args.conditions,
        processed_root=args.processed_root,
        index_name=args.index_name,
        alias_dtype=args.alias_dtype,
        top_k=args.top_k,
        selected_k=args.selected_k,
        max_chars_per_candidate=args.max_chars_per_candidate,
        max_formula_candidates=args.max_formula_candidates,
    )
    summaries = [summarize(all_rows, condition) for condition in args.conditions]
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "eval_sets": [(label, str(path)) for label, path in eval_specs],
        "conditions": args.conditions,
        "row_count": len(rows),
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
