from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.caption_table_structure_benchmark_experiment import suspicious_reasons
from axiom.io import read_jsonl, write_jsonl


DEFAULT_PROCESSED_ROOT = Path("axiom/data/processed_exercise_anchor_guard_v0")
DEFAULT_STRATEGIES = ("page", "fixed", "section", "solution", "graph_section")
DEFAULT_V77_RESULTS = Path("axiom/runs/linear_axiom_v77_semantic_anchor_context_guard/results.json")

SEC_ID_RE = re.compile(r":sec:(?P<section>\d+(?:\.\d+)+)")
SOL_EX_ID_RE = re.compile(r":sol:(?P<section>\d+(?:\.\d+)+):ex(?P<exercise>\d+[a-z]?)", re.IGNORECASE)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_strategy_chunks(processed_root: Path, strategy: str) -> list[dict[str, Any]]:
    path = processed_root / f"linear_algebra_{strategy}_v0" / "chunks.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing strategy chunks: {path}")
    return read_jsonl(path)


def compact_text(text: str, max_chars: int = 220) -> str:
    value = re.sub(r"\s+", " ", text).strip()
    return value if len(value) <= max_chars else value[: max_chars - 3].rstrip() + "..."


def chunk_id_section(chunk_id: object) -> str:
    match = SEC_ID_RE.search(str(chunk_id or ""))
    return match.group("section") if match else ""


def chunk_id_solution_exercise(chunk_id: object) -> tuple[str, str]:
    match = SOL_EX_ID_RE.search(str(chunk_id or ""))
    if not match:
        return "", ""
    return match.group("section"), match.group("exercise")


def chunk_risk_row(strategy: str, chunk: dict[str, Any]) -> dict[str, Any]:
    chunk_id = str(chunk.get("chunk_id") or "")
    role = str(chunk.get("source_role") or "")
    text = str(chunk.get("text") or "")
    section_label = str(chunk.get("section_label") or "")
    exercise_label = str(chunk.get("exercise_label") or "")
    id_section = chunk_id_section(chunk_id)
    id_solution_section, id_solution_exercise = chunk_id_solution_exercise(chunk_id)
    reasons = list(suspicious_reasons(chunk))

    risk_reasons: list[str] = []
    if reasons:
        risk_reasons.append("suspicious_section_metadata")
    if strategy in {"section", "solution", "graph_section"} and role == "textbook" and not section_label:
        risk_reasons.append("textbook_section_metadata_suppressed")
    if role == "solution_manual" and not exercise_label:
        risk_reasons.append("solution_exercise_metadata_missing")
    if not section_label and id_section:
        risk_reasons.append("section_id_only_not_metadata")
    if not exercise_label and id_solution_exercise:
        risk_reasons.append("exercise_id_only_not_metadata")
    if len(text) < 80:
        risk_reasons.append("very_short_chunk")
    if len(text) > 6500:
        risk_reasons.append("very_long_chunk")

    severity = "low"
    if "suspicious_section_metadata" in risk_reasons:
        severity = "high"
    elif {
        "textbook_section_metadata_suppressed",
        "solution_exercise_metadata_missing",
        "section_id_only_not_metadata",
        "exercise_id_only_not_metadata",
    }.intersection(risk_reasons):
        severity = "medium"

    return {
        "strategy": strategy,
        "chunk_id": chunk_id,
        "source_role": role,
        "page": chunk.get("page"),
        "section_label": section_label,
        "section_title": str(chunk.get("section_title") or ""),
        "exercise_label": exercise_label,
        "id_section": id_section,
        "id_solution_section": id_solution_section,
        "id_solution_exercise": id_solution_exercise,
        "text_len": len(text),
        "concept_count": len(chunk.get("concepts") or []),
        "has_formula_metadata": bool(chunk.get("formulas")),
        "risk_reasons": sorted(set(risk_reasons)),
        "risk_severity": severity,
        "text_excerpt": compact_text(text),
    }


def summarize_strategy(strategy: str, chunks: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = [chunk_risk_row(strategy, chunk) for chunk in chunks]
    role_counts = Counter(row["source_role"] for row in rows)
    reason_counts: Counter[str] = Counter()
    severity_counts: Counter[str] = Counter(row["risk_severity"] for row in rows)
    for row in rows:
        for reason in row["risk_reasons"]:
            reason_counts[reason] += 1

    section_metadata_count = sum(bool(row["section_label"]) for row in rows)
    exercise_metadata_count = sum(bool(row["exercise_label"]) for row in rows)
    solution_rows = [row for row in rows if row["source_role"] == "solution_manual"]
    textbook_rows = [row for row in rows if row["source_role"] == "textbook"]
    suspicious_rows = [row for row in rows if "suspicious_section_metadata" in row["risk_reasons"]]
    section_suppressed_rows = [
        row for row in rows if "textbook_section_metadata_suppressed" in row["risk_reasons"]
    ]
    exercise_missing_rows = [
        row for row in rows if "solution_exercise_metadata_missing" in row["risk_reasons"]
    ]

    examples: list[dict[str, Any]] = []
    for reason in (
        "suspicious_section_metadata",
        "textbook_section_metadata_suppressed",
        "solution_exercise_metadata_missing",
        "exercise_id_only_not_metadata",
        "section_id_only_not_metadata",
        "very_long_chunk",
    ):
        for row in rows:
            if reason in row["risk_reasons"] and not any(item["chunk_id"] == row["chunk_id"] for item in examples):
                examples.append(row)
                break
        if len(examples) >= 8:
            break

    summary = {
        "strategy": strategy,
        "chunk_count": len(rows),
        "role_counts": dict(role_counts),
        "section_metadata_count": section_metadata_count,
        "section_metadata_rate": section_metadata_count / len(rows) if rows else 0.0,
        "exercise_metadata_count": exercise_metadata_count,
        "exercise_metadata_rate": exercise_metadata_count / len(rows) if rows else 0.0,
        "textbook_section_metadata_rate": (
            sum(bool(row["section_label"]) for row in textbook_rows) / len(textbook_rows) if textbook_rows else 0.0
        ),
        "solution_exercise_metadata_rate": (
            sum(bool(row["exercise_label"]) for row in solution_rows) / len(solution_rows) if solution_rows else 0.0
        ),
        "suspicious_section_metadata_count": len(suspicious_rows),
        "textbook_section_metadata_suppressed_count": len(section_suppressed_rows),
        "solution_exercise_metadata_missing_count": len(exercise_missing_rows),
        "reason_counts": dict(reason_counts),
        "severity_counts": dict(severity_counts),
        "example_risk_rows": examples,
    }
    return summary, rows


def registry_delta(v77: dict[str, Any]) -> dict[str, Any]:
    summaries = v77.get("summaries", {})
    old = summaries.get("old_clean_hierarchical_consensus_2plus", {})
    anchor = summaries.get("anchor_context_clean_hierarchical_consensus_2plus", {})
    anchor_ocr = summaries.get("anchor_context_selective_ocr_hierarchical_consensus_2plus", {})
    pair = v77.get("pair_audits", {}).get("anchor_clean_vs_anchor_selective_ocr", {})
    return {
        "old_entry_count": int(old.get("entry_count", 0)),
        "anchor_entry_count": int(anchor.get("entry_count", 0)),
        "pruned_entry_count": int(old.get("entry_count", 0)) - int(anchor.get("entry_count", 0)),
        "old_unique_target_count": int(old.get("unique_target_count", 0)),
        "anchor_unique_target_count": int(anchor.get("unique_target_count", 0)),
        "old_ambiguous_target_count": int(old.get("ambiguous_target_count", 0)),
        "anchor_ambiguous_target_count": int(anchor.get("ambiguous_target_count", 0)),
        "ambiguous_target_reduction": int(old.get("ambiguous_target_count", 0))
        - int(anchor.get("ambiguous_target_count", 0)),
        "anchor_answerable_coverage_rate": float(anchor.get("answerable_target_coverage_rate", 0.0)),
        "anchor_section_match_rate": float(anchor.get("answerable_section_match_rate", 0.0)),
        "anchor_missing_rejection_rate": float(anchor.get("semantic_missing_rejection_rate", 0.0)),
        "anchor_ocr_answerable_coverage_rate": float(anchor_ocr.get("answerable_target_coverage_rate", 0.0)),
        "anchor_ocr_section_match_rate": float(anchor_ocr.get("answerable_section_match_rate", 0.0)),
        "anchor_ocr_missing_rejection_rate": float(anchor_ocr.get("semantic_missing_rejection_rate", 0.0)),
        "anchor_ocr_extra_pair_count": int(pair.get("extra_target_section_pair_count", -1)),
        "anchor_ocr_missing_pair_count": int(pair.get("missing_target_section_pair_count", -1)),
    }


def near_one(value: object) -> bool:
    return abs(float(value or 0.0) - 1.0) < 1e-9


def build_pass_summary(strategy_summaries: list[dict[str, Any]], semantic_registry_delta: dict[str, Any]) -> dict[str, Any]:
    by_strategy = {summary["strategy"]: summary for summary in strategy_summaries}
    solution = by_strategy["solution"]
    graph_section = by_strategy["graph_section"]
    section = by_strategy["section"]
    checks = {
        "guarded_root_has_no_suspicious_section_metadata": all(
            int(summary["suspicious_section_metadata_count"]) == 0 for summary in strategy_summaries
        ),
        "residual_section_suppression_is_measured": int(section["textbook_section_metadata_suppressed_count"]) > 0,
        "residual_solution_exercise_gap_is_measured": int(solution["solution_exercise_metadata_missing_count"]) > 0
        and int(graph_section["solution_exercise_metadata_missing_count"]) > 0,
        "graph_section_keeps_more_solution_exercise_metadata_than_solution": float(
            graph_section["solution_exercise_metadata_rate"]
        )
        > float(solution["solution_exercise_metadata_rate"]),
        "semantic_anchor_context_prunes_registry_noise": int(semantic_registry_delta["pruned_entry_count"]) > 0
        and int(semantic_registry_delta["ambiguous_target_reduction"]) > 0,
        "semantic_anchor_context_preserves_audited_coverage": near_one(
            semantic_registry_delta["anchor_answerable_coverage_rate"]
        )
        and near_one(semantic_registry_delta["anchor_section_match_rate"])
        and near_one(semantic_registry_delta["anchor_missing_rejection_rate"]),
        "semantic_ocr_pair_drift_is_removed_after_anchor_context": int(
            semantic_registry_delta["anchor_ocr_extra_pair_count"]
        )
        == 0
        and int(semantic_registry_delta["anchor_ocr_missing_pair_count"]) == 0,
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Diagnostic passed: `{experiment['pass_summary']['passed']}`",
        "",
        "## Structure Metadata Confidence",
        "",
        "| Strategy | Chunks | Section metadata | Exercise metadata | Suspicious metadata | Suppressed textbook sections | Missing solution exercises |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["strategy_summaries"]:
        lines.append(
            "| {strategy} | {chunk_count} | {section_metadata_rate:.3f} | {exercise_metadata_rate:.3f} | {suspicious_section_metadata_count} | {textbook_section_metadata_suppressed_count} | {solution_exercise_metadata_missing_count} |".format(
                **summary
            )
        )
    semantic = experiment["semantic_registry_delta"]
    lines.extend(
        [
            "",
            "## Semantic Registry Confidence",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| old entries | {semantic['old_entry_count']} |",
            f"| anchor-context entries | {semantic['anchor_entry_count']} |",
            f"| pruned entries | {semantic['pruned_entry_count']} |",
            f"| old ambiguous targets | {semantic['old_ambiguous_target_count']} |",
            f"| anchor ambiguous targets | {semantic['anchor_ambiguous_target_count']} |",
            f"| ambiguous target reduction | {semantic['ambiguous_target_reduction']} |",
            f"| anchor coverage | {semantic['anchor_answerable_coverage_rate']:.3f} |",
            f"| anchor section match | {semantic['anchor_section_match_rate']:.3f} |",
            f"| anchor OCR extra pairs | {semantic['anchor_ocr_extra_pair_count']} |",
            f"| anchor OCR missing pairs | {semantic['anchor_ocr_missing_pair_count']} |",
            "",
            "## Pass Checks",
            "",
            "| Check | Passed |",
            "| --- | ---: |",
        ]
    )
    for check, passed in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{check}` | {passed} |")
    lines.extend(["", "## Interpretation", ""])
    lines.extend(
        [
            "- The final guarded root has removed caption/table-style suspicious section metadata in the audited strategies.",
            "- The remaining structure bottleneck is not generic OCR; it is controlled metadata suppression and missing exercise anchors that must be measured before retrieval.",
            "- Anchor-context validation makes the semantic registry smaller and less ambiguous while preserving the audited target coverage.",
            "- This gives a reportable confidence layer for the final app: answer quality depends on whether the query maps to a high-confidence structure signal.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit final structure metadata and semantic-registry confidence.")
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--v77-results", default=str(DEFAULT_V77_RESULTS))
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v82_structure_confidence_audit")
    parser.add_argument("--experiment-id", default="linear_axiom_v82_structure_confidence_audit")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    strategy_summaries: list[dict[str, Any]] = []
    risk_rows: list[dict[str, Any]] = []
    for strategy in DEFAULT_STRATEGIES:
        summary, rows = summarize_strategy(strategy, load_strategy_chunks(processed_root, strategy))
        strategy_summaries.append(summary)
        risk_rows.extend(rows)

    semantic_delta = registry_delta(load_json(Path(args.v77_results)))
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "processed_root": str(processed_root),
        "source_artifacts": {"v77": args.v77_results},
        "strategy_summaries": strategy_summaries,
        "semantic_registry_delta": semantic_delta,
        "pass_summary": build_pass_summary(strategy_summaries, semantic_delta),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", risk_rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
