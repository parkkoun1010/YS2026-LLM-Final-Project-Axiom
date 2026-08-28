from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import write_jsonl


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def summaries_by_key(items: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    return {str(item[key]): item for item in items}


def average(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row.get(key, 0.0)) for row in rows]
    return sum(values) / len(values) if values else 0.0


def near_one(value: object) -> bool:
    return abs(float(value or 0.0) - 1.0) < 1e-9


def build_surface_rows(
    *,
    v42: dict[str, Any],
    v52: dict[str, Any],
    v75: dict[str, Any],
    v77: dict[str, Any],
    v79: dict[str, Any],
) -> list[dict[str, Any]]:
    v42_by_variant = summaries_by_key(v42.get("summaries", []), "variant")
    v52_summaries = v52.get("summaries", [])
    v52_by_mode: dict[str, list[dict[str, Any]]] = {}
    for row in v52_summaries:
        v52_by_mode.setdefault(str(row.get("mode")), []).append(row)

    v75_summaries = v75.get("summaries", {})
    v75_audit = v75.get("precision_audit", {})
    v77_pair_audits = v77.get("pair_audits", {})
    v79_summary = v79.get("summary", {})

    clean = v42_by_variant.get("clean", {})
    raw = v42_by_variant.get("ocr_heavy_raw", {})
    normalized = v42_by_variant.get("ocr_heavy_normalized", {})
    literal_formula = v52_by_mode.get("literal", [])
    formula_alias = v52_by_mode.get("formula_alias", [])
    semantic_raw = v75_summaries.get("combined_ocr_corrupted_raw_hierarchical_consensus_2plus", {})
    semantic_guarded = v75_summaries.get("combined_guarded_repair_hierarchical_consensus_2plus", {})
    anchor_pair = v77_pair_audits.get("anchor_clean_vs_anchor_selective_ocr", {})

    return [
        {
            "surface": "section_heading",
            "clean": float(clean.get("section_anchor_rate", 0.0)),
            "raw_ocr": float(raw.get("section_anchor_rate", 0.0)),
            "best_repaired": float(normalized.get("section_anchor_rate", 0.0)),
            "residual_issue": "synthetic heading normalization recovers audited anchors, but real scanned OCR is not yet validated",
        },
        {
            "surface": "solution_exercise_anchor",
            "clean": float(clean.get("exercise_anchor_rate", 0.0)),
            "raw_ocr": float(raw.get("exercise_anchor_rate", 0.0)),
            "best_repaired": float(normalized.get("exercise_anchor_rate", 0.0)),
            "residual_issue": "exercise anchors recover under controlled dot/parenthesis corruption; broader handwritten or scan splits remain untested",
        },
        {
            "surface": "row_full_support",
            "clean": float(clean.get("full_support_rate", 0.0)),
            "raw_ocr": float(raw.get("full_support_rate", 0.0)),
            "best_repaired": float(normalized.get("full_support_rate", 0.0)),
            "residual_issue": "even perfect section/exercise anchors do not guarantee full concept/keyword support",
        },
        {
            "surface": "formula_target",
            "clean": average(literal_formula, "section_target_recall"),
            "raw_ocr": average(literal_formula, "section_target_recall"),
            "best_repaired": average(formula_alias, "section_target_recall"),
            "residual_issue": "formula aliases repair audited symbolic targets, but diagram/table formulas are still outside this benchmark",
        },
        {
            "surface": "semantic_block_registry",
            "clean": float(v75_summaries.get("clean_hierarchical_consensus_2plus", {}).get("answerable_target_coverage_rate", 0.0)),
            "raw_ocr": float(semantic_raw.get("answerable_target_coverage_rate", 0.0)),
            "best_repaired": float(semantic_guarded.get("answerable_target_coverage_rate", 0.0)),
            "residual_issue": "coverage can be recovered, but naive repair creates precision drift unless guarded and anchor-context validated",
            "naive_extra_pairs": int(v75_audit.get("naive_extra_target_section_pair_count", 0)),
            "guarded_extra_pairs": int(v75_audit.get("guarded_extra_target_section_pair_count", 0)),
            "anchor_extra_pairs": int(anchor_pair.get("extra_target_section_pair_count", 0)),
            "anchor_missing_pairs": int(anchor_pair.get("missing_target_section_pair_count", 0)),
        },
        {
            "surface": "final_web_path",
            "clean": float(v79_summary.get("demo_ready_rate", 0.0)),
            "raw_ocr": float(v79_summary.get("answerable_evidence_support_rate", 0.0)),
            "best_repaired": float(v79_summary.get("unsupported_empty_selection_rate", 0.0)),
            "residual_issue": "v79 is a broad regression after structure repair, not proof of arbitrary scanned-PDF OCR generalization",
            "answerable_top1_support": float(v79_summary.get("answerable_top1_support_rate", 0.0)),
            "citation_clean": float(v79_summary.get("citation_clean_rate", 0.0)),
        },
    ]


def build_pass_summary(rows: list[dict[str, Any]], v75: dict[str, Any], v77: dict[str, Any], v79: dict[str, Any]) -> dict[str, Any]:
    row_by_surface = {row["surface"]: row for row in rows}
    semantic = row_by_surface["semantic_block_registry"]
    web = row_by_surface["final_web_path"]
    checks = {
        "raw_ocr_breaks_section_and_exercise_anchors": row_by_surface["section_heading"]["raw_ocr"] == 0.0
        and row_by_surface["solution_exercise_anchor"]["raw_ocr"] == 0.0,
        "normalization_recovers_section_and_exercise_anchors": near_one(row_by_surface["section_heading"]["best_repaired"])
        and near_one(row_by_surface["solution_exercise_anchor"]["best_repaired"]),
        "anchors_are_not_sufficient_for_full_support": row_by_surface["row_full_support"]["best_repaired"]
        < row_by_surface["section_heading"]["best_repaired"],
        "formula_aliases_are_needed": row_by_surface["formula_target"]["clean"] < 0.5
        and near_one(row_by_surface["formula_target"]["best_repaired"]),
        "semantic_raw_ocr_collapses_coverage": row_by_surface["semantic_block_registry"]["raw_ocr"] == 0.0,
        "semantic_guarded_repair_recovers_coverage": near_one(row_by_surface["semantic_block_registry"]["best_repaired"]),
        "naive_semantic_repair_precision_drift_is_visible": int(semantic.get("naive_extra_pairs", 0)) > int(
            semantic.get("guarded_extra_pairs", 0)
        ),
        "anchor_context_removes_remaining_semantic_pair_drift": int(semantic.get("anchor_extra_pairs", -1)) == 0
        and int(semantic.get("anchor_missing_pairs", -1)) == 0,
        "broad_web_regression_still_passes": near_one(web["clean"])
        and near_one(web.get("answerable_top1_support", 0.0))
        and near_one(web.get("citation_clean", 0.0)),
        "actual_ocr_engine_gap_is_recorded": shutil.which("tesseract") is None,
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "source_passes": {
            "v75_passed": bool(v75.get("pass_summary", {}).get("passed")),
            "v77_passed": bool(v77.get("pass_summary", {}).get("passed")),
            "v79_passed": bool(v79.get("pass_summary", {}).get("passed")),
        },
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Overall passed: `{experiment['pass_summary']['passed']}`",
        f"- Tesseract available: `{experiment['environment']['tesseract_available']}`",
        f"- pdftoppm available: `{experiment['environment']['pdftoppm_available']}`",
        "",
        "## Unified Structure Surface Audit",
        "",
        "| Surface | Clean/base | Raw OCR-like | Best repaired | Residual issue |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row in experiment["surface_rows"]:
        lines.append(
            "| {surface} | {clean:.3f} | {raw_ocr:.3f} | {best_repaired:.3f} | {residual_issue} |".format(
                **row
            )
        )
    lines.extend(["", "## Semantic Precision Drift", ""])
    semantic = next(row for row in experiment["surface_rows"] if row["surface"] == "semantic_block_registry")
    lines.extend(
        [
            "| Metric | Value |",
            "| --- | ---: |",
            f"| naive extra target-section pairs | {semantic.get('naive_extra_pairs', 0)} |",
            f"| guarded extra target-section pairs | {semantic.get('guarded_extra_pairs', 0)} |",
            f"| anchor-context extra pairs | {semantic.get('anchor_extra_pairs', 0)} |",
            f"| anchor-context missing pairs | {semantic.get('anchor_missing_pairs', 0)} |",
            "",
            "## Pass Checks",
            "",
            "| Check | Passed |",
            "| --- | ---: |",
        ]
    )
    for check, passed in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{check}` | {passed} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The structure bottleneck is multi-surface: section/exercise anchors, formula targets, and semantic blocks fail for different reasons.",
            "- Controlled OCR-like repair can recover the audited surfaces, but naive semantic repair creates precision drift.",
            "- The current local environment lacks Tesseract, so this is a synthetic/free-parser OCR-structure audit rather than a real scanned-OCR benchmark.",
            "- v79 confirms the repaired web path still handles broad natural queries, but it does not claim arbitrary scanned-PDF generalization.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unify OCR-like structure-surface audits across section, formula, semantic, and web paths.")
    parser.add_argument("--v42-results", default="axiom/runs/linear_axiom_v42_parser_ocr_structure_benchmark/results.json")
    parser.add_argument("--v52-results", default="axiom/runs/linear_axiom_v52_formula_ocr_normalization/results.json")
    parser.add_argument("--v75-results", default="axiom/runs/linear_axiom_v75_semantic_combined_ocr_robustness/results.json")
    parser.add_argument("--v77-results", default="axiom/runs/linear_axiom_v77_semantic_anchor_context_guard/results.json")
    parser.add_argument("--v79-results", default="axiom/runs/linear_axiom_v79_anchor_guard_broad_web_regression_v68/results.json")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v80_unified_ocr_structure_surface_audit")
    parser.add_argument("--experiment-id", default="linear_axiom_v80_unified_ocr_structure_surface_audit")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    v42 = load_json(Path(args.v42_results))
    v52 = load_json(Path(args.v52_results))
    v75 = load_json(Path(args.v75_results))
    v77 = load_json(Path(args.v77_results))
    v79 = load_json(Path(args.v79_results))

    rows = build_surface_rows(v42=v42, v52=v52, v75=v75, v77=v77, v79=v79)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "source_artifacts": {
            "v42": args.v42_results,
            "v52": args.v52_results,
            "v75": args.v75_results,
            "v77": args.v77_results,
            "v79": args.v79_results,
        },
        "environment": {
            "tesseract_available": shutil.which("tesseract") is not None,
            "pdftoppm_available": shutil.which("pdftoppm") is not None,
            "ocrmypdf_available": shutil.which("ocrmypdf") is not None,
        },
        "surface_rows": rows,
        "pass_summary": build_pass_summary(rows, v75, v77, v79),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
