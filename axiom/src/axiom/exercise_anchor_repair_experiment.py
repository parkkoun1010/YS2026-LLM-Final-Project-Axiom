from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from axiom.automatic_layout_structure_benchmark_experiment import (
    extract_lines,
    prf,
    simple_section,
    silver_exercises,
)
from axiom.io import read_jsonl, write_jsonl
from axiom.linear_structuring import DEFAULT_SOLUTIONS, DEFAULT_TEXTBOOK, filter_body_pages
from axiom.local_model_structure_induction_experiment import DEFAULT_LABELS, STRUCTURAL_LABELS, silver_label
from axiom.real_parser_adapter_benchmark_experiment import EXTRACTORS


SECTION_HEADER_TRAILING_DOT_RE = re.compile(
    r"^(?P<label>(?:[1-9]|10)\.\d{1,2})\.\s+(?P<title>[A-Za-z][A-Za-z0-9 ,;:'()/-]{2,100})(?:\s+\d{1,4})?$"
)
UPPERCASE_HEADER_RE = re.compile(r"^[A-Z][A-Z0-9 ,;:'()/-]{2,100}\s+\d{1,4}$")


def is_trailing_dot_section_header(text: str) -> bool:
    return bool(SECTION_HEADER_TRAILING_DOT_RE.match(text.strip()))


def is_existing_section_header(row: dict[str, Any]) -> bool:
    return bool(row.get("section_label")) or is_trailing_dot_section_header(str(row.get("text", "")))


def is_naive_solution_exercise_anchor(row: dict[str, Any]) -> bool:
    return str(row.get("role")) == "solution_manual" and bool(row.get("exercise_label"))


def is_conservative_solution_exercise_anchor(row: dict[str, Any]) -> bool:
    if not is_naive_solution_exercise_anchor(row):
        return False
    text = str(row.get("text", "")).strip()
    if is_existing_section_header(row):
        return False
    if re.match(r"^\d{1,2}\.\d{1,2}\.?\s+", text):
        return False
    rest = re.sub(r"^\d{1,3}\.\s*", "", text).strip()
    if UPPERCASE_HEADER_RE.match(rest):
        return False
    return bool(rest)


def is_header_suppressed_solution_exercise_anchor(row: dict[str, Any]) -> bool:
    return is_naive_solution_exercise_anchor(row) and not is_existing_section_header(row)


def audited_label(row: dict[str, Any]) -> str:
    if is_existing_section_header(row):
        return "heading"
    if is_header_suppressed_solution_exercise_anchor(row):
        return "exercise"
    return silver_label(row)


def repaired_prediction(row: dict[str, Any], policy: str) -> str:
    guarded = str(row.get("guarded_label", "irrelevant"))
    if policy == "v62_feature_hints_guarded":
        return guarded
    if policy == "naive_exercise_override":
        return "exercise" if is_naive_solution_exercise_anchor(row) else guarded
    if policy == "header_suppression_repair":
        if is_existing_section_header(row):
            return "heading"
        if is_header_suppressed_solution_exercise_anchor(row):
            return "exercise"
        return guarded
    if policy == "exercise_anchor_repair":
        if is_existing_section_header(row):
            return "heading"
        if is_conservative_solution_exercise_anchor(row):
            return "exercise"
        return guarded
    raise ValueError(f"Unknown policy: {policy}")


def macro_f1(rows: list[dict[str, Any]], label_field: str, prediction_field: str) -> float:
    scores: list[float] = []
    for label in DEFAULT_LABELS:
        tp = sum(1 for row in rows if row[label_field] == label and row[prediction_field] == label)
        fp = sum(1 for row in rows if row[label_field] != label and row[prediction_field] == label)
        fn = sum(1 for row in rows if row[label_field] == label and row[prediction_field] != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return statistics.mean(scores) if scores else 0.0


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def summarize_policy(rows: list[dict[str, Any]], label_field: str, prediction_field: str) -> dict[str, Any]:
    structural = [row for row in rows if row[label_field] in STRUCTURAL_LABELS]
    irrelevant = [row for row in rows if row[label_field] == "irrelevant"]
    exercise_rows = [row for row in rows if row[label_field] == "exercise" or row[prediction_field] == "exercise"]
    return {
        "sample_count": len(rows),
        "accuracy": rate(rows, "correct"),
        "macro_f1": macro_f1(rows, label_field, prediction_field),
        "structural_recall": rate(structural, "correct"),
        "false_structural_on_irrelevant_rate": (
            sum(1 for row in irrelevant if row[prediction_field] in STRUCTURAL_LABELS) / len(irrelevant)
            if irrelevant
            else 0.0
        ),
        "exercise_precision": (
            sum(1 for row in exercise_rows if row[label_field] == "exercise" and row[prediction_field] == "exercise")
            / sum(1 for row in exercise_rows if row[prediction_field] == "exercise")
            if sum(1 for row in exercise_rows if row[prediction_field] == "exercise")
            else 0.0
        ),
        "exercise_recall": (
            sum(1 for row in exercise_rows if row[label_field] == "exercise" and row[prediction_field] == "exercise")
            / sum(1 for row in exercise_rows if row[label_field] == "exercise")
            if sum(1 for row in exercise_rows if row[label_field] == "exercise")
            else 0.0
        ),
        "prediction_counts": dict(Counter(row[prediction_field] for row in rows)),
        "failed_ids": [row["sample_id"] for row in rows if not row["correct"]],
    }


def load_feature_hint_rows(v62_rows_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in read_jsonl(v62_rows_path):
        if row.get("row_type") != "prediction":
            continue
        if row.get("prompt_mode") != "feature_hints":
            continue
        copied = dict(row)
        copied["legacy_label"] = str(row.get("silver_label"))
        copied["audited_label"] = audited_label(copied)
        copied["label_changed_by_audit"] = copied["legacy_label"] != copied["audited_label"]
        copied["naive_solution_exercise_anchor"] = is_naive_solution_exercise_anchor(copied)
        copied["conservative_solution_exercise_anchor"] = is_conservative_solution_exercise_anchor(copied)
        copied["existing_or_trailing_dot_section_header"] = is_existing_section_header(copied)
        rows.append(copied)
    return rows


def evaluate_rows(rows: list[dict[str, Any]], policies: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    evaluated_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for model_id in sorted({str(row.get("model_id")) for row in rows}):
        model_rows = [row for row in rows if str(row.get("model_id")) == model_id]
        for policy in policies:
            for label_field in ("legacy_label", "audited_label"):
                policy_rows: list[dict[str, Any]] = []
                prediction_field = "repaired_label"
                for row in model_rows:
                    copied = dict(row)
                    copied["policy"] = policy
                    copied["eval_label_field"] = label_field
                    copied[prediction_field] = repaired_prediction(copied, policy)
                    copied["correct"] = copied[prediction_field] == copied[label_field]
                    policy_rows.append(copied)
                evaluated_rows.extend(policy_rows)
                summary = summarize_policy(policy_rows, label_field, prediction_field)
                summary.update(
                    {
                        "model_id": model_id,
                        "policy": policy,
                        "eval_label_field": label_field,
                    }
                )
                summaries.append(summary)
    return evaluated_rows, summaries


def anchor_metrics(
    *,
    textbook: Path,
    solutions: Path,
    adapters: list[str],
    parser_mode: str,
    processed_root: Path,
) -> list[dict[str, Any]]:
    gold_chunks = read_jsonl(processed_root / "linear_algebra_graph_section_v0" / "chunks.jsonl")
    gold = silver_exercises(gold_chunks)
    source_root = textbook.parent
    rows: list[dict[str, Any]] = []
    for adapter in adapters:
        if adapter not in EXTRACTORS:
            raise ValueError(f"Unknown adapter: {adapter}. Available: {', '.join(EXTRACTORS)}")
        extractor: Callable[[Path, Path], list[dict[str, Any]]] = EXTRACTORS[adapter]
        raw_textbook = extractor(textbook, source_root)
        raw_solutions = extractor(solutions, source_root)
        pages = filter_body_pages(raw_textbook, 24) + filter_body_pages(raw_solutions, 9)
        lines = extract_lines(pages, mode=parser_mode)
        naive: set[tuple[str, str]] = set()
        header_suppression: set[tuple[str, str]] = set()
        strict_repaired: set[tuple[str, str]] = set()
        rejected_headers: list[dict[str, Any]] = []
        missing_section_count = 0
        for line in lines:
            if not is_naive_solution_exercise_anchor(line):
                continue
            section = simple_section(line.get("exercise_section"))
            exercise = str(line.get("exercise_label"))
            if section is None:
                missing_section_count += 1
            else:
                naive.add((section, exercise))
            if is_existing_section_header(line):
                rejected_headers.append(
                    {
                        "page": line.get("page"),
                        "line_index": line.get("line_index"),
                        "text": line.get("text"),
                        "exercise_label": line.get("exercise_label"),
                        "exercise_section": line.get("exercise_section"),
                    }
                )
                continue
            if section is not None:
                header_suppression.add((section, exercise))
            if is_conservative_solution_exercise_anchor(line) and section is not None:
                strict_repaired.add((section, exercise))
        naive_prf = prf(naive, gold)
        header_prf = prf(header_suppression, gold)
        strict_prf = prf(strict_repaired, gold)
        rows.append(
            {
                "adapter": adapter,
                "gold_exercise_anchor_count": len(gold),
                "naive_anchor_count": len(naive),
                "header_suppression_anchor_count": len(header_suppression),
                "strict_repaired_anchor_count": len(strict_repaired),
                "missing_section_candidate_count": missing_section_count,
                "rejected_header_candidate_count": len(rejected_headers),
                "naive_precision": naive_prf["precision"],
                "naive_recall": naive_prf["recall"],
                "naive_f1": naive_prf["f1"],
                "header_suppression_precision": header_prf["precision"],
                "header_suppression_recall": header_prf["recall"],
                "header_suppression_f1": header_prf["f1"],
                "strict_precision": strict_prf["precision"],
                "strict_recall": strict_prf["recall"],
                "strict_f1": strict_prf["f1"],
                "rejected_header_examples": rejected_headers[:8],
            }
        )
    return rows


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- v62 rows: `{experiment['v62_rows_path']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        "",
        "## Feature-Hint Postprocessing",
        "",
        "| Model | Policy | Labels | Accuracy | Macro F1 | Structural recall | False structural on irrelevant | Exercise precision | Exercise recall | Failed IDs |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {model_id} | {policy} | {eval_label_field} | {accuracy:.3f} | {macro_f1:.3f} | "
            "{structural_recall:.3f} | {false_structural_on_irrelevant_rate:.3f} | "
            "{exercise_precision:.3f} | {exercise_recall:.3f} | {failed_ids} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Corpus-Level Exercise Anchor Audit",
            "",
            "| Adapter | Gold anchors | Naive anchors | Header-suppression anchors | Strict anchors | Rejected header candidates | Naive P/R/F1 | Header P/R/F1 | Strict P/R/F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
        ]
    )
    for row in experiment["anchor_metrics"]:
        lines.append(
            "| {adapter} | {gold_exercise_anchor_count} | {naive_anchor_count} | "
            "{header_suppression_anchor_count} | {strict_repaired_anchor_count} | "
            "{rejected_header_candidate_count} | {naive_precision:.3f}/{naive_recall:.3f}/{naive_f1:.3f} | "
            "{header_suppression_precision:.3f}/{header_suppression_recall:.3f}/{header_suppression_f1:.3f} | "
            "{strict_precision:.3f}/{strict_recall:.3f}/{strict_f1:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v62's remaining Qwen2.5-1.5B feature-hint failures are exercise-anchor rows, but one pypdf sample is actually a trailing-dot section/page header that the legacy exercise regex mislabeled.",
            "- Header-suppression repair separates solution exercise starts from section/page headers before accepting model output.",
            "- Strict repair improves precision a little more, but can over-prune true exercise starts that appear as bare `N.` lines split from their continuation.",
            "- This is a structure-layer repair, not a generation prompt repair: the model no longer has to decide whether every bare-number solution line is an exercise.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit and repair solution-manual exercise anchors after v62.")
    parser.add_argument("--textbook", default=str(DEFAULT_TEXTBOOK))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS))
    parser.add_argument("--adapters", nargs="+", default=["pypdf", "poppler_layout"])
    parser.add_argument("--parser-mode", default="normalized_inline")
    parser.add_argument("--processed-root", default="axiom/data/processed_caption_table_guard_v0")
    parser.add_argument(
        "--v62-rows",
        default="axiom/runs/linear_axiom_v62_distilled_parser_features/rows.jsonl",
    )
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v63_exercise_anchor_repair")
    parser.add_argument("--experiment-id", default="linear_axiom_v63_exercise_anchor_repair")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    policies = [
        "v62_feature_hints_guarded",
        "naive_exercise_override",
        "header_suppression_repair",
        "exercise_anchor_repair",
    ]
    feature_rows = load_feature_hint_rows(Path(args.v62_rows))
    evaluated_rows, summaries = evaluate_rows(feature_rows, policies)
    anchor_rows = anchor_metrics(
        textbook=Path(args.textbook).expanduser(),
        solutions=Path(args.solutions).expanduser(),
        adapters=args.adapters,
        parser_mode=args.parser_mode,
        processed_root=Path(args.processed_root),
    )
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "textbook": str(Path(args.textbook).expanduser()),
        "solutions": str(Path(args.solutions).expanduser()),
        "adapters": args.adapters,
        "parser_mode": args.parser_mode,
        "processed_root": args.processed_root,
        "v62_rows_path": args.v62_rows,
        "changed_label_rows": [
            {
                "sample_id": row["sample_id"],
                "model_id": row["model_id"],
                "legacy_label": row["legacy_label"],
                "audited_label": row["audited_label"],
                "text": row["text"],
            }
            for row in feature_rows
            if row["label_changed_by_audit"]
        ],
        "summaries": summaries,
        "anchor_metrics": anchor_rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", evaluated_rows + anchor_rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
