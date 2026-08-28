from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from axiom.document_parse_benchmark_experiment import normalized_formula_text
from axiom.io import read_jsonl, write_jsonl
from axiom.linear_structuring import DEFAULT_SOLUTIONS, DEFAULT_TEXTBOOK, filter_body_pages, source_role
from axiom.parser_ocr_structure_benchmark_experiment import normalize_ocr_text
from axiom.real_parser_adapter_benchmark_experiment import EXTRACTORS


DEFAULT_EVAL_SPECS = (
    ("english_fresh", "axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl"),
    ("korean_mixed", "axiom/data/eval_sets/linear_algebra_v37_multilingual_retrieval_v0.jsonl"),
    ("fresh_localized", "axiom/data/eval_sets/linear_algebra_v48_fresh_localized_alias_retrieval_v0.jsonl"),
)

SIMPLE_SECTION_RE = re.compile(r"^(?:[1-9]|10)\.\d{1,2}$")
STRICT_SECTION_RE = re.compile(r"^(?P<label>(?:[1-9]|10)\.\d{1,2})$")
INLINE_SECTION_RE = re.compile(r"^(?P<label>(?:[1-9]|10)\.\d{1,2})\s+(?P<title>[A-Za-z][A-Za-z0-9 ,;:'()/-]{2,100})$")
EXERCISE_START_RE = re.compile(r"^(?P<label>\d{1,3})\.\s*(?P<rest>.*)$")
TABLE_LIKE_RE = re.compile(r"(?:\S+\s{2,}){3,}\S+")
FORMULA_TARGET_RE = re.compile(r"[\^=\\{}()]|det\(|XDX|R\^T|A\^T|S\s*perp|Sigma|lambda", re.IGNORECASE)
FORMULA_LINE_RE = re.compile(
    r"[\^=\\{}]|(?:[A-Z]\s*[\+\-]\s*[A-Z])|(?:[A-Z]\s*[0-9])|det\(|span\{|R\^T|A\^T|XDX",
    re.IGNORECASE,
)


def parse_eval_specs(values: list[str]) -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Eval spec must be label=path: {value}")
        label, path = value.split("=", 1)
        specs.append((label, Path(path)))
    return specs


def load_eval_rows(eval_specs: list[tuple[str, Path]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, path in eval_specs:
        for row in read_jsonl(path):
            if bool(row.get("answerable", True)):
                copied = dict(row)
                copied["eval_dataset"] = label
                rows.append(copied)
    return rows


def simple_section(label: object) -> str | None:
    value = str(label)
    return value if SIMPLE_SECTION_RE.match(value) else None


def load_silver_chunks(processed_root: Path) -> list[dict[str, Any]]:
    path = processed_root / "linear_algebra_graph_section_v0" / "chunks.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing production graph-section chunks: {path}")
    return read_jsonl(path)


def silver_sections(chunks: list[dict[str, Any]]) -> set[tuple[str, str]]:
    labels: set[tuple[str, str]] = set()
    for chunk in chunks:
        section = simple_section(chunk.get("section_label"))
        if section is None:
            continue
        role = str(chunk.get("source_role"))
        if role in {"textbook", "solution_manual"}:
            labels.add((role, section))
    return labels


def silver_exercises(chunks: list[dict[str, Any]]) -> set[tuple[str, str]]:
    anchors: set[tuple[str, str]] = set()
    for chunk in chunks:
        if chunk.get("source_role") != "solution_manual" or chunk.get("exercise_label") is None:
            continue
        section = simple_section(chunk.get("section_label"))
        if section is None:
            continue
        anchors.add((section, str(chunk.get("exercise_label"))))
    return anchors


def eval_section_anchors(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    anchors: set[tuple[str, str]] = set()
    for row in rows:
        roles = [str(role) for role in row.get("expected_source_roles", [])]
        sections = [simple_section(section) for section in row.get("expected_section_labels", [])]
        roles = roles or ["textbook", "solution_manual"]
        for role in roles:
            for section in sections:
                if section is not None:
                    anchors.add((role, section))
    return anchors


def eval_exercise_anchors(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    anchors: set[tuple[str, str]] = set()
    for row in rows:
        for section in row.get("expected_section_labels", []):
            normalized_section = simple_section(section)
            if normalized_section is None:
                continue
            for exercise in row.get("expected_exercise_labels", []) or []:
                anchors.add((normalized_section, str(exercise)))
    return anchors


def formula_targets(rows: list[dict[str, Any]]) -> set[str]:
    targets: set[str] = set()
    for row in rows:
        for keyword in row.get("expected_keywords", []):
            value = str(keyword).strip()
            if FORMULA_TARGET_RE.search(value):
                targets.add(value)
    return targets


def canonical_line(line: str, mode: str) -> str:
    stripped = re.sub(r"\s+", " ", line).strip()
    if mode == "normalized_inline":
        stripped = re.sub(r"\s+", " ", normalize_ocr_text(stripped)).strip()
    return stripped


def detect_section(line: str, *, allow_inline: bool) -> str | None:
    strict = STRICT_SECTION_RE.match(line)
    if strict:
        return strict.group("label")
    inline = INLINE_SECTION_RE.match(line) if allow_inline else None
    if inline:
        return inline.group("label")
    return None


def extract_lines(
    pages: list[dict[str, Any]],
    *,
    mode: str,
) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    allow_inline = mode in {"inline_heading", "normalized_inline"}
    current_solution_section: str | None = None
    for page in pages:
        role = source_role(page)
        for index, raw_line in enumerate(str(page.get("text", "")).splitlines()):
            line = canonical_line(raw_line, mode)
            if not line:
                continue
            section = detect_section(line, allow_inline=allow_inline)
            exercise = EXERCISE_START_RE.match(line)
            if role == "solution_manual" and section is not None:
                current_solution_section = section
            lines.append(
                {
                    "page": page.get("page"),
                    "role": role,
                    "line_index": index,
                    "text": line,
                    "section_label": section,
                    "exercise_label": exercise.group("label") if role == "solution_manual" and exercise else None,
                    "exercise_section": current_solution_section if role == "solution_manual" and exercise else None,
                    "is_formula_line": bool(FORMULA_LINE_RE.search(line)),
                    "is_table_like": bool(TABLE_LIKE_RE.search(raw_line)),
                }
            )
    return lines


def detected_sections(lines: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {
        (str(line["role"]), str(line["section_label"]))
        for line in lines
        if line.get("section_label") is not None and simple_section(line.get("section_label")) is not None
    }


def detected_exercises(lines: list[dict[str, Any]]) -> set[tuple[str, str]]:
    anchors: set[tuple[str, str]] = set()
    for line in lines:
        section = simple_section(line.get("exercise_section"))
        exercise = line.get("exercise_label")
        if section is not None and exercise is not None:
            anchors.add((section, str(exercise)))
    return anchors


def detected_formula_targets(lines: list[dict[str, Any]], targets: set[str]) -> set[str]:
    normalized_lines = [normalized_formula_text(str(line["text"])) for line in lines]
    hits: set[str] = set()
    for target in targets:
        normalized_target = normalized_formula_text(target)
        if not normalized_target:
            continue
        if any(normalized_target in line for line in normalized_lines):
            hits.add(target)
    return hits


def prf(predicted: set[Any], gold: set[Any]) -> dict[str, float]:
    if not predicted and not gold:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    true_positive = len(predicted & gold)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_condition(
    *,
    adapter: str,
    mode: str,
    pages: list[dict[str, Any]],
    lines: list[dict[str, Any]],
    silver_section_set: set[tuple[str, str]],
    silver_exercise_set: set[tuple[str, str]],
    eval_section_set: set[tuple[str, str]],
    eval_exercise_set: set[tuple[str, str]],
    formula_target_set: set[str],
    extract_sec: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    section_predictions = detected_sections(lines)
    exercise_predictions = detected_exercises(lines)
    formula_predictions = detected_formula_targets(lines, formula_target_set)

    section_scores = prf(section_predictions, silver_section_set)
    exercise_scores = prf(exercise_predictions, silver_exercise_set)
    eval_section_scores = prf(section_predictions, eval_section_set)
    eval_exercise_scores = prf(exercise_predictions, eval_exercise_set)
    formula_scores = prf(formula_predictions, formula_target_set)
    role_counts = Counter(line["role"] for line in lines)
    page_role_counts = Counter(source_role(page) for page in pages)

    summary = {
        "adapter": adapter,
        "mode": mode,
        "page_count": len(pages),
        "textbook_pages": page_role_counts.get("textbook", 0),
        "solution_pages": page_role_counts.get("solution_manual", 0),
        "line_count": len(lines),
        "textbook_lines": role_counts.get("textbook", 0),
        "solution_lines": role_counts.get("solution_manual", 0),
        "detected_section_count": len(section_predictions),
        "detected_exercise_count": len(exercise_predictions),
        "formula_line_count": sum(1 for line in lines if line["is_formula_line"]),
        "table_like_line_count": sum(1 for line in lines if line["is_table_like"]),
        "section_precision": section_scores["precision"],
        "section_recall": section_scores["recall"],
        "section_f1": section_scores["f1"],
        "exercise_precision": exercise_scores["precision"],
        "exercise_recall": exercise_scores["recall"],
        "exercise_f1": exercise_scores["f1"],
        "eval_section_recall": eval_section_scores["recall"],
        "eval_exercise_recall": eval_exercise_scores["recall"],
        "formula_target_recall": formula_scores["recall"],
        "false_section_count": len(section_predictions - silver_section_set),
        "missed_section_count": len(silver_section_set - section_predictions),
        "false_exercise_count": len(exercise_predictions - silver_exercise_set),
        "missed_exercise_count": len(silver_exercise_set - exercise_predictions),
        "extract_sec": extract_sec,
    }

    rows: list[dict[str, Any]] = []
    for role, section in sorted(eval_section_set):
        rows.append(
            {
                "adapter": adapter,
                "mode": mode,
                "target_type": "eval_section",
                "role": role,
                "section": section,
                "detected": (role, section) in section_predictions,
            }
        )
    for section, exercise in sorted(eval_exercise_set):
        rows.append(
            {
                "adapter": adapter,
                "mode": mode,
                "target_type": "eval_exercise",
                "section": section,
                "exercise": exercise,
                "detected": (section, exercise) in exercise_predictions,
            }
        )
    for target in sorted(formula_target_set):
        rows.append(
            {
                "adapter": adapter,
                "mode": mode,
                "target_type": "formula_signal",
                "target": target,
                "detected": target in formula_predictions,
            }
        )
    for role, section in sorted((silver_section_set - section_predictions))[:40]:
        rows.append(
            {
                "adapter": adapter,
                "mode": mode,
                "target_type": "missed_silver_section_sample",
                "role": role,
                "section": section,
                "detected": False,
            }
        )
    for section, exercise in sorted((silver_exercise_set - exercise_predictions))[:40]:
        rows.append(
            {
                "adapter": adapter,
                "mode": mode,
                "target_type": "missed_silver_exercise_sample",
                "section": section,
                "exercise": exercise,
                "detected": False,
            }
        )
    return summary, rows


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Textbook: `{experiment['textbook']}`",
        f"- Solutions: `{experiment['solutions']}`",
        f"- Silver chunks: `{experiment['silver_chunks']}`",
        f"- Eval sets: `{', '.join(label + '=' + path for label, path in experiment['eval_sets'])}`",
        f"- Silver sections: `{experiment['silver_section_count']}`",
        f"- Silver exercises: `{experiment['silver_exercise_count']}`",
        f"- Formula targets: `{experiment['formula_target_count']}`",
        "",
        "## Structure Detection Summary",
        "",
        "| Adapter | Mode | Lines | Sections P/R/F1 | Exercises P/R/F1 | Eval section R | Eval exercise R | Formula target R | Formula lines | Table lines | Extract sec |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {adapter} | {mode} | {line_count} | {section_precision:.3f}/{section_recall:.3f}/{section_f1:.3f} | "
            "{exercise_precision:.3f}/{exercise_recall:.3f}/{exercise_f1:.3f} | {eval_section_recall:.3f} | "
            "{eval_exercise_recall:.3f} | {formula_target_recall:.3f} | {formula_line_count} | "
            "{table_like_line_count} | {extract_sec:.2f} |".format(**row)
        )
    lines.extend(["", "## Key Failures", ""])
    for row in experiment["summaries"]:
        lines.append(
            "- `{adapter}` `{mode}`: false sections={false_section_count}, missed sections={missed_section_count}, "
            "false exercises={false_exercise_count}, missed exercises={missed_exercise_count}".format(**row)
        )
    lines.extend(["", "## Missed Eval Anchors", ""])
    for row in experiment["rows"]:
        if row["target_type"] not in {"eval_section", "eval_exercise", "formula_signal"} or row["detected"]:
            continue
        if row["target_type"] == "eval_section":
            lines.append(f"- `{row['adapter']}` `{row['mode']}` missed section `{row['role']}::{row['section']}`")
        elif row["target_type"] == "eval_exercise":
            lines.append(f"- `{row['adapter']}` `{row['mode']}` missed exercise `{row['section']}::{row['exercise']}`")
        else:
            lines.append(f"- `{row['adapter']}` `{row['mode']}` missed formula signal `{row['target']}`")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark automatic line/block structure induction from local PDF parser outputs.")
    parser.add_argument("--textbook", default=str(DEFAULT_TEXTBOOK))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS))
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--adapters", nargs="+", default=["pymupdf", "pypdf", "poppler_layout"])
    parser.add_argument("--modes", nargs="+", default=["strict_lines", "inline_heading", "normalized_inline"])
    parser.add_argument(
        "--eval-set",
        action="append",
        default=[f"{label}={path}" for label, path in DEFAULT_EVAL_SPECS],
        help="Evaluation set in label=path form. May be repeated.",
    )
    parser.add_argument("--textbook-body-start-page", type=int, default=24)
    parser.add_argument("--solutions-body-start-page", type=int, default=9)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v51_automatic_layout_structure_benchmark")
    parser.add_argument("--experiment-id", default="linear_axiom_v51_automatic_layout_structure_benchmark")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    textbook = Path(args.textbook).expanduser()
    solutions = Path(args.solutions).expanduser()
    source_root = textbook.parent
    eval_specs = parse_eval_specs(args.eval_set)
    eval_rows = load_eval_rows(eval_specs)
    silver_path = Path(args.processed_root) / "linear_algebra_graph_section_v0" / "chunks.jsonl"
    silver_chunks = load_silver_chunks(Path(args.processed_root))
    silver_section_set = silver_sections(silver_chunks)
    silver_exercise_set = silver_exercises(silver_chunks)
    eval_section_set = eval_section_anchors(eval_rows)
    eval_exercise_set = eval_exercise_anchors(eval_rows)
    formula_target_set = formula_targets(eval_rows)

    summaries: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    page_cache: dict[str, tuple[list[dict[str, Any]], float]] = {}

    for adapter in args.adapters:
        if adapter not in EXTRACTORS:
            raise ValueError(f"Unknown adapter: {adapter}. Available: {', '.join(EXTRACTORS)}")
        extractor: Callable[[Path, Path], list[dict[str, Any]]] = EXTRACTORS[adapter]
        started = time.perf_counter()
        try:
            raw_textbook = extractor(textbook, source_root)
            raw_solutions = extractor(solutions, source_root)
        except Exception as exc:
            failures.append({"adapter": adapter, "error": str(exc)})
            continue
        extract_sec = time.perf_counter() - started
        pages = filter_body_pages(raw_textbook, args.textbook_body_start_page) + filter_body_pages(
            raw_solutions, args.solutions_body_start_page
        )
        page_cache[adapter] = (pages, extract_sec)

    for adapter, (pages, extract_sec) in page_cache.items():
        for mode in args.modes:
            if mode not in {"strict_lines", "inline_heading", "normalized_inline"}:
                raise ValueError(f"Unknown mode: {mode}")
            lines = extract_lines(pages, mode=mode)
            summary, rows = evaluate_condition(
                adapter=adapter,
                mode=mode,
                pages=pages,
                lines=lines,
                silver_section_set=silver_section_set,
                silver_exercise_set=silver_exercise_set,
                eval_section_set=eval_section_set,
                eval_exercise_set=eval_exercise_set,
                formula_target_set=formula_target_set,
                extract_sec=extract_sec,
            )
            summaries.append(summary)
            all_rows.extend(rows)

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "textbook": str(textbook),
        "solutions": str(solutions),
        "processed_root": args.processed_root,
        "silver_chunks": str(silver_path),
        "eval_sets": [(label, str(path)) for label, path in eval_specs],
        "adapters": args.adapters,
        "modes": args.modes,
        "silver_section_count": len(silver_section_set),
        "silver_exercise_count": len(silver_exercise_set),
        "eval_section_count": len(eval_section_set),
        "eval_exercise_count": len(eval_exercise_set),
        "formula_target_count": len(formula_target_set),
        "formula_targets": sorted(formula_target_set),
        "failures": failures,
        "summaries": summaries,
        "rows": all_rows,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    print(markdown_summary(experiment))
    if failures:
        print("Adapter failures:", json.dumps(failures, ensure_ascii=False))


if __name__ == "__main__":
    main()
