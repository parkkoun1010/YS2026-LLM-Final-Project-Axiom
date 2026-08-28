from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from axiom.automatic_layout_structure_benchmark_experiment import (
    DEFAULT_EVAL_SPECS,
    FORMULA_TARGET_RE,
    INLINE_SECTION_RE,
    STRICT_SECTION_RE,
    parse_eval_specs,
)
from axiom.document_parse_benchmark_experiment import normalized_formula_text
from axiom.io import read_jsonl, write_jsonl
from axiom.linear_structuring import DEFAULT_SOLUTIONS, DEFAULT_TEXTBOOK, filter_body_pages, source_role
from axiom.parser_ocr_structure_benchmark_experiment import normalize_ocr_text
from axiom.real_parser_adapter_benchmark_experiment import EXTRACTORS


TRANSPOSE_TOKEN_RE = re.compile(r"\b([A-ZΣ])\s*T\b")
COMPACT_TRANSPOSE_RE = re.compile(r"\b([A-ZΣ])T(?=[A-ZΣA-Za-z0-9({^]|$)")
SPACED_MA_RE = re.compile(r"\bm\s*_?\s*A\s*\(", re.IGNORECASE)


def load_eval_rows(eval_specs: list[tuple[str, Path]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, path in eval_specs:
        for row in read_jsonl(path):
            if bool(row.get("answerable", True)):
                copied = dict(row)
                copied["eval_dataset"] = label
                rows.append(copied)
    return rows


def formula_keywords(row: dict[str, Any]) -> list[str]:
    keywords: list[str] = []
    for keyword in row.get("expected_keywords", []):
        value = str(keyword).strip()
        if FORMULA_TARGET_RE.search(value):
            keywords.append(value)
    return keywords


def normalize_formula_aliases(text: str) -> str:
    normalized = normalize_ocr_text(text)
    normalized = normalized.replace("−", "-")
    normalized = normalized.replace("×", "x")
    normalized = normalized.replace("∗", "*")
    normalized = normalized.replace("ϵ", "epsilon")
    normalized = normalized.replace("ε", "epsilon")
    normalized = normalized.replace("λ", "lambda")
    normalized = normalized.replace("Λ", "lambda")
    normalized = normalized.replace("Σ", "SigmaMatrix")
    normalized = normalized.replace("σ", "sigma_scalar")
    normalized = normalized.replace("⊥", "perp")
    normalized = normalized.replace("⟂", "perp")
    normalized = normalized.replace("ᵀ", "^T")
    normalized = normalized.replace("⊤", "^T")
    normalized = SPACED_MA_RE.sub("mA(", normalized)
    normalized = TRANSPOSE_TOKEN_RE.sub(r"\1^T", normalized)
    normalized = COMPACT_TRANSPOSE_RE.sub(r"\1^T", normalized)
    normalized = re.sub(r"(?i)\bs\s+perp\b", "Sperp", normalized)
    normalized = re.sub(r"(?i)\bs\^?perp\b", "Sperp", normalized)
    normalized = normalized.replace("m_A", "mA")
    normalized = normalized.replace("m A", "mA")
    normalized = normalized.replace("det(rl-A)", "det(rI-A)")
    normalized = normalized.replace("det(r1-A)", "det(rI-A)")
    return re.sub(r"\s+", "", normalized.lower())


def formula_key(text: str, mode: str) -> str:
    if mode == "literal":
        return normalized_formula_text(text)
    if mode == "ocr_basic":
        return normalized_formula_text(normalize_ocr_text(text))
    if mode == "formula_alias":
        return normalize_formula_aliases(text)
    raise ValueError(f"Unknown formula normalization mode: {mode}")


def target_key(target: str, mode: str) -> str:
    if target == "Sigma" and mode == "formula_alias":
        return "sigmamatrix"
    return formula_key(target, mode)


def formula_alias_target_match(target: str, key: str) -> bool:
    if target == "A^T A":
        return "a^ta" in key
    if target == "A^T b":
        return "a^tb" in key
    if target == "R^T R":
        return re.search(r"(?<![a-z0-9])r\^tr(?![a-z0-9])", key) is not None
    if target == "XDX":
        return re.search(r"(?<![a-z0-9])xdx(?![a-z0-9])", key) is not None
    if target == "Sigma":
        return "sigmamatrix" in key
    if target == "lambda":
        return "lambda" in key
    if target == "S perp":
        return "sperp" in key
    if target == "m_A(A)=0":
        return "ma(a)=0" in key
    if target == "det(rI - A)":
        return "det(ri-a)" in key
    return target_key(target, "formula_alias") in key


def target_matches_line(target: str, line: str, mode: str) -> bool:
    if mode == "formula_alias":
        return formula_alias_target_match(target, formula_key(line, mode))
    key = target_key(target, mode)
    if not key:
        return False
    return key in formula_key(line, mode)


def detect_section(line: str, *, allow_inline: bool = True) -> str | None:
    strict = STRICT_SECTION_RE.match(line)
    if strict:
        return strict.group("label")
    inline = INLINE_SECTION_RE.match(line) if allow_inline else None
    if inline:
        return inline.group("label")
    return None


def extract_section_lines(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    current_section_by_role: dict[str, str | None] = {"textbook": None, "solution_manual": None}
    for page in pages:
        role = source_role(page)
        for index, raw_line in enumerate(str(page.get("text", "")).splitlines()):
            line = re.sub(r"\s+", " ", raw_line).strip()
            if not line:
                continue
            section = detect_section(line)
            if section is not None:
                current_section_by_role[role] = section
            lines.append(
                {
                    "role": role,
                    "page": page.get("page"),
                    "line_index": index,
                    "section_label": current_section_by_role.get(role),
                    "text": line,
                }
            )
    return lines


def expected_roles(row: dict[str, Any]) -> list[str]:
    roles = [str(role) for role in row.get("expected_source_roles", [])]
    return roles or ["textbook", "solution_manual"]


def row_candidate_lines(row: dict[str, Any], lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    roles = set(expected_roles(row))
    sections = {str(section) for section in row.get("expected_section_labels", [])}
    selected = [
        line
        for line in lines
        if str(line.get("role")) in roles
        and (not sections or str(line.get("section_label")) in sections)
    ]
    return selected if selected else [line for line in lines if str(line.get("role")) in roles]


def evaluate_condition(
    *,
    adapter: str,
    mode: str,
    lines: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    extract_sec: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    formula_rows = [row for row in eval_rows if formula_keywords(row)]
    all_targets = sorted({target for row in formula_rows for target in formula_keywords(row)})
    line_texts = [str(line["text"]) for line in lines]
    global_hits = {
        target: [line for line in line_texts if target_matches_line(target, line, mode)]
        for target in all_targets
    }
    global_detected = {target for target, hit_lines in global_hits.items() if hit_lines}

    outputs: list[dict[str, Any]] = []
    section_target_total = 0
    section_target_hits = 0
    row_all_hits = 0
    for row in formula_rows:
        candidates = row_candidate_lines(row, lines)
        targets = formula_keywords(row)
        hits: dict[str, bool] = {}
        examples: dict[str, str | None] = {}
        for target in targets:
            section_target_total += 1
            matching = [line for line in candidates if target_matches_line(target, str(line["text"]), mode)]
            hit = bool(matching)
            hits[target] = hit
            examples[target] = str(matching[0]["text"]) if matching else None
            if hit:
                section_target_hits += 1
        if targets and all(hits.values()):
            row_all_hits += 1
        outputs.append(
            {
                "adapter": adapter,
                "mode": mode,
                "eval_dataset": row.get("eval_dataset"),
                "id": row["id"],
                "sections": row.get("expected_section_labels", []),
                "roles": expected_roles(row),
                "targets": targets,
                "target_hits": hits,
                "hit_examples": examples,
                "all_formula_targets_hit": bool(targets and all(hits.values())),
            }
        )

    target_stats = {
        target: {
            "global_hit": target in global_detected,
            "global_hit_count": len(global_hits[target]),
            "first_global_hit": global_hits[target][0] if global_hits[target] else None,
            "section_hit_count": sum(1 for row in outputs if row["target_hits"].get(target)),
            "section_total": sum(1 for row in outputs if target in row["targets"]),
        }
        for target in all_targets
    }
    summary = {
        "adapter": adapter,
        "mode": mode,
        "line_count": len(lines),
        "formula_row_count": len(formula_rows),
        "target_count": len(all_targets),
        "global_target_recall": len(global_detected) / len(all_targets) if all_targets else 0.0,
        "section_target_recall": section_target_hits / section_target_total if section_target_total else 0.0,
        "row_all_formula_rate": row_all_hits / len(formula_rows) if formula_rows else 0.0,
        "extract_sec": extract_sec,
        "target_stats": target_stats,
        "missed_global_targets": [target for target in all_targets if target not in global_detected],
        "section_missed_targets": [
            target
            for target, stat in target_stats.items()
            if stat["section_hit_count"] < stat["section_total"]
        ],
    }
    return summary, outputs


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Textbook: `{experiment['textbook']}`",
        f"- Solutions: `{experiment['solutions']}`",
        f"- Eval sets: `{', '.join(label + '=' + path for label, path in experiment['eval_sets'])}`",
        "",
        "## Formula Normalization Summary",
        "",
        "| Adapter | Mode | Lines | Targets | Global target R | Section target R | Row all-formula rate | Extract sec |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {adapter} | {mode} | {line_count} | {target_count} | {global_target_recall:.3f} | "
            "{section_target_recall:.3f} | {row_all_formula_rate:.3f} | {extract_sec:.2f} |".format(**row)
        )
    lines.extend(["", "## Target-Level Misses", ""])
    for row in experiment["summaries"]:
        lines.append(
            f"- `{row['adapter']}` `{row['mode']}` missed global: {row['missed_global_targets']}; "
            f"missed in expected sections: {row['section_missed_targets']}"
        )
    lines.extend(["", "## First Hits Under Best Mode", ""])
    best_rows = [row for row in experiment["summaries"] if row["mode"] == "formula_alias"]
    for row in best_rows:
        lines.append(f"### {row['adapter']}")
        for target, stat in row["target_stats"].items():
            lines.append(f"- `{target}`: {stat['first_global_hit'] or 'MISS'}")
    lines.extend(["", "## Failed Row Targets", ""])
    for row in experiment["rows"]:
        if row["all_formula_targets_hit"]:
            continue
        missed = [target for target, hit in row["target_hits"].items() if not hit]
        lines.append(
            f"- `{row['adapter']}` `{row['mode']}` `{row['eval_dataset']}` `{row['id']}` missed {missed}"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark formula/OCR normalization over local PDF parser outputs.")
    parser.add_argument("--textbook", default=str(DEFAULT_TEXTBOOK))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS))
    parser.add_argument("--adapters", nargs="+", default=["pymupdf", "pypdf", "poppler_layout"])
    parser.add_argument("--modes", nargs="+", default=["literal", "ocr_basic", "formula_alias"])
    parser.add_argument(
        "--eval-set",
        action="append",
        default=[f"{label}={path}" for label, path in DEFAULT_EVAL_SPECS],
        help="Evaluation set in label=path form. May be repeated.",
    )
    parser.add_argument("--textbook-body-start-page", type=int, default=24)
    parser.add_argument("--solutions-body-start-page", type=int, default=9)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v52_formula_ocr_normalization")
    parser.add_argument("--experiment-id", default="linear_axiom_v52_formula_ocr_normalization")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    textbook = Path(args.textbook).expanduser()
    solutions = Path(args.solutions).expanduser()
    source_root = textbook.parent
    eval_specs = parse_eval_specs(args.eval_set)
    eval_rows = load_eval_rows(eval_specs)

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
        lines = extract_section_lines(pages)
        for mode in args.modes:
            summary, rows = evaluate_condition(
                adapter=adapter,
                mode=mode,
                lines=lines,
                eval_rows=eval_rows,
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
        "eval_sets": [(label, str(path)) for label, path in eval_specs],
        "adapters": args.adapters,
        "modes": args.modes,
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
