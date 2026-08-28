from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.cross_parser_semantic_registry_experiment import (
    DEFAULT_ADAPTERS,
    DEFAULT_EVAL_SET,
    DEFAULT_PARSER_ROOT,
    LABEL_TO_KIND,
    MARKER_RE,
    build_registry,
    evaluate_registry,
    load_parser_chunks,
    normalize_text,
    related_sections,
)
from axiom.io import read_jsonl, write_jsonl


DIGIT_TO_OCR = {
    "0": "O",
    "1": "l",
    "2": "Z",
    "3": "E",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
    "9": "g",
}
OCR_TO_DIGIT = {
    "0": "0",
    "O": "0",
    "o": "0",
    "D": "0",
    "d": "0",
    "1": "1",
    "l": "1",
    "I": "1",
    "i": "1",
    "|": "1",
    "2": "2",
    "Z": "2",
    "z": "2",
    "3": "3",
    "E": "3",
    "e": "3",
    "4": "4",
    "A": "4",
    "a": "4",
    "5": "5",
    "S": "5",
    "s": "5",
    "6": "6",
    "G": "6",
    "g": "9",
    "7": "7",
    "T": "7",
    "t": "7",
    "8": "8",
    "B": "8",
    "b": "8",
    "9": "9",
    "q": "9",
}
OCR_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<label>Definition|Theorem|Corollary|Lemma|Example)\s+"
    r"(?P<number>[0-9OoDdIl|ZzEeAaSsGgTtBbq]{1,4})(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def corrupt_marker_number(number: str) -> str:
    return "".join(DIGIT_TO_OCR.get(char, char) for char in number)


def corrupt_semantic_numbers(text: str) -> str:
    normalized = normalize_text(text, ligatures=True)

    def replace(match: re.Match[str]) -> str:
        return f"{match.group('label')} {corrupt_marker_number(match.group('number'))}"

    return MARKER_RE.sub(replace, normalized)


def corrupt_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    corrupted: list[dict[str, Any]] = []
    for chunk in chunks:
        copied = dict(chunk)
        copied["text"] = corrupt_semantic_numbers(str(chunk.get("text", "")))
        copied["ocr_number_corrupted"] = True
        corrupted.append(copied)
    return corrupted


def normalize_ocr_number(raw_number: str) -> str | None:
    digits: list[str] = []
    for char in raw_number:
        digit = OCR_TO_DIGIT.get(char)
        if digit is None:
            return None
        digits.append(digit)
    number = "".join(digits)
    if not re.fullmatch(r"\d{1,4}", number):
        return None
    return number


def extract_number_repaired_markers_from_chunk(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    normalized = normalize_text(str(chunk.get("text", "")), ligatures=True)
    markers: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for match in OCR_NUMBER_RE.finditer(normalized):
        label = match.group("label").title()
        number = normalize_ocr_number(match.group("number"))
        if not number:
            continue
        section = str(chunk.get("section_label") or "").strip()
        key = (label.lower(), number, section)
        if key in seen:
            continue
        seen.add(key)
        start = max(0, match.start() - 140)
        end = min(len(normalized), match.end() + 260)
        markers.append(
            {
                "kind": LABEL_TO_KIND[label.lower()],
                "label": label,
                "number": number,
                "marker": f"{label} {number}",
                "raw_marker": f"{label} {match.group('number')}",
                "section": section,
                "source_role": str(chunk.get("source_role") or ""),
                "adapter": str(chunk.get("parser_adapter")),
                "chunk_id": str(chunk.get("chunk_id")),
                "page": chunk.get("page"),
                "snippet": normalized[start:end],
            }
        )
    return markers


def build_number_repaired_registry(
    chunks: list[dict[str, Any]],
    *,
    adapters: list[str],
    min_adapters: int,
    name: str,
    hierarchical: bool,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        if str(chunk.get("parser_adapter")) not in adapters:
            continue
        for marker in extract_number_repaired_markers_from_chunk(chunk):
            grouped[(marker["kind"], marker["number"], marker["section"])].append(marker)

    raw_entries: list[dict[str, Any]] = []
    for (kind, number, section), markers in sorted(grouped.items()):
        adapter_names = sorted({str(marker["adapter"]) for marker in markers})
        label = next(marker["label"] for marker in markers)
        pages = sorted({str(marker.get("page")) for marker in markers if marker.get("page") is not None})
        raw_entries.append(
            {
                "kind": kind,
                "label": label,
                "number": number,
                "marker": f"{label} {number}",
                "raw_markers_sample": sorted({str(marker.get("raw_marker")) for marker in markers})[:8],
                "section": section,
                "adapter_count": len(adapter_names),
                "adapters": adapter_names,
                "occurrence_count": len(markers),
                "chunk_ids": [marker["chunk_id"] for marker in markers[:8]],
                "pages": pages[:8],
                "sample": markers[0]["snippet"],
            }
        )

    if hierarchical:
        entries = []
        for entry in raw_entries:
            related = [
                other
                for other in raw_entries
                if other["kind"] == entry["kind"]
                and other["number"] == entry["number"]
                and related_sections(str(entry.get("section") or ""), str(other.get("section") or ""))
            ]
            combined_adapters = sorted({adapter for item in related for adapter in item.get("adapters", [])})
            if len(combined_adapters) < min_adapters:
                continue
            copied = dict(entry)
            copied["adapter_count"] = len(combined_adapters)
            copied["adapters"] = combined_adapters
            copied["hierarchical_support_sections"] = sorted(
                {str(item.get("section")) for item in related if item.get("section")}
            )
            copied["hierarchical_support_entry_count"] = len(related)
            entries.append(copied)
    else:
        entries = [entry for entry in raw_entries if int(entry["adapter_count"]) >= min_adapters]

    by_target: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_target[(entry["kind"], entry["number"])].append(entry)
    ambiguous = {
        f"{kind}:{number}": sorted({str(entry["section"]) for entry in target_entries if entry["section"]})
        for (kind, number), target_entries in by_target.items()
        if len({str(entry["section"]) for entry in target_entries if entry["section"]}) > 1
    }
    return {
        "name": name,
        "number_ocr_repaired": True,
        "hierarchical": hierarchical,
        "adapters": adapters,
        "min_adapters": min_adapters,
        "entries": entries,
        "entry_count": len(entries),
        "unique_target_count": len(by_target),
        "ambiguous_target_count": len(ambiguous),
        "ambiguous_targets_sample": dict(list(sorted(ambiguous.items()))[:20]),
    }


def summarize_number_damage(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    clean_numeric_markers = 0
    repaired_numeric_markers = 0
    corrupted_number_hits = 0
    for chunk in chunks:
        text = str(chunk.get("text", ""))
        clean_numeric_markers += len(MARKER_RE.findall(normalize_text(text, ligatures=True)))
        repaired_numeric_markers += len(extract_number_repaired_markers_from_chunk(chunk))
        corrupted_number_hits += len(OCR_NUMBER_RE.findall(normalize_text(text, ligatures=True)))
    return {
        "chunk_count": len(chunks),
        "clean_numeric_markers_without_number_repair": clean_numeric_markers,
        "numeric_markers_after_number_repair": repaired_numeric_markers,
        "corrupted_number_hits": corrupted_number_hits,
    }


def pass_summary(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    damaged_raw = summaries.get("number_ocr_corrupted_raw_hierarchical_consensus_2plus", {})
    repaired = summaries.get("number_ocr_repaired_hierarchical_consensus_2plus", {})
    single = summaries.get("number_ocr_repaired_single_parser", {})
    checks = {
        "number_damage_collapses_raw_coverage": float(
            damaged_raw.get("answerable_target_coverage_rate", 1.0)
        )
        < 0.5,
        "number_repair_answerable_coverage_is_one": abs(
            float(repaired.get("answerable_target_coverage_rate", 0.0)) - 1.0
        )
        < 1e-9,
        "number_repair_section_match_is_one": abs(
            float(repaired.get("answerable_section_match_rate", 0.0)) - 1.0
        )
        < 1e-9,
        "number_repair_missing_rejection_is_one": abs(
            float(repaired.get("semantic_missing_rejection_rate", 0.0)) - 1.0
        )
        < 1e-9,
        "single_parser_still_has_subsection_gap": float(single.get("answerable_target_coverage_rate", 1.0)) < 1.0,
    }
    return {"checks": checks, "passed": all(checks.values())}


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Parser root: `{experiment['parser_root']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Overall passed: `{experiment['pass_summary']['passed']}`",
        "",
        "## OCR Number Damage",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for key, value in experiment["number_damage"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Condition Summary",
            "",
            "| Condition | Entries | Unique targets | Answerable coverage | Section match | Missing rejection | Avg confidence | Failed IDs |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for name, row in experiment["summaries"].items():
        lines.append(
            f"| {name} | {row['entry_count']} | {row['unique_target_count']} | "
            f"{row['answerable_target_coverage_rate']:.3f} | {row['answerable_section_match_rate']:.3f} | "
            f"{row['semantic_missing_rejection_rate']:.3f} | {row['avg_answerable_adapter_confidence']:.2f} | "
            f"{row['failed_ids']} |"
        )
    lines.extend(["", "## Pass Checks", "", "| Check | Passed |", "| --- | ---: |"])
    for key, value in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v72 stress-tests semantic block registry induction when OCR-like noise damages the numeric identifier, not the label word.",
            "- The raw registry collapses because `Definition lSg` or `Theorem T` no longer matches a digit-only semantic marker pattern.",
            "- Conservative number OCR normalization repairs controlled confusions before registry induction.",
            "- Single-parser repair still keeps the v70 subsection drift gap, so hierarchy-aware cross-parser consensus remains necessary.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit semantic number registry robustness under OCR-like noise.")
    parser.add_argument("--parser-root", default=str(DEFAULT_PARSER_ROOT))
    parser.add_argument("--eval-set", default=str(DEFAULT_EVAL_SET))
    parser.add_argument("--adapters", nargs="+", default=list(DEFAULT_ADAPTERS))
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v72_semantic_number_ocr_robustness")
    parser.add_argument("--experiment-id", default="linear_axiom_v72_semantic_number_ocr_robustness")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    rows = read_jsonl(args.eval_set)
    clean_chunks = load_parser_chunks(Path(args.parser_root), list(args.adapters))
    corrupted_chunks = corrupt_chunks(clean_chunks)

    registry_specs = [
        (
            "clean_hierarchical_consensus_2plus",
            build_registry(
                clean_chunks,
                adapters=list(args.adapters),
                ligatures=True,
                min_adapters=2,
                name="clean_hierarchical_consensus_2plus",
                hierarchical=True,
            ),
        ),
        (
            "number_ocr_corrupted_raw_hierarchical_consensus_2plus",
            build_registry(
                corrupted_chunks,
                adapters=list(args.adapters),
                ligatures=True,
                min_adapters=2,
                name="number_ocr_corrupted_raw_hierarchical_consensus_2plus",
                hierarchical=True,
            ),
        ),
        (
            "number_ocr_repaired_single_parser",
            build_number_repaired_registry(
                corrupted_chunks,
                adapters=["pypdf_inline"],
                min_adapters=1,
                name="number_ocr_repaired_single_parser",
                hierarchical=False,
            ),
        ),
        (
            "number_ocr_repaired_hierarchical_consensus_2plus",
            build_number_repaired_registry(
                corrupted_chunks,
                adapters=list(args.adapters),
                min_adapters=2,
                name="number_ocr_repaired_hierarchical_consensus_2plus",
                hierarchical=True,
            ),
        ),
    ]

    summaries: dict[str, dict[str, Any]] = {}
    audit_rows: list[dict[str, Any]] = []
    registry_metadata: dict[str, dict[str, Any]] = {}
    for name, registry in registry_specs:
        summary, outputs = evaluate_registry(registry, rows)
        summaries[name] = summary
        audit_rows.extend(outputs)
        registry_metadata[name] = {
            key: value for key, value in registry.items() if key != "entries"
        } | {"entries_sample": registry["entries"][:40]}

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "parser_root": str(args.parser_root),
        "eval_set": str(args.eval_set),
        "adapters": list(args.adapters),
        "elapsed_sec": time.perf_counter() - started,
        "number_damage": summarize_number_damage(corrupted_chunks),
        "summaries": summaries,
        "registries": registry_metadata,
        "pass_summary": pass_summary(summaries),
        "rows": audit_rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", audit_rows)
    print(markdown_summary(experiment))
    if not experiment["pass_summary"]["passed"] and not args.allow_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
