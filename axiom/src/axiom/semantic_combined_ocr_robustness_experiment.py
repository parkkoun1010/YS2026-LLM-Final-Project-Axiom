from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from axiom.cross_parser_semantic_registry_experiment import (
    DEFAULT_ADAPTERS,
    DEFAULT_EVAL_SET,
    DEFAULT_PARSER_ROOT,
    LABEL_TO_KIND,
    build_registry,
    evaluate_registry,
    load_parser_chunks,
    related_sections,
)
from axiom.io import read_jsonl, write_jsonl
from axiom.semantic_marker_ocr_robustness_experiment import (
    OCR_LABEL_PATTERNS,
    build_ocr_repaired_registry,
    corrupt_semantic_markers,
)
from axiom.semantic_number_ocr_precision_guard_experiment import (
    normalize_guarded_ocr_number,
    precision_audit,
)
from axiom.semantic_number_ocr_robustness_experiment import (
    OCR_NUMBER_RE,
    build_number_repaired_registry,
    corrupt_semantic_numbers,
    normalize_ocr_number,
)


def corrupt_combined_semantic_ocr(text: str) -> str:
    return corrupt_semantic_markers(corrupt_semantic_numbers(text))


def corrupt_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    corrupted: list[dict[str, Any]] = []
    for chunk in chunks:
        copied = dict(chunk)
        copied["text"] = corrupt_combined_semantic_ocr(str(chunk.get("text", "")))
        copied["ocr_label_and_number_corrupted"] = True
        corrupted.append(copied)
    return corrupted


def normalize_labels_only(text: str) -> str:
    value = str(text)
    value = re.sub(r"([A-Za-z])-\s+([A-Za-z])", r"\1\2", value)
    for pattern, replacement in OCR_LABEL_PATTERNS:
        value = pattern.sub(replacement, value)
    return re.sub(r"\s+", " ", value).strip()


def extract_combined_repaired_markers_from_chunk(
    chunk: dict[str, Any],
    *,
    normalize_number: Callable[[str], str | None],
) -> list[dict[str, Any]]:
    normalized = normalize_labels_only(str(chunk.get("text", "")))
    markers: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for match in OCR_NUMBER_RE.finditer(normalized):
        label = match.group("label").title()
        number = normalize_number(match.group("number"))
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


def build_combined_repaired_registry(
    chunks: list[dict[str, Any]],
    *,
    adapters: list[str],
    min_adapters: int,
    name: str,
    hierarchical: bool,
    guarded: bool,
) -> dict[str, Any]:
    number_normalizer = normalize_guarded_ocr_number if guarded else normalize_ocr_number
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        if str(chunk.get("parser_adapter")) not in adapters:
            continue
        for marker in extract_combined_repaired_markers_from_chunk(chunk, normalize_number=number_normalizer):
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
        "combined_label_number_ocr_repaired": True,
        "guarded": guarded,
        "hierarchical": hierarchical,
        "adapters": adapters,
        "min_adapters": min_adapters,
        "entries": entries,
        "entry_count": len(entries),
        "unique_target_count": len(by_target),
        "ambiguous_target_count": len(ambiguous),
        "ambiguous_targets_sample": dict(list(sorted(ambiguous.items()))[:20]),
    }


def pass_summary(summaries: dict[str, dict[str, Any]], audit: dict[str, Any]) -> dict[str, Any]:
    raw = summaries.get("combined_ocr_corrupted_raw_hierarchical_consensus_2plus", {})
    label_only = summaries.get("label_only_repair_hierarchical_consensus_2plus", {})
    number_only = summaries.get("number_only_repair_hierarchical_consensus_2plus", {})
    guarded = summaries.get("combined_guarded_repair_hierarchical_consensus_2plus", {})
    naive = summaries.get("combined_naive_repair_hierarchical_consensus_2plus", {})
    checks = {
        "combined_damage_collapses_raw_coverage": float(raw.get("answerable_target_coverage_rate", 1.0)) < 0.5,
        "label_only_repair_is_insufficient": float(label_only.get("answerable_target_coverage_rate", 1.0)) < 1.0,
        "number_only_repair_is_insufficient": float(number_only.get("answerable_target_coverage_rate", 1.0)) < 1.0,
        "combined_guarded_repair_coverage_is_one": abs(
            float(guarded.get("answerable_target_coverage_rate", 0.0)) - 1.0
        )
        < 1e-9,
        "combined_guarded_section_match_is_one": abs(float(guarded.get("answerable_section_match_rate", 0.0)) - 1.0)
        < 1e-9,
        "combined_guarded_missing_rejection_is_one": abs(
            float(guarded.get("semantic_missing_rejection_rate", 0.0)) - 1.0
        )
        < 1e-9,
        "naive_repair_has_precision_drift": int(audit.get("naive_extra_target_section_pair_count", 0)) > 0
        or int(naive.get("unique_target_count", 0)) > int(guarded.get("unique_target_count", 0)),
        "guarded_repair_reduces_extra_pairs": int(audit.get("guarded_extra_target_section_pair_count", 999999))
        < int(audit.get("naive_extra_target_section_pair_count", 0)),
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
        "## Condition Summary",
        "",
        "| Condition | Entries | Unique targets | Answerable coverage | Section match | Missing rejection | Avg confidence | Failed IDs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, row in experiment["summaries"].items():
        lines.append(
            f"| {name} | {row['entry_count']} | {row['unique_target_count']} | "
            f"{row['answerable_target_coverage_rate']:.3f} | {row['answerable_section_match_rate']:.3f} | "
            f"{row['semantic_missing_rejection_rate']:.3f} | {row['avg_answerable_adapter_confidence']:.2f} | "
            f"{row['failed_ids']} |"
        )
    audit = experiment["precision_audit"]
    lines.extend(
        [
            "",
            "## Precision Audit",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| naive_extra_target_section_pair_count | {audit['naive_extra_target_section_pair_count']} |",
            f"| guarded_extra_target_section_pair_count | {audit['guarded_extra_target_section_pair_count']} |",
            f"| naive_missing_clean_pair_count | {audit['naive_missing_clean_pair_count']} |",
            f"| guarded_missing_clean_pair_count | {audit['guarded_missing_clean_pair_count']} |",
            f"| candidate_expansion_row_count | {audit['candidate_expansion_row_count']} |",
            "",
            "## Pass Checks",
            "",
            "| Check | Passed |",
            "| --- | ---: |",
        ]
    )
    for key, value in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v75 combines the v71 label damage and v72 number damage into one OCR-like semantic registry stress test.",
            "- Label-only and number-only repair are insufficient when both structure-bearing tokens are damaged.",
            "- Combined guarded repair restores audited target coverage, section match, and missing-target rejection.",
            "- Naive combined repair still has precision drift, so the v73 guard remains necessary.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit combined semantic label and number OCR robustness.")
    parser.add_argument("--parser-root", default=str(DEFAULT_PARSER_ROOT))
    parser.add_argument("--eval-set", default=str(DEFAULT_EVAL_SET))
    parser.add_argument("--adapters", nargs="+", default=list(DEFAULT_ADAPTERS))
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v75_semantic_combined_ocr_robustness")
    parser.add_argument("--experiment-id", default="linear_axiom_v75_semantic_combined_ocr_robustness")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    rows = read_jsonl(args.eval_set)
    clean_chunks = load_parser_chunks(Path(args.parser_root), list(args.adapters))
    corrupted_chunks = corrupt_chunks(clean_chunks)

    clean_registry = build_registry(
        clean_chunks,
        adapters=list(args.adapters),
        ligatures=True,
        min_adapters=2,
        name="clean_hierarchical_consensus_2plus",
        hierarchical=True,
    )
    registries = [
        clean_registry,
        build_registry(
            corrupted_chunks,
            adapters=list(args.adapters),
            ligatures=True,
            min_adapters=2,
            name="combined_ocr_corrupted_raw_hierarchical_consensus_2plus",
            hierarchical=True,
        ),
        build_ocr_repaired_registry(
            corrupted_chunks,
            adapters=list(args.adapters),
            min_adapters=2,
            name="label_only_repair_hierarchical_consensus_2plus",
            hierarchical=True,
        ),
        build_number_repaired_registry(
            corrupted_chunks,
            adapters=list(args.adapters),
            min_adapters=2,
            name="number_only_repair_hierarchical_consensus_2plus",
            hierarchical=True,
        ),
        build_combined_repaired_registry(
            corrupted_chunks,
            adapters=list(args.adapters),
            min_adapters=2,
            name="combined_naive_repair_hierarchical_consensus_2plus",
            hierarchical=True,
            guarded=False,
        ),
        build_combined_repaired_registry(
            corrupted_chunks,
            adapters=list(args.adapters),
            min_adapters=2,
            name="combined_guarded_repair_hierarchical_consensus_2plus",
            hierarchical=True,
            guarded=True,
        ),
    ]

    summaries: dict[str, dict[str, Any]] = {}
    audit_rows: list[dict[str, Any]] = []
    registry_outputs: dict[str, list[dict[str, Any]]] = {}
    for registry in registries:
        summary, outputs = evaluate_registry(registry, rows)
        summaries[registry["name"]] = summary
        audit_rows.extend(outputs)
        registry_outputs[registry["name"]] = outputs

    naive_registry = next(registry for registry in registries if registry["name"] == "combined_naive_repair_hierarchical_consensus_2plus")
    guarded_registry = next(
        registry for registry in registries if registry["name"] == "combined_guarded_repair_hierarchical_consensus_2plus"
    )
    precision = precision_audit(
        clean_registry,
        registry_outputs[clean_registry["name"]],
        naive_registry,
        registry_outputs[naive_registry["name"]],
        guarded_registry,
        registry_outputs[guarded_registry["name"]],
    )
    passed = pass_summary(summaries, precision)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "parser_root": str(args.parser_root),
        "eval_set": str(args.eval_set),
        "adapters": list(args.adapters),
        "elapsed_sec": time.perf_counter() - started,
        "summaries": summaries,
        "precision_audit": precision,
        "registries": {
            registry["name"]: {key: value for key, value in registry.items() if key != "entries"}
            | {"entries_sample": registry["entries"][:40]}
            for registry in registries
        },
        "pass_summary": passed,
        "rows": audit_rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", audit_rows)
    print(markdown_summary(experiment))
    if not passed["passed"] and not args.allow_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
