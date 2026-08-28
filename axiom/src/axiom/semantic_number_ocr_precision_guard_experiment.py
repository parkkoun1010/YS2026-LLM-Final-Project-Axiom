from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.cross_parser_semantic_registry_experiment import (
    DEFAULT_ADAPTERS,
    DEFAULT_EVAL_SET,
    DEFAULT_PARSER_ROOT,
    build_registry,
    evaluate_registry,
    load_parser_chunks,
    normalize_text,
    related_sections,
)
from axiom.io import read_jsonl, write_jsonl
from axiom.semantic_number_ocr_robustness_experiment import (
    OCR_TO_DIGIT,
    build_number_repaired_registry,
    corrupt_chunks,
    normalize_ocr_number,
)


SAFE_OCR_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<label>(?i:Definition|Theorem|Corollary|Lemma|Example))\s+"
    r"(?P<number>[0-9ODIl|ZEASGTBg]{1,4})(?![A-Za-z0-9])"
)
LABEL_TO_KIND = {
    "definition": "definition",
    "theorem": "theorem",
    "corollary": "corollary",
    "lemma": "lemma",
    "example": "example",
}


def normalize_guarded_ocr_number(raw_number: str) -> str | None:
    if not raw_number:
        return None
    # Reject common prose-like lower-case tokens such as "to" after "Theorem".
    # Controlled OCR corruption in v72 uses upper-case confusables plus lower l/g.
    if len(raw_number) > 1 and raw_number.islower() and not any(char.isdigit() for char in raw_number):
        return None
    return normalize_ocr_number(raw_number)


def extract_guarded_number_markers_from_chunk(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    normalized = normalize_text(str(chunk.get("text", "")), ligatures=True)
    markers: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for match in SAFE_OCR_NUMBER_RE.finditer(normalized):
        label = match.group("label").title()
        number = normalize_guarded_ocr_number(match.group("number"))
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


def build_guarded_number_registry(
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
        for marker in extract_guarded_number_markers_from_chunk(chunk):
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
        "guarded_number_ocr_repaired": True,
        "hierarchical": hierarchical,
        "adapters": adapters,
        "min_adapters": min_adapters,
        "entries": entries,
        "entry_count": len(entries),
        "unique_target_count": len(by_target),
        "ambiguous_target_count": len(ambiguous),
        "ambiguous_targets_sample": dict(list(sorted(ambiguous.items()))[:20]),
    }


def target_section_pairs(registry: dict[str, Any]) -> set[tuple[str, str, str]]:
    return {
        (str(entry.get("kind")), str(entry.get("number")), str(entry.get("section") or ""))
        for entry in registry.get("entries", [])
    }


def target_keys(registry: dict[str, Any]) -> set[tuple[str, str]]:
    return {(str(entry.get("kind")), str(entry.get("number"))) for entry in registry.get("entries", [])}


def candidate_counts(outputs: list[dict[str, Any]]) -> dict[str, int]:
    return {str(row.get("id")): int(row.get("candidate_count", 0)) for row in outputs}


def precision_audit(
    clean_registry: dict[str, Any],
    clean_outputs: list[dict[str, Any]],
    naive_registry: dict[str, Any],
    naive_outputs: list[dict[str, Any]],
    guarded_registry: dict[str, Any],
    guarded_outputs: list[dict[str, Any]],
) -> dict[str, Any]:
    clean_pairs = target_section_pairs(clean_registry)
    naive_pairs = target_section_pairs(naive_registry)
    guarded_pairs = target_section_pairs(guarded_registry)
    clean_targets = target_keys(clean_registry)
    naive_targets = target_keys(naive_registry)
    guarded_targets = target_keys(guarded_registry)
    clean_counts = candidate_counts(clean_outputs)
    naive_counts = candidate_counts(naive_outputs)
    guarded_counts = candidate_counts(guarded_outputs)
    ids = sorted(set(clean_counts) | set(naive_counts) | set(guarded_counts))
    expansions = [
        {
            "id": row_id,
            "clean_candidate_count": clean_counts.get(row_id, 0),
            "naive_candidate_count": naive_counts.get(row_id, 0),
            "guarded_candidate_count": guarded_counts.get(row_id, 0),
        }
        for row_id in ids
        if naive_counts.get(row_id, 0) > clean_counts.get(row_id, 0)
        or guarded_counts.get(row_id, 0) > clean_counts.get(row_id, 0)
    ]
    return {
        "clean_target_count": len(clean_targets),
        "naive_target_count": len(naive_targets),
        "guarded_target_count": len(guarded_targets),
        "naive_extra_target_count": len(naive_targets - clean_targets),
        "guarded_extra_target_count": len(guarded_targets - clean_targets),
        "naive_extra_target_section_pair_count": len(naive_pairs - clean_pairs),
        "guarded_extra_target_section_pair_count": len(guarded_pairs - clean_pairs),
        "naive_missing_clean_pair_count": len(clean_pairs - naive_pairs),
        "guarded_missing_clean_pair_count": len(clean_pairs - guarded_pairs),
        "candidate_expansion_rows": expansions,
        "candidate_expansion_row_count": len(expansions),
        "naive_extra_pairs_sample": sorted(list(naive_pairs - clean_pairs))[:20],
        "guarded_extra_pairs_sample": sorted(list(guarded_pairs - clean_pairs))[:20],
    }


def pass_summary(summaries: dict[str, dict[str, Any]], audit: dict[str, Any]) -> dict[str, Any]:
    guarded = summaries.get("guarded_number_ocr_repaired_hierarchical_consensus_2plus", {})
    checks = {
        "naive_repair_has_extra_pairs": int(audit.get("naive_extra_target_section_pair_count", 0)) > 0,
        "guarded_repair_reduces_extra_pairs": int(audit.get("guarded_extra_target_section_pair_count", 999999))
        < int(audit.get("naive_extra_target_section_pair_count", 0)),
        "guarded_repair_answerable_coverage_is_one": abs(
            float(guarded.get("answerable_target_coverage_rate", 0.0)) - 1.0
        )
        < 1e-9,
        "guarded_repair_section_match_is_one": abs(float(guarded.get("answerable_section_match_rate", 0.0)) - 1.0)
        < 1e-9,
        "guarded_repair_missing_rejection_is_one": abs(
            float(guarded.get("semantic_missing_rejection_rate", 0.0)) - 1.0
        )
        < 1e-9,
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
            f"| clean_target_count | {audit['clean_target_count']} |",
            f"| naive_target_count | {audit['naive_target_count']} |",
            f"| guarded_target_count | {audit['guarded_target_count']} |",
            f"| naive_extra_target_section_pair_count | {audit['naive_extra_target_section_pair_count']} |",
            f"| guarded_extra_target_section_pair_count | {audit['guarded_extra_target_section_pair_count']} |",
            f"| candidate_expansion_row_count | {audit['candidate_expansion_row_count']} |",
            "",
            "Candidate expansion rows:",
            "",
            "| ID | Clean | Naive repair | Guarded repair |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in audit["candidate_expansion_rows"][:20]:
        lines.append(
            f"| {row['id']} | {row['clean_candidate_count']} | "
            f"{row['naive_candidate_count']} | {row['guarded_candidate_count']} |"
        )
    lines.extend(["", "## Pass Checks", "", "| Check | Passed |", "| --- | ---: |"])
    for key, value in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v73 shows why OCR-number repair needs a precision guard, not only a recall repair.",
            "- Naive repair can turn prose-like tokens after semantic labels into extra target-section pairs.",
            "- The guarded repair keeps the recovered answerable coverage while reducing spurious registry expansion.",
            "- This is the precision side of the v72 numeric OCR robustness result.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit precision guards for semantic number OCR repair.")
    parser.add_argument("--parser-root", default=str(DEFAULT_PARSER_ROOT))
    parser.add_argument("--eval-set", default=str(DEFAULT_EVAL_SET))
    parser.add_argument("--adapters", nargs="+", default=list(DEFAULT_ADAPTERS))
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v73_semantic_number_ocr_precision_guard")
    parser.add_argument("--experiment-id", default="linear_axiom_v73_semantic_number_ocr_precision_guard")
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
    naive_registry = build_number_repaired_registry(
        corrupted_chunks,
        adapters=list(args.adapters),
        min_adapters=2,
        name="naive_number_ocr_repaired_hierarchical_consensus_2plus",
        hierarchical=True,
    )
    guarded_registry = build_guarded_number_registry(
        corrupted_chunks,
        adapters=list(args.adapters),
        min_adapters=2,
        name="guarded_number_ocr_repaired_hierarchical_consensus_2plus",
        hierarchical=True,
    )

    summaries: dict[str, dict[str, Any]] = {}
    audit_rows: list[dict[str, Any]] = []
    registry_outputs: dict[str, list[dict[str, Any]]] = {}
    registries = {
        clean_registry["name"]: clean_registry,
        naive_registry["name"]: naive_registry,
        guarded_registry["name"]: guarded_registry,
    }
    for name, registry in registries.items():
        summary, outputs = evaluate_registry(registry, rows)
        summaries[name] = summary
        audit_rows.extend(outputs)
        registry_outputs[name] = outputs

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
            name: {key: value for key, value in registry.items() if key != "entries"}
            | {"entries_sample": registry["entries"][:40]}
            for name, registry in registries.items()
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
