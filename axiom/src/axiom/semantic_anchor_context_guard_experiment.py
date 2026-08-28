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
    MARKER_RE,
    build_registry,
    evaluate_registry,
    load_parser_chunks,
    normalize_text,
    related_sections,
)
from axiom.io import read_jsonl, write_jsonl
from axiom.semantic_combined_ocr_robustness_experiment import corrupt_chunks, normalize_labels_only
from axiom.semantic_number_ocr_precision_guard_experiment import target_section_pairs
from axiom.semantic_number_ocr_robustness_experiment import OCR_NUMBER_RE
from axiom.semantic_selective_ocr_guard_experiment import (
    build_selective_lowercase_registry,
    normalize_selective_lowercase_ocr_number,
)


STATEMENT_OPENING_RE = re.compile(r"^\s*[\.:]?\s*(?:Let|Suppose|If|Assume|Given|For|There|Every|A|An|The)\b")
REFERENCE_PREFIX_RE = re.compile(
    r"(\bby|\bprove|\bproves|\buse|\busing|\buses|\billustrates?|\bsee|\bfrom|\bsince|\bas|\bvia|\bapply|\bapplying)\s*$"
)


def marker_anchor_context_ok(text: str, start: int, end: int) -> bool:
    if end < len(text) and text[end].isalnum():
        return False
    after = text[end : min(len(text), end + 80)]
    if STATEMENT_OPENING_RE.search(after):
        return True

    before = text[max(0, start - 60) : start]
    stripped_before = before.rstrip()
    lowered_before = stripped_before.lower()
    if lowered_before.endswith("("):
        return False
    if REFERENCE_PREFIX_RE.search(lowered_before):
        return False

    previous = stripped_before[-1:] if stripped_before else ""
    if previous and previous.isalpha() and not re.search(r"[.!?:;]\s*$", before):
        return False
    return True


def extract_anchor_clean_markers_from_chunk(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    normalized = normalize_text(str(chunk.get("text", "")), ligatures=True)
    return extract_anchor_markers(
        normalized,
        chunk=chunk,
        marker_re=MARKER_RE,
        normalize_number=lambda value: value,
    )


def extract_anchor_ocr_markers_from_chunk(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    normalized = normalize_labels_only(str(chunk.get("text", "")))
    return extract_anchor_markers(
        normalized,
        chunk=chunk,
        marker_re=OCR_NUMBER_RE,
        normalize_number=normalize_selective_lowercase_ocr_number,
    )


def extract_anchor_markers(
    normalized: str,
    *,
    chunk: dict[str, Any],
    marker_re: re.Pattern[str],
    normalize_number: Callable[[str], str | None],
) -> list[dict[str, Any]]:
    markers: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for match in marker_re.finditer(normalized):
        if not marker_anchor_context_ok(normalized, match.start(), match.end()):
            continue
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


def build_anchor_context_registry(
    chunks: list[dict[str, Any]],
    *,
    adapters: list[str],
    min_adapters: int,
    name: str,
    extractor: Callable[[dict[str, Any]], list[dict[str, Any]]],
    hierarchical: bool,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        if str(chunk.get("parser_adapter")) not in adapters:
            continue
        for marker in extractor(chunk):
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
        "anchor_context_guarded": True,
        "hierarchical": hierarchical,
        "adapters": adapters,
        "min_adapters": min_adapters,
        "entries": entries,
        "entry_count": len(entries),
        "unique_target_count": len(by_target),
        "ambiguous_target_count": len(ambiguous),
        "ambiguous_targets_sample": dict(list(sorted(ambiguous.items()))[:20]),
    }


def pair_audit(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    reference_pairs = target_section_pairs(reference)
    candidate_pairs = target_section_pairs(candidate)
    reference_targets = {(kind, number) for kind, number, _ in reference_pairs}
    candidate_targets = {(kind, number) for kind, number, _ in candidate_pairs}
    return {
        "reference_entry_count": reference.get("entry_count"),
        "candidate_entry_count": candidate.get("entry_count"),
        "reference_target_count": len(reference_targets),
        "candidate_target_count": len(candidate_targets),
        "extra_target_section_pair_count": len(candidate_pairs - reference_pairs),
        "missing_target_section_pair_count": len(reference_pairs - candidate_pairs),
        "extra_target_count": len(candidate_targets - reference_targets),
        "missing_target_count": len(reference_targets - candidate_targets),
        "extra_pairs_sample": sorted(list(candidate_pairs - reference_pairs))[:20],
        "missing_pairs_sample": sorted(list(reference_pairs - candidate_pairs))[:20],
    }


def pass_summary(summaries: dict[str, dict[str, Any]], pair_audits: dict[str, dict[str, Any]]) -> dict[str, Any]:
    anchor_clean = summaries.get("anchor_context_clean_hierarchical_consensus_2plus", {})
    anchor_ocr = summaries.get("anchor_context_selective_ocr_hierarchical_consensus_2plus", {})
    old_vs_v76 = pair_audits.get("old_clean_vs_v76_selective", {})
    anchor_vs_ocr = pair_audits.get("anchor_clean_vs_anchor_selective_ocr", {})
    checks = {
        "anchor_clean_coverage_is_one": abs(float(anchor_clean.get("answerable_target_coverage_rate", 0.0)) - 1.0)
        < 1e-9,
        "anchor_ocr_coverage_is_one": abs(float(anchor_ocr.get("answerable_target_coverage_rate", 0.0)) - 1.0)
        < 1e-9,
        "anchor_ocr_section_match_is_one": abs(float(anchor_ocr.get("answerable_section_match_rate", 0.0)) - 1.0)
        < 1e-9,
        "anchor_ocr_missing_rejection_is_one": abs(float(anchor_ocr.get("semantic_missing_rejection_rate", 0.0)) - 1.0)
        < 1e-9,
        "v76_residual_pair_drift_detected": int(old_vs_v76.get("extra_target_section_pair_count", 0))
        + int(old_vs_v76.get("missing_target_section_pair_count", 0))
        > 0,
        "anchor_ocr_pair_drift_removed": int(anchor_vs_ocr.get("extra_target_section_pair_count", 1)) == 0
        and int(anchor_vs_ocr.get("missing_target_section_pair_count", 1)) == 0,
        "anchor_guard_prunes_registry_entries": int(anchor_clean.get("entry_count", 999999))
        < int(summaries.get("old_clean_hierarchical_consensus_2plus", {}).get("entry_count", 0)),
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
    lines.extend(
        [
            "",
            "## Pair Drift Audit",
            "",
            "| Audit | Reference entries | Candidate entries | Extra pairs | Missing pairs | Extra targets | Missing targets |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, row in experiment["pair_audits"].items():
        lines.append(
            f"| {name} | {row['reference_entry_count']} | {row['candidate_entry_count']} | "
            f"{row['extra_target_section_pair_count']} | {row['missing_target_section_pair_count']} | "
            f"{row['extra_target_count']} | {row['missing_target_count']} |"
        )
    lines.extend(["", "## Pass Checks", "", "| Check | Passed |", "| --- | ---: |"])
    for key, value in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{key}` | {value} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v77 separates semantic marker occurrence from semantic marker anchor.",
            "- v76 still leaves residual pair drift because citations such as `illustrates Theorem 261` and inline references such as `By Theorem 64` can be treated as block starts.",
            "- A statement-opening cue guard keeps true blocks such as `Definition 159 Let...` and rejects citation-like contexts.",
            "- Under this anchor-aware reference registry, the OCR-repaired registry has zero extra and zero missing target-section pairs while preserving audited coverage.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit semantic marker anchor-context guards.")
    parser.add_argument("--parser-root", default=str(DEFAULT_PARSER_ROOT))
    parser.add_argument("--eval-set", default=str(DEFAULT_EVAL_SET))
    parser.add_argument("--adapters", nargs="+", default=list(DEFAULT_ADAPTERS))
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v77_semantic_anchor_context_guard")
    parser.add_argument("--experiment-id", default="linear_axiom_v77_semantic_anchor_context_guard")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    rows = read_jsonl(args.eval_set)
    clean_chunks = load_parser_chunks(Path(args.parser_root), list(args.adapters))
    corrupted_chunks = corrupt_chunks(clean_chunks)

    old_clean_registry = build_registry(
        clean_chunks,
        adapters=list(args.adapters),
        ligatures=True,
        min_adapters=2,
        name="old_clean_hierarchical_consensus_2plus",
        hierarchical=True,
    )
    v76_selective_registry = build_selective_lowercase_registry(
        corrupted_chunks,
        adapters=list(args.adapters),
        min_adapters=2,
        name="v76_selective_lowercase_19_guard_hierarchical_consensus_2plus",
        hierarchical=True,
    )
    anchor_clean_registry = build_anchor_context_registry(
        clean_chunks,
        adapters=list(args.adapters),
        min_adapters=2,
        name="anchor_context_clean_hierarchical_consensus_2plus",
        extractor=extract_anchor_clean_markers_from_chunk,
        hierarchical=True,
    )
    anchor_ocr_registry = build_anchor_context_registry(
        corrupted_chunks,
        adapters=list(args.adapters),
        min_adapters=2,
        name="anchor_context_selective_ocr_hierarchical_consensus_2plus",
        extractor=extract_anchor_ocr_markers_from_chunk,
        hierarchical=True,
    )
    registries = [old_clean_registry, v76_selective_registry, anchor_clean_registry, anchor_ocr_registry]

    summaries: dict[str, dict[str, Any]] = {}
    audit_rows: list[dict[str, Any]] = []
    for registry in registries:
        summary, outputs = evaluate_registry(registry, rows)
        summaries[registry["name"]] = summary
        audit_rows.extend(outputs)

    pair_audits = {
        "old_clean_vs_v76_selective": pair_audit(old_clean_registry, v76_selective_registry),
        "anchor_clean_vs_anchor_selective_ocr": pair_audit(anchor_clean_registry, anchor_ocr_registry),
    }
    passed = pass_summary(summaries, pair_audits)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "parser_root": str(args.parser_root),
        "eval_set": str(args.eval_set),
        "adapters": list(args.adapters),
        "elapsed_sec": time.perf_counter() - started,
        "summaries": summaries,
        "pair_audits": pair_audits,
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
