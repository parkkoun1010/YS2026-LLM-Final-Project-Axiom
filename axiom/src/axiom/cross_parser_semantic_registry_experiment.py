from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import section_matches
from axiom.io import read_jsonl, write_jsonl
from axiom.web_app import extract_semantic_block_target


DEFAULT_PARSER_ROOT = Path("axiom/runs/linear_axiom_v46_real_parser_registry_stress/processed")
DEFAULT_EVAL_SET = Path("axiom/data/eval_sets/linear_algebra_v69_semantic_block_queries_v0.jsonl")
DEFAULT_ADAPTERS = ("pymupdf_inline", "pypdf_inline", "poppler_layout_inline")
SEMANTIC_LABELS = ("Definition", "Theorem", "Corollary", "Lemma", "Example")
LABEL_TO_KIND = {label.lower(): label.lower() for label in SEMANTIC_LABELS}
MARKER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<label>Definition|Theorem|Corollary|Lemma|Example)\s+"
    r"(?P<number>\d{1,4})(?!\d)",
    re.IGNORECASE,
)
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def normalize_text(text: str, *, ligatures: bool) -> str:
    value = CONTROL_RE.sub(" ", str(text))
    if ligatures:
        value = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", value).strip()


def search_text(text: str, *, ligatures: bool) -> str:
    return normalize_text(text, ligatures=ligatures).lower()


def simple_section(value: object) -> str:
    return str(value or "").strip()


def related_sections(left: str, right: str) -> bool:
    if not left or not right:
        return False
    return left == right or left.startswith(right + ".") or right.startswith(left + ".")


def chunk_source_role(chunk: dict[str, Any]) -> str:
    return str(chunk.get("source_role") or "")


def load_parser_chunks(parser_root: Path, adapters: list[str]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for adapter in adapters:
        path = parser_root / adapter / "linear_algebra_section_v0" / "chunks.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing parser chunk file: {path}")
        for chunk in read_jsonl(path):
            if chunk_source_role(chunk) != "textbook":
                continue
            copied = dict(chunk)
            copied["parser_adapter"] = adapter
            chunks.append(copied)
    return chunks


def extract_markers_from_chunk(chunk: dict[str, Any], *, ligatures: bool) -> list[dict[str, Any]]:
    normalized = normalize_text(str(chunk.get("text", "")), ligatures=ligatures)
    markers: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for match in MARKER_RE.finditer(normalized):
        label = match.group("label").title()
        number = match.group("number")
        section = simple_section(chunk.get("section_label"))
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
                "section": section,
                "source_role": chunk_source_role(chunk),
                "adapter": str(chunk.get("parser_adapter")),
                "chunk_id": str(chunk.get("chunk_id")),
                "page": chunk.get("page"),
                "snippet": normalized[start:end],
            }
        )
    return markers


def build_registry(
    chunks: list[dict[str, Any]],
    *,
    adapters: list[str],
    ligatures: bool,
    min_adapters: int,
    name: str,
    hierarchical: bool = False,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        if str(chunk.get("parser_adapter")) not in adapters:
            continue
        for marker in extract_markers_from_chunk(chunk, ligatures=ligatures):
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
        "ligature_normalized": ligatures,
        "hierarchical": hierarchical,
        "adapters": adapters,
        "min_adapters": min_adapters,
        "entries": entries,
        "entry_count": len(entries),
        "unique_target_count": len(by_target),
        "ambiguous_target_count": len(ambiguous),
        "ambiguous_targets_sample": dict(list(sorted(ambiguous.items()))[:20]),
    }


def expected_target(row: dict[str, Any]) -> dict[str, str] | None:
    expected = row.get("expected_semantic_block")
    if isinstance(expected, dict):
        return {
            "kind": str(expected.get("kind") or "").lower(),
            "label": str(expected.get("label") or ""),
            "number": str(expected.get("number") or ""),
            "marker": str(expected.get("marker") or ""),
            "section": str(expected.get("section") or ""),
        }
    parsed = extract_semantic_block_target(str(row.get("question", "")))
    return parsed if isinstance(parsed, dict) else None


def registry_candidates(registry: dict[str, Any], target: dict[str, str] | None) -> list[dict[str, Any]]:
    if not target:
        return []
    candidates = [
        entry
        for entry in registry["entries"]
        if str(entry["kind"]) == str(target["kind"]) and str(entry["number"]) == str(target["number"])
    ]
    expected_section = str(target.get("section") or "")
    if expected_section:
        candidates = [
            entry for entry in candidates if entry.get("section") and section_matches(entry.get("section"), expected_section)
        ]
    return candidates


def expected_section_match(row: dict[str, Any], candidates: list[dict[str, Any]]) -> bool:
    sections = [str(section) for section in row.get("expected_section_labels", [])]
    if not sections:
        return bool(candidates)
    return any(
        entry.get("section") and any(section_matches(str(entry.get("section")), section) for section in sections)
        for entry in candidates
    )


def best_confidence(candidates: list[dict[str, Any]]) -> int:
    return max((int(entry.get("adapter_count", 0)) for entry in candidates), default=0)


def evaluate_registry(registry: dict[str, Any], rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    outputs: list[dict[str, Any]] = []
    for row in rows:
        target = expected_target(row)
        candidates = registry_candidates(registry, target)
        answerable = bool(row.get("answerable", True))
        unsupported_reason = str(row.get("expected_refusal_reason") or "")
        structure_should_find = answerable
        structure_should_miss = (not answerable) and unsupported_reason == "semantic_block_not_found"
        structure_out_of_scope = (not answerable) and unsupported_reason == "out_of_scope_guard"

        section_ok = expected_section_match(row, candidates)
        found = bool(candidates)
        passed = False
        reasons: list[str] = []
        if structure_should_find:
            passed = found and section_ok
            if not found:
                reasons.append("target_not_found")
            if found and not section_ok:
                reasons.append("section_mismatch")
        elif structure_should_miss:
            passed = not found
            if found:
                reasons.append("unsupported_target_found")
        elif structure_out_of_scope:
            passed = found
            if not found:
                reasons.append("out_of_scope_target_missing")
        else:
            passed = not found
            if found:
                reasons.append("unsupported_target_found")

        outputs.append(
            {
                "id": row.get("id"),
                "condition": registry["name"],
                "question": row.get("question", ""),
                "answerable": answerable,
                "expected_refusal_reason": unsupported_reason,
                "target": target or {},
                "found": found,
                "section_match": section_ok,
                "candidate_count": len(candidates),
                "best_adapter_confidence": best_confidence(candidates),
                "candidate_sections": sorted({str(entry.get("section")) for entry in candidates if entry.get("section")}),
                "candidate_markers": [entry.get("marker") for entry in candidates[:8]],
                "passed": passed,
                "reasons": reasons,
            }
        )

    answerable_rows = [row for row in outputs if row["answerable"]]
    missing_rows = [
        row
        for row in outputs
        if (not row["answerable"]) and row["expected_refusal_reason"] == "semantic_block_not_found"
    ]
    out_of_scope_rows = [
        row for row in outputs if (not row["answerable"]) and row["expected_refusal_reason"] == "out_of_scope_guard"
    ]
    confidences = [int(row["best_adapter_confidence"]) for row in answerable_rows if row["found"]]
    summary = {
        "condition": registry["name"],
        "entry_count": registry["entry_count"],
        "unique_target_count": registry["unique_target_count"],
        "ambiguous_target_count": registry["ambiguous_target_count"],
        "answerable_target_coverage_rate": sum(1 for row in answerable_rows if row["found"]) / len(answerable_rows)
        if answerable_rows
        else 0.0,
        "answerable_section_match_rate": sum(1 for row in answerable_rows if row["section_match"])
        / len(answerable_rows)
        if answerable_rows
        else 0.0,
        "semantic_missing_rejection_rate": sum(1 for row in missing_rows if not row["found"]) / len(missing_rows)
        if missing_rows
        else 0.0,
        "out_of_scope_target_presence_rate": sum(1 for row in out_of_scope_rows if row["found"]) / len(out_of_scope_rows)
        if out_of_scope_rows
        else 0.0,
        "row_pass_rate": sum(1 for row in outputs if row["passed"]) / len(outputs) if outputs else 0.0,
        "avg_answerable_adapter_confidence": statistics.mean(confidences) if confidences else 0.0,
        "failed_ids": [str(row["id"]) for row in outputs if not row["passed"]],
        "failure_reason_counts": dict(Counter(reason for row in outputs for reason in row["reasons"])),
    }
    return summary, outputs


def substring_collision_audit(chunks: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    targets: dict[str, dict[str, str]] = {}
    for row in rows:
        target = expected_target(row)
        if not target:
            continue
        key = f"{target['kind']}:{target['number']}"
        targets[key] = target

    records: list[dict[str, Any]] = []
    for key, target in sorted(targets.items()):
        marker = f"{target['label']} {target['number']}".lower()
        substring_hits = 0
        boundary_hits = 0
        collision_examples: list[dict[str, Any]] = []
        boundary_pattern = re.compile(
            r"(?<![a-z0-9])" + re.escape(target["label"].lower()) + r"\s+" + re.escape(target["number"]) + r"(?!\d)"
        )
        for chunk in chunks:
            if str(chunk.get("parser_adapter")) != "pypdf_inline":
                continue
            text = search_text(str(chunk.get("text", "")), ligatures=True)
            if marker not in text:
                continue
            substring_hits += 1
            if boundary_pattern.search(text):
                boundary_hits += 1
            elif len(collision_examples) < 5:
                index = text.find(marker)
                collision_examples.append(
                    {
                        "chunk_id": chunk.get("chunk_id"),
                        "section": chunk.get("section_label"),
                        "preview": text[max(0, index - 60) : index + 140],
                    }
                )
        records.append(
            {
                "target": key,
                "marker": f"{target['label']} {target['number']}",
                "substring_hits": substring_hits,
                "boundary_hits": boundary_hits,
                "collision_hits": max(0, substring_hits - boundary_hits),
                "collision_examples": collision_examples,
            }
        )
    return {
        "target_count": len(records),
        "total_substring_hits": sum(int(row["substring_hits"]) for row in records),
        "total_boundary_hits": sum(int(row["boundary_hits"]) for row in records),
        "total_collision_hits": sum(int(row["collision_hits"]) for row in records),
        "colliding_targets": [row for row in records if int(row["collision_hits"]) > 0],
    }


def pass_summary(summaries: dict[str, dict[str, Any]], collision_audit: dict[str, Any]) -> dict[str, Any]:
    consensus = summaries.get("hierarchical_cross_parser_consensus_2plus", {})
    flat_consensus = summaries.get("cross_parser_consensus_2plus", {})
    checks = {
        "hierarchical_consensus_answerable_coverage_is_one": abs(
            float(consensus.get("answerable_target_coverage_rate", 0.0)) - 1.0
        )
        < 1e-9,
        "hierarchical_consensus_section_match_is_one": abs(
            float(consensus.get("answerable_section_match_rate", 0.0)) - 1.0
        )
        < 1e-9,
        "hierarchical_consensus_missing_rejection_is_one": abs(
            float(consensus.get("semantic_missing_rejection_rate", 0.0)) - 1.0
        )
        < 1e-9,
        "flat_consensus_has_subsection_gap": float(flat_consensus.get("answerable_target_coverage_rate", 1.0)) < 1.0,
        "numeric_boundary_collision_detected": int(collision_audit.get("total_collision_hits", 0)) > 0,
        "raw_plain_single_parser_has_measured_gap": float(
            summaries.get("raw_plain_single_parser", {}).get("answerable_target_coverage_rate", 1.0)
        )
        < 1.0,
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
        "| Condition | Entries | Unique targets | Ambiguous targets | Answerable coverage | Section match | Missing rejection | Out-of-scope target present | Avg confidence | Failed IDs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, row in experiment["summaries"].items():
        lines.append(
            f"| {name} | {row['entry_count']} | {row['unique_target_count']} | {row['ambiguous_target_count']} | "
            f"{row['answerable_target_coverage_rate']:.3f} | {row['answerable_section_match_rate']:.3f} | "
            f"{row['semantic_missing_rejection_rate']:.3f} | {row['out_of_scope_target_presence_rate']:.3f} | "
            f"{row['avg_answerable_adapter_confidence']:.2f} | {row['failed_ids']} |"
        )

    lines.extend(
        [
            "",
            "## Numeric Boundary Audit",
            "",
            f"- Targets checked: `{experiment['substring_collision_audit']['target_count']}`",
            f"- Substring hits: `{experiment['substring_collision_audit']['total_substring_hits']}`",
            f"- Boundary hits: `{experiment['substring_collision_audit']['total_boundary_hits']}`",
            f"- Collision hits removed by numeric boundary: `{experiment['substring_collision_audit']['total_collision_hits']}`",
            "",
            "| Target | Substring hits | Boundary hits | Collision hits | Example sections |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for row in experiment["substring_collision_audit"]["colliding_targets"][:12]:
        sections = sorted(
            {
                str(example.get("section"))
                for example in row.get("collision_examples", [])
                if example.get("section")
            }
        )
        lines.append(
            f"| {row['target']} | {row['substring_hits']} | {row['boundary_hits']} | "
            f"{row['collision_hits']} | {sections} |"
        )

    lines.extend(["", "## Pass Checks", "", "| Check | Passed |", "| --- | ---: |"])
    for key, value in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{key}` | {value} |")

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v70 reframes the v69 semantic-block repair as automatic registry induction instead of only web-time fallback.",
            "- Raw plain matching is intentionally kept as a failure baseline; it cannot reliably see ligatured markers such as `Definition` in parser text.",
            "- Cross-parser consensus treats agreement between PyMuPDF, pypdf, and Poppler as a confidence signal before a semantic block is exposed to retrieval.",
            "- Hierarchical consensus repairs a new subsection drift case where one parser preserves `2.1.2` but other parsers only expose the parent section `2.1`.",
            "- Numeric-boundary matching is required because substring matching can confuse targets such as `Theorem 7` with `Theorem 70`.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and audit a cross-parser semantic block registry.")
    parser.add_argument("--parser-root", default=str(DEFAULT_PARSER_ROOT))
    parser.add_argument("--eval-set", default=str(DEFAULT_EVAL_SET))
    parser.add_argument("--adapters", nargs="+", default=list(DEFAULT_ADAPTERS))
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v70_cross_parser_semantic_registry")
    parser.add_argument("--experiment-id", default="linear_axiom_v70_cross_parser_semantic_registry")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    parser_root = Path(args.parser_root)
    rows = read_jsonl(args.eval_set)
    chunks = load_parser_chunks(parser_root, list(args.adapters))

    registry_specs = [
        {
            "name": "raw_plain_single_parser",
            "adapters": ["pypdf_inline"],
            "ligatures": False,
            "min_adapters": 1,
        },
        {
            "name": "normalized_single_parser",
            "adapters": ["pypdf_inline"],
            "ligatures": True,
            "min_adapters": 1,
        },
        {
            "name": "normalized_union_any_parser",
            "adapters": list(args.adapters),
            "ligatures": True,
            "min_adapters": 1,
        },
        {
            "name": "cross_parser_consensus_2plus",
            "adapters": list(args.adapters),
            "ligatures": True,
            "min_adapters": 2,
        },
        {
            "name": "cross_parser_consensus_3plus",
            "adapters": list(args.adapters),
            "ligatures": True,
            "min_adapters": 3,
        },
        {
            "name": "hierarchical_cross_parser_consensus_2plus",
            "adapters": list(args.adapters),
            "ligatures": True,
            "min_adapters": 2,
            "hierarchical": True,
        },
    ]

    summaries: dict[str, dict[str, Any]] = {}
    audit_rows: list[dict[str, Any]] = []
    registries: dict[str, dict[str, Any]] = {}
    for spec in registry_specs:
        registry = build_registry(chunks, **spec)
        registries[registry["name"]] = {
            key: value for key, value in registry.items() if key != "entries"
        } | {"entries_sample": registry["entries"][:60]}
        summary, outputs = evaluate_registry(registry, rows)
        summaries[registry["name"]] = summary
        audit_rows.extend(outputs)

    collision_audit = substring_collision_audit(chunks, rows)
    passed = pass_summary(summaries, collision_audit)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "parser_root": str(parser_root),
        "eval_set": str(args.eval_set),
        "adapters": list(args.adapters),
        "elapsed_sec": time.perf_counter() - started,
        "summaries": summaries,
        "registries": registries,
        "substring_collision_audit": collision_audit,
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
