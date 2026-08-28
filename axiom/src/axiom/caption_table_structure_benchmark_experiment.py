from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl, write_jsonl


DEFAULT_STRATEGIES = ("page", "fixed", "section", "solution", "graph_section")

SIMPLE_SECTION_LABEL_RE = re.compile(r"^\d{1,2}(?:\.\d{1,2}){1,3}$")
NUMERIC_NOISE_SECTION_LABEL_RE = re.compile(r"(?:^|\.)\d{3,}(?:\.|$)")
FIGURE_RE = re.compile(r"\b(?:FIGURE|Figure|Fig\.)\s+(\d+)(?:\.(\d+))?\b")
TABLE_RE = re.compile(r"\b(?:TABLE|Table)\s+(\d+)(?:\.(\d+))?\b")
CAPTION_WORD_RE = re.compile(
    r"\b(?:figure|fig\.|table|plot|axis|solid line|dashed line|dotted line|scale|curve)\b",
    re.IGNORECASE,
)
PROSE_TITLE_RE = re.compile(
    r"^(?:here we see|at this scale|the errors in|for n\b|once again|let\s+|we wish|in this example)\b",
    re.IGNORECASE,
)
AXIS_TITLE_RE = re.compile(r"^[xyztn]$", re.IGNORECASE)
SCI_NOTATION_RE = re.compile(r"\b\d{3,4}\s*[·x×]\s*10[−-]?\d+\b")
NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z])[-−]?\d+(?:\.\d+)?(?:\s*[·x×]\s*10[−-]?\d+)?")


def load_strategy_chunks(processed_root: Path, strategy: str) -> list[dict[str, Any]]:
    path = processed_root / f"linear_algebra_{strategy}_v0" / "chunks.jsonl"
    if not path.exists():
        return []
    return read_jsonl(path)


def compact_text(text: str, max_chars: int = 360) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."


def numeric_dense_line_count(text: str) -> int:
    count = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        numbers = NUMBER_TOKEN_RE.findall(stripped)
        if len(numbers) >= 4 and len(stripped) <= 160:
            count += 1
    return count


def caption_numbers(text: str) -> list[tuple[str, str | None, str]]:
    numbers: list[tuple[str, str | None, str]] = []
    for match in FIGURE_RE.finditer(text):
        numbers.append((match.group(1), match.group(2), "figure"))
    for match in TABLE_RE.finditer(text):
        numbers.append((match.group(1), match.group(2), "table"))
    return numbers


def figure_or_table_content(text: str) -> bool:
    return bool(FIGURE_RE.search(text) or TABLE_RE.search(text) or SCI_NOTATION_RE.search(text) or numeric_dense_line_count(text))


def suspicious_reasons(chunk: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    label = str(chunk.get("section_label") or "").strip()
    title = str(chunk.get("section_title") or "").strip()
    text = str(chunk.get("text") or "")
    title_text = f"{title}\n{text}"

    if label:
        if not SIMPLE_SECTION_LABEL_RE.match(label):
            reasons.append("non_canonical_section_label")
        if NUMERIC_NOISE_SECTION_LABEL_RE.match(label):
            reasons.append("numeric_noise_section_label")

    if title:
        if AXIS_TITLE_RE.match(title):
            reasons.append("axis_like_section_title")
        if len(title) > 90:
            reasons.append("overlong_section_title")
        if CAPTION_WORD_RE.search(title):
            reasons.append("caption_reference_in_section_title")
        if PROSE_TITLE_RE.search(title):
            reasons.append("prose_sentence_as_section_title")
        if SCI_NOTATION_RE.search(title) or numeric_dense_line_count(title):
            reasons.append("numeric_table_text_as_section_title")

    if label and caption_numbers(title_text):
        label_chapter = label.split(".")[0]
        caption_chapters = {chapter for chapter, _, _ in caption_numbers(title_text)}
        if caption_chapters and label_chapter not in caption_chapters:
            reasons.append("caption_number_conflicts_with_section_label")

    return sorted(set(reasons))


def audit_chunk(strategy: str, chunk: dict[str, Any], duplicate_count: int) -> dict[str, Any]:
    text = str(chunk.get("text") or "")
    title = str(chunk.get("section_title") or "")
    reasons = suspicious_reasons(chunk)
    has_figure_or_table = figure_or_table_content(text) or figure_or_table_content(title)
    metadata_suspicious = bool(reasons)
    return {
        "strategy": strategy,
        "chunk_id": chunk.get("chunk_id"),
        "duplicate_chunk_id_count": duplicate_count,
        "source_role": chunk.get("source_role"),
        "page": chunk.get("page"),
        "pages": chunk.get("pages", []),
        "section_label": chunk.get("section_label"),
        "section_title": chunk.get("section_title"),
        "exercise_label": chunk.get("exercise_label"),
        "figure_or_table_content": has_figure_or_table,
        "caption_numbers": [
            {"type": kind, "chapter": chapter, "number": number} for chapter, number, kind in caption_numbers(f"{title}\n{text}")
        ],
        "numeric_dense_line_count": numeric_dense_line_count(text),
        "metadata_suspicious": metadata_suspicious,
        "reasons": reasons,
        "repair_action": "suppress_section_metadata" if metadata_suspicious else "keep_section_metadata",
        "text_excerpt": compact_text(text),
    }


def representative_examples(rows: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    seen_chunk_ids: set[str] = set()
    priority_reasons = [
        "axis_like_section_title",
        "caption_number_conflicts_with_section_label",
        "caption_reference_in_section_title",
        "prose_sentence_as_section_title",
        "overlong_section_title",
        "non_canonical_section_label",
    ]
    for reason in priority_reasons:
        for row in rows:
            if reason not in row["reasons"]:
                continue
            chunk_id = str(row.get("chunk_id"))
            if chunk_id in seen_chunk_ids:
                continue
            key = (str(row.get("source_role") or "unknown"), reason)
            if key in seen:
                continue
            selected.append(row)
            seen.add(key)
            seen_chunk_ids.add(chunk_id)
            if len(selected) >= limit:
                return selected
    for row in rows:
        chunk_id = str(row.get("chunk_id"))
        if chunk_id in seen_chunk_ids:
            continue
        key = (str(row.get("source_role") or "unknown"), "|".join(row["reasons"]))
        if key in seen:
            continue
        selected.append(row)
        seen.add(key)
        seen_chunk_ids.add(chunk_id)
        if len(selected) >= limit:
            return selected
    return selected


def summarize_strategy(strategy: str, chunks: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    id_counts = Counter(str(chunk.get("chunk_id")) for chunk in chunks)
    rows = [audit_chunk(strategy, chunk, id_counts[str(chunk.get("chunk_id"))]) for chunk in chunks]
    flagged_rows = [row for row in rows if row["figure_or_table_content"] or row["metadata_suspicious"]]
    suspicious_rows = [row for row in rows if row["metadata_suspicious"]]
    figure_table_rows = [row for row in rows if row["figure_or_table_content"]]
    section_metadata_rows = [row for row in rows if row.get("section_label") or row.get("section_title")]
    duplicate_rows = [row for row in rows if row["duplicate_chunk_id_count"] > 1]

    reason_counts: Counter[str] = Counter()
    role_counts: dict[str, Counter[str]] = defaultdict(Counter)
    repair_counts: Counter[str] = Counter(row["repair_action"] for row in rows)
    for row in suspicious_rows:
        role = str(row.get("source_role") or "unknown")
        for reason in row["reasons"]:
            reason_counts[reason] += 1
            role_counts[role][reason] += 1

    safe_caption_rows = [row for row in figure_table_rows if not row["metadata_suspicious"]]
    summary = {
        "strategy": strategy,
        "chunk_count": len(chunks),
        "section_metadata_count": len(section_metadata_rows),
        "figure_or_table_content_count": len(figure_table_rows),
        "figure_or_table_content_rate": statistics.mean(float(row["figure_or_table_content"]) for row in rows)
        if rows
        else 0.0,
        "metadata_suspicious_count": len(suspicious_rows),
        "metadata_suspicious_rate": statistics.mean(float(row["metadata_suspicious"]) for row in rows) if rows else 0.0,
        "caption_content_safe_metadata_count": len(safe_caption_rows),
        "caption_content_safe_metadata_rate": len(safe_caption_rows) / len(figure_table_rows) if figure_table_rows else 0.0,
        "duplicate_chunk_id_count": len(duplicate_rows),
        "duplicate_chunk_id_rate": len(duplicate_rows) / len(rows) if rows else 0.0,
        "guarded_usable_section_metadata_count": len(section_metadata_rows) - len(suspicious_rows),
        "guarded_metadata_drop_rate": len(suspicious_rows) / len(section_metadata_rows) if section_metadata_rows else 0.0,
        "repair_action_counts": dict(repair_counts),
        "reason_counts": dict(reason_counts),
        "role_reason_counts": {role: dict(counts) for role, counts in role_counts.items()},
        "example_suspicious_rows": [
            {
                "chunk_id": row["chunk_id"],
                "source_role": row["source_role"],
                "section_label": row["section_label"],
                "section_title": row["section_title"],
                "reasons": row["reasons"],
                "text_excerpt": row["text_excerpt"],
            }
            for row in representative_examples(suspicious_rows)
        ],
    }
    return summary, flagged_rows


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        "",
        "## Caption/Table Structure Audit",
        "",
        "| Strategy | Chunks | Fig/table content | Metadata suspicious | Guard drop | Safe caption metadata | Duplicate IDs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {strategy} | {chunk_count} | {figure_or_table_content_count} ({figure_or_table_content_rate:.3f}) | "
            "{metadata_suspicious_count} ({metadata_suspicious_rate:.3f}) | {guarded_metadata_drop_rate:.3f} | "
            "{caption_content_safe_metadata_count} ({caption_content_safe_metadata_rate:.3f}) | "
            "{duplicate_chunk_id_count} ({duplicate_chunk_id_rate:.3f}) |".format(**row)
        )

    lines.extend(["", "## Suspicion Reasons", ""])
    for row in experiment["summaries"]:
        lines.append(f"- `{row['strategy']}`: {row['reason_counts']}")

    lines.extend(["", "## Role Breakdown", ""])
    for row in experiment["summaries"]:
        lines.append(f"- `{row['strategy']}`: {row['role_reason_counts']}")

    lines.extend(["", "## Example Metadata Contamination", ""])
    for row in experiment["summaries"]:
        if not row["example_suspicious_rows"]:
            continue
        lines.append(f"### {row['strategy']}")
        for example in row["example_suspicious_rows"]:
            lines.append(
                "- `{chunk_id}` role=`{source_role}` section=`{section_label}` title=`{section_title}` "
                "reasons={reasons} excerpt={excerpt}".format(
                    chunk_id=example["chunk_id"],
                    source_role=example["source_role"],
                    section_label=example["section_label"],
                    section_title=compact_text(str(example["section_title"] or ""), 80),
                    reasons=example["reasons"],
                    excerpt=json.dumps(example["text_excerpt"], ensure_ascii=False),
                )
            )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Figure/table/caption content is not itself an error; many textbook chunks legitimately contain captions.",
            "- The failure is metadata contamination: axis labels, caption prose, or numeric table values become section labels or section titles.",
            "- A production parser should keep caption/table text as evidence while suppressing low-trust section metadata for flagged chunks.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit figure/table/caption contamination in structured LinearAXIOM chunks.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES))
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v57_caption_table_structure_benchmark")
    parser.add_argument("--experiment-id", default="linear_axiom_v57_caption_table_structure_benchmark")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    summaries: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    missing_strategies: list[str] = []

    for strategy in args.strategies:
        chunks = load_strategy_chunks(processed_root, strategy)
        if not chunks:
            missing_strategies.append(strategy)
            continue
        summary, rows = summarize_strategy(strategy, chunks)
        summaries.append(summary)
        all_rows.extend(rows)

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "processed_root": args.processed_root,
        "strategies": args.strategies,
        "missing_strategies": missing_strategies,
        "summaries": summaries,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    print(markdown_summary(experiment))
    if missing_strategies:
        print(f"Missing strategies: {missing_strategies}")


if __name__ == "__main__":
    main()
