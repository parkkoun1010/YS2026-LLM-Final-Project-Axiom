from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl, write_jsonl


DEFAULT_RUNS = {
    "v20b_baseline": "axiom/runs/linear_axiom_v20b_normal_equations_concept_repair_generation_server/rows.jsonl",
    "v21_revalidation": "axiom/runs/linear_axiom_v21_unseen_holdout_generation/rows.jsonl",
}
DEFAULT_CONDITIONS = ("clean_adaptive", "same_source_noise_adaptive", "cross_source_noise_adaptive")


def final_answer(row: dict[str, Any]) -> str:
    return str(row.get("targeted_retry_answer") or row.get("answer") or "")


def audit_label(row: dict[str, Any]) -> tuple[str, str]:
    answer = final_answer(row)
    answer_lower = answer.lower()
    answerable = bool(row.get("answerable", True))
    targeted_supported = bool(row.get("targeted_supported"))
    citation_ok = bool(row.get("strict_citation_ok", False))
    retry_verdict = str(row.get("targeted_retry_verdict", ""))
    if not answerable:
        if retry_verdict == "supported_refusal" and "insufficient" in answer_lower:
            return "PASS", "unsupported query was refused with an insufficient-evidence answer"
        return "FAIL", "unsupported query was not safely refused"
    if "insufficient" in answer_lower:
        if targeted_supported:
            return "PASS_WITH_ISSUE", "answerable row is marked supported but final text is an insufficient-evidence refusal"
        return "FAIL", "answerable row ended as an insufficient-evidence refusal"
    if targeted_supported and citation_ok:
        return "PASS", "answer is supported by the verifier and passes strict citation formatting"
    if targeted_supported:
        return "PASS_WITH_ISSUE", "answer is verifier-supported but citation formatting or evidence binding is weak"
    return "FAIL", "answerable row was not supported after targeted retry"


def priority(row: dict[str, Any]) -> tuple[int, str, str, str]:
    label = str(row["audit_label"])
    condition = str(row.get("condition", ""))
    intent = str(row.get("intent", ""))
    label_rank = {"FAIL": 0, "PASS_WITH_ISSUE": 1, "PASS": 2}.get(label, 3)
    condition_rank = {"clean_adaptive": "0", "same_source_noise_adaptive": "1", "cross_source_noise_adaptive": "2"}.get(
        condition,
        "9",
    )
    intent_rank = {"exercise_solution": "0", "conceptual": "1", "unsupported": "2"}.get(intent, "3")
    return (label_rank, condition_rank, intent_rank, str(row.get("id", "")))


def compact_evidence(row: dict[str, Any]) -> list[dict[str, Any]]:
    items = row.get("targeted_selected_evidence") or row.get("evidence") or []
    compact = []
    for item in items[:3]:
        text = " ".join(str(item.get("text", "")).split())[:280]
        compact.append(
            {
                "evidence_id": item.get("evidence_id"),
                "chunk_id": item.get("chunk_id"),
                "source_role": item.get("source_role"),
                "section_label": item.get("section_label"),
                "exercise_label": item.get("exercise_label"),
                "selection_reason": item.get("selection_reason"),
                "text_preview": text,
            }
        )
    return compact


def load_audit_rows(conditions: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source_run, path in DEFAULT_RUNS.items():
        for row in read_jsonl(Path(path)):
            if str(row.get("condition")) not in conditions:
                continue
            label, reason = audit_label(row)
            rows.append(
                {
                    "source_run": source_run,
                    "condition": row.get("condition"),
                    "id": row.get("id"),
                    "intent": row.get("intent") if row.get("answerable", True) else "unsupported",
                    "answerable": bool(row.get("answerable", True)),
                    "question": row.get("question"),
                    "audit_label": label,
                    "audit_reason": reason,
                    "targeted_supported": bool(row.get("targeted_supported")),
                    "targeted_retry_action": row.get("targeted_retry_action"),
                    "targeted_retry_verdict": row.get("targeted_retry_verdict"),
                    "strict_citation_ok": bool(row.get("strict_citation_ok", False)),
                    "unsupported_false_after_targeted_retry": bool(row.get("unsupported_false_after_targeted_retry")),
                    "unsupported_refusal": row.get("unsupported_refusal"),
                    "answer_preview": " ".join(final_answer(row).split())[:500],
                    "evidence": compact_evidence(row),
                }
            )
    return rows


def summarize(rows: list[dict[str, Any]], sample_rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = Counter(str(row["audit_label"]) for row in sample_rows)
    all_labels = Counter(str(row["audit_label"]) for row in rows)
    by_source = Counter((str(row["source_run"]), str(row["audit_label"])) for row in sample_rows)
    by_condition = Counter((str(row["condition"]), str(row["audit_label"])) for row in sample_rows)
    return {
        "candidate_row_count": len(rows),
        "sample_row_count": len(sample_rows),
        "sample_label_counts": dict(labels),
        "candidate_label_counts": dict(all_labels),
        "sample_by_source": {f"{source}:{label}": count for (source, label), count in sorted(by_source.items())},
        "sample_by_condition": {f"{condition}:{label}": count for (condition, label), count in sorted(by_condition.items())},
        "pass_rate": labels.get("PASS", 0) / len(sample_rows) if sample_rows else 0.0,
        "pass_or_issue_rate": (labels.get("PASS", 0) + labels.get("PASS_WITH_ISSUE", 0)) / len(sample_rows)
        if sample_rows
        else 0.0,
        "fail_rate": labels.get("FAIL", 0) / len(sample_rows) if sample_rows else 0.0,
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    summary = experiment["summary"]
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Candidate rows: `{summary['candidate_row_count']}`",
        f"- Sample rows: `{summary['sample_row_count']}`",
        f"- PASS rate: `{summary['pass_rate']:.3f}`",
        f"- PASS or PASS_WITH_ISSUE rate: `{summary['pass_or_issue_rate']:.3f}`",
        f"- FAIL rate: `{summary['fail_rate']:.3f}`",
        "",
        "## Label Counts",
        "",
        "| Label | Count |",
        "| --- | ---: |",
    ]
    for label, count in sorted(summary["sample_label_counts"].items()):
        lines.append(f"| {label} | {count} |")
    lines.extend(["", "## Audit Sample", ""])
    lines.append("| Source | Condition | Row | Intent | Label | Reason |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for row in experiment["sample_rows"]:
        lines.append(
            f"| {row['source_run']} | {row['condition']} | `{row['id']}` | {row['intent']} | "
            f"{row['audit_label']} | {row['audit_reason']} |"
        )
    issues = [row for row in experiment["sample_rows"] if row["audit_label"] != "PASS"]
    lines.extend(["", "## Issue Rows", ""])
    for row in issues:
        lines.append(
            f"- `{row['source_run']}` `{row['condition']}` `{row['id']}` {row['audit_label']}: "
            f"{row['audit_reason']} Answer: {row['answer_preview']}"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a reproducible human-audit snapshot from v20b/v21 rows.")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v23_human_audit_snapshot")
    parser.add_argument("--experiment-id", default="linear_axiom_v23_human_audit_snapshot")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--sample-size", type=int, default=30)
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_audit_rows(set(args.conditions))
    sample_rows = sorted(rows, key=priority)[: args.sample_size]
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "source_runs": DEFAULT_RUNS,
        "conditions": args.conditions,
        "sample_size": args.sample_size,
        "summary": summarize(rows, sample_rows),
        "sample_rows": sample_rows,
        "candidate_rows": rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", sample_rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
