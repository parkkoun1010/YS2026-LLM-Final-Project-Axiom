from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl, write_jsonl
from axiom.support_verifier_experiment import DEFAULT_CONDITIONS


STRICT_LABELS = {
    "supported_strict",
    "partially_supported",
    "unsupported",
    "rejected_answerable",
    "supported_refusal",
}


def strict_citation_ok(answer: str) -> bool:
    if "insufficient" in answer.lower() or "citations: none" in answer.lower():
        return True
    lines = [line.strip() for line in answer.strip().splitlines() if line.strip()]
    final_line = lines[-1] if lines else ""
    return bool(re.fullmatch(r"Citations:\s*\[E\d+\](?:,\s*\[E\d+\])*", final_line))


def load_labels(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    labels = {}
    for row in read_jsonl(path):
        label = str(row["strict_label"])
        if label not in STRICT_LABELS:
            raise ValueError(f"Unknown strict_label {label!r} in {path}")
        key = (str(row["condition"]), str(row["id"]))
        if key in labels:
            raise ValueError(f"Duplicate strict audit label for {key}")
        labels[key] = row
    return labels


def accepted_answerable(row: dict[str, Any]) -> bool:
    return bool(row.get("answerable", True)) and row.get("constrained_retry_action") in {
        "accepted_without_retry",
        "accepted_after_constrained_retry",
        "accepted_after_citation_repair",
    }


def lightweight_supported(row: dict[str, Any]) -> bool:
    if not bool(row.get("answerable", True)):
        return str(row.get("constrained_retry_verdict")) == "supported_refusal"
    return (
        row.get("constrained_retry_verdict") == "supported"
        and row.get("constrained_retry_action")
        in {"accepted_without_retry", "accepted_after_constrained_retry", "accepted_after_citation_repair"}
    )


def enrich_rows(rows: list[dict[str, Any]], labels: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    enriched = []
    missing = []
    for row in rows:
        key = (str(row["condition"]), str(row["id"]))
        label = labels.get(key)
        if label is None:
            missing.append(key)
            continue
        strict_label = str(label["strict_label"])
        answer = str(row.get("constrained_retry_answer", ""))
        is_lightweight_supported = lightweight_supported(row)
        is_accepted_answerable = accepted_answerable(row)
        enriched.append(
            {
                **row,
                "strict_label": strict_label,
                "strict_rationale": label.get("rationale", ""),
                "strict_supported": strict_label == "supported_strict",
                "strict_or_partial_supported": strict_label in {"supported_strict", "partially_supported"},
                "strict_supported_refusal": strict_label == "supported_refusal",
                "strict_citation_ok": strict_citation_ok(answer),
                "lightweight_supported": is_lightweight_supported,
                "accepted_answerable": is_accepted_answerable,
                "downgraded_from_lightweight": is_lightweight_supported
                and bool(row.get("answerable", True))
                and strict_label != "supported_strict",
            }
        )
    if missing:
        raise ValueError(f"Missing strict audit labels: {missing}")
    return enriched


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(items: list[Any], total: int) -> float:
        return len(items) / total if total else 0.0

    answerable = [row for row in rows if row.get("answerable", True)]
    unsupported = [row for row in rows if not row.get("answerable", True)]
    lightweight_answerable = [row for row in answerable if row["lightweight_supported"]]
    strict_answerable = [row for row in answerable if row["strict_supported"]]
    strict_or_partial = [row for row in answerable if row["strict_or_partial_supported"]]
    partial = [row for row in answerable if row["strict_label"] == "partially_supported"]
    rejected_answerable = [row for row in answerable if row["strict_label"] == "rejected_answerable"]
    accepted = [row for row in answerable if row["accepted_answerable"]]
    downgraded = [row for row in answerable if row["downgraded_from_lightweight"]]
    citation_bad = [row for row in accepted if not row["strict_citation_ok"]]
    supported_refusals = [row for row in unsupported if row["strict_supported_refusal"]]
    return {
        "condition": rows[0]["condition"] if rows else "unknown",
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "v11_lightweight_supported_rate": rate(lightweight_answerable, len(answerable)),
        "strict_supported_rate": rate(strict_answerable, len(answerable)),
        "strict_or_partial_supported_rate": rate(strict_or_partial, len(answerable)),
        "partial_supported_rate": rate(partial, len(answerable)),
        "rejected_answerable_rate": rate(rejected_answerable, len(answerable)),
        "strict_precision_among_accepted": rate(strict_answerable, len(accepted)),
        "strict_or_partial_precision_among_accepted": rate(strict_or_partial, len(accepted)),
        "downgrade_rate_among_lightweight_supported": rate(downgraded, len(lightweight_answerable)),
        "strict_citation_error_rate_among_accepted": rate(citation_bad, len(accepted)),
        "supported_refusal_rate": rate(supported_refusals, len(unsupported)),
        "accepted_answerable_count": len(accepted),
        "strict_supported_count": len(strict_answerable),
        "partial_supported_count": len(partial),
        "downgraded_count": len(downgraded),
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- V11 run dir: `{experiment['v11_run_dir']}`",
        f"- Strict audit labels: `{experiment['strict_label_set']}`",
        f"- Runner: `{experiment['runner']}`",
        "",
        "## Summary",
        "",
        "| Condition | Rows | Answerable | V11 lightweight supported | Strict supported | Strict or partial | Partial | Rejected answerable | Strict precision among accepted | Downgrade among lightweight | Citation format error | Supported refusal |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {condition} | {row_count} | {answerable_count} | {v11_lightweight_supported_rate:.3f} | "
            "{strict_supported_rate:.3f} | {strict_or_partial_supported_rate:.3f} | "
            "{partial_supported_rate:.3f} | {rejected_answerable_rate:.3f} | "
            "{strict_precision_among_accepted:.3f} | {downgrade_rate_among_lightweight_supported:.3f} | "
            "{strict_citation_error_rate_among_accepted:.3f} | {supported_refusal_rate:.3f} |".format(**summary)
        )

    lines.extend(["", "## Audit Rows", ""])
    for row in experiment["rows"]:
        lines.append(
            f"- `{row['condition']}` `{row['id']}` action={row.get('constrained_retry_action')} "
            f"light={row['lightweight_supported']} strict={row['strict_label']} "
            f"citation_ok={row['strict_citation_ok']} rationale={row['strict_rationale']}"
        )

    lines.extend(["", "## Downgraded Lightweight-Supported Answers", ""])
    for row in experiment["rows"]:
        if row["downgraded_from_lightweight"]:
            answer = " ".join(str(row.get("constrained_retry_answer", "")).split())[:260]
            lines.append(
                f"- `{row['condition']}` `{row['id']}` strict={row['strict_label']} "
                f"answer={answer} rationale={row['strict_rationale']}"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run strict support audit over v11 LinearAXIOM outputs.")
    parser.add_argument("--v11-run-dir", default="axiom/runs/linear_axiom_v11_constraint_aware_retry")
    parser.add_argument("--strict-label-set", default="axiom/data/eval_sets/linear_algebra_v11_strict_audit_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v12_strict_support_audit")
    parser.add_argument("--experiment-id", default="linear_axiom_v12_strict_support_audit")
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels = load_labels(Path(args.strict_label_set))
    source_rows = [
        row
        for row in read_jsonl(Path(args.v11_run_dir) / "rows.jsonl")
        if str(row.get("condition")) in set(args.conditions)
    ]
    rows = enrich_rows(source_rows, labels)
    summaries = [summarize([row for row in rows if row["condition"] == condition]) for condition in args.conditions]
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "v11_run_dir": args.v11_run_dir,
        "strict_label_set": args.strict_label_set,
        "conditions": args.conditions,
        "summaries": summaries,
        "rows": rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
