from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import write_jsonl


DEFAULT_GROUPS = {
    "v20_unseen": "axiom/runs/linear_axiom_v22_2_adaptive_graph_routing_threshold_{threshold}",
    "v19_validation": "axiom/runs/linear_axiom_v22_3_adaptive_graph_routing_threshold_validation_{threshold}",
}
DEFAULT_THRESHOLDS = ("1_0", "0_8", "0_5", "0_2", "0_0")
METRIC_KEYS = (
    "top1_keyword_recall",
    "topk_keyword_recall",
    "topk_concept_recall",
    "section_mrr",
    "source_role_mrr",
    "exercise_mrr",
)


def threshold_value(threshold: str) -> float:
    return float(threshold.replace("_", "."))


def load_experiment(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def graph_enabled(row: dict[str, Any]) -> bool:
    results = row.get("results") or []
    return bool(results and results[0].get("graph_enabled"))


def graph_candidate_count(row: dict[str, Any]) -> int:
    return sum(1 for item in row.get("results") or [] if item.get("graph_enabled"))


def row_delta(group: str, threshold: str, base: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    score_delta = None
    if base.get("top_score") is not None and graph.get("top_score") is not None:
        score_delta = float(graph["top_score"]) - float(base["top_score"])
    return {
        "group": group,
        "threshold": threshold_value(threshold),
        "id": base["id"],
        "intent": base.get("intent"),
        "graph_enabled": graph_enabled(graph),
        "graph_candidate_count": graph_candidate_count(graph),
        "base_top_chunk": base.get("top_chunk"),
        "graph_top_chunk": graph.get("top_chunk"),
        "base_top_section": base.get("top_section_label"),
        "graph_top_section": graph.get("top_section_label"),
        "top_chunk_flipped": base.get("top_chunk") != graph.get("top_chunk"),
        "top_section_flipped": base.get("top_section_label") != graph.get("top_section_label"),
        "base_top_score": base.get("top_score"),
        "graph_top_score": graph.get("top_score"),
        "top_score_delta": score_delta,
        "top_score_changed": bool(score_delta is not None and abs(score_delta) > 1e-9),
        "base_topk_keyword_recall": base.get("topk_keyword_recall"),
        "graph_topk_keyword_recall": graph.get("topk_keyword_recall"),
        "base_section_rr": base.get("section_rr"),
        "graph_section_rr": graph.get("section_rr"),
    }


def summarize_threshold(group: str, threshold: str, run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    experiment = load_experiment(run_dir / "results.json")
    if len(experiment["results"]) < 2:
        raise ValueError(f"{run_dir} does not contain baseline and graph results")
    baseline = experiment["results"][0]
    graph = experiment["results"][-1]
    base_summary = baseline["summary"]
    graph_summary = graph["summary"]
    base_rows = {str(row["id"]): row for row in baseline["rows"]}
    graph_rows = {str(row["id"]): row for row in graph["rows"]}
    deltas = [row_delta(group, threshold, base_rows[row_id], graph_rows[row_id]) for row_id in sorted(graph_rows)]
    enabled = [row for row in deltas if row["graph_enabled"]]
    score_changed = [row for row in deltas if row["top_score_changed"]]
    top_chunk_flips = [row for row in deltas if row["top_chunk_flipped"]]
    section_flips = [row for row in deltas if row["top_section_flipped"]]
    summary = {
        "group": group,
        "threshold": threshold_value(threshold),
        "run_dir": str(run_dir),
        "row_count": len(deltas),
        "graph_enabled_rows": len(enabled),
        "graph_enabled_candidates": sum(int(row["graph_candidate_count"]) for row in deltas),
        "top_score_changed_rows": len(score_changed),
        "top_chunk_flips": len(top_chunk_flips),
        "top_section_flips": len(section_flips),
        "top_score_changed_ids": [row["id"] for row in score_changed],
        "graph_enabled_ids": [row["id"] for row in enabled],
    }
    for key in METRIC_KEYS:
        summary[f"base_{key}"] = base_summary.get(key)
        summary[f"graph_{key}"] = graph_summary.get(key)
        base_value = float(base_summary.get(key, 0.0) or 0.0)
        graph_value = float(graph_summary.get(key, 0.0) or 0.0)
        summary[f"delta_{key}"] = graph_value - base_value
    return summary, deltas


def aggregate_policy(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    thresholds = sorted({float(row["threshold"]) for row in rows}, reverse=True)
    aggregated = []
    for threshold in thresholds:
        selected = [row for row in rows if float(row["threshold"]) == threshold]
        aggregated.append(
            {
                "threshold": threshold,
                "groups": [row["group"] for row in selected],
                "avg_graph_enabled_rows": statistics.mean(float(row["graph_enabled_rows"]) for row in selected),
                "avg_graph_enabled_candidates": statistics.mean(
                    float(row["graph_enabled_candidates"]) for row in selected
                ),
                "avg_top_score_changed_rows": statistics.mean(float(row["top_score_changed_rows"]) for row in selected),
                "total_top_chunk_flips": sum(int(row["top_chunk_flips"]) for row in selected),
                "total_top_section_flips": sum(int(row["top_section_flips"]) for row in selected),
                "min_delta_top1_keyword_recall": min(float(row["delta_top1_keyword_recall"]) for row in selected),
                "min_delta_topk_keyword_recall": min(float(row["delta_topk_keyword_recall"]) for row in selected),
                "min_delta_topk_concept_recall": min(float(row["delta_topk_concept_recall"]) for row in selected),
                "min_delta_section_mrr": min(float(row["delta_section_mrr"]) for row in selected),
            }
        )
    return aggregated


def choose_default_policy(aggregated: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [
        row
        for row in aggregated
        if row["total_top_chunk_flips"] == 0
        and row["total_top_section_flips"] == 0
        and row["min_delta_top1_keyword_recall"] >= -1e-9
        and row["min_delta_topk_keyword_recall"] >= -1e-9
        and row["min_delta_topk_concept_recall"] >= -1e-9
        and row["avg_graph_enabled_rows"] > 0
    ]
    if not valid:
        return {
            "default_threshold": 0.0,
            "policy": "strict_cost_control",
            "reason": "No nonzero graph threshold preserved aggregate retrieval metrics and rank stability.",
        }
    selected = sorted(
        valid,
        key=lambda row: (
            float(row["avg_graph_enabled_candidates"]),
            abs(float(row["threshold"]) - 0.5),
            float(row["threshold"]),
        ),
    )[0]
    return {
        "default_threshold": selected["threshold"],
        "policy": "moderate_adaptive_graph",
        "reason": (
            "Selected the lowest nonzero graph-candidate budget that preserved top-k/concept recall and produced "
            "no top-section or top-chunk flips across v20 unseen and v19 validation sweeps."
        ),
        "strict_cost_threshold": 0.0,
        "broad_recall_threshold": 0.8,
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Recommended policy: `{experiment['policy']['policy']}`",
        f"- Default threshold: `{experiment['policy']['default_threshold']}`",
        f"- Reason: {experiment['policy']['reason']}",
        "",
        "## Per-Split Threshold Summary",
        "",
        "| Group | Threshold | Top1 | Top-k | Concept | Section MRR | Graph rows | Graph candidates | Score changed | Top chunk flips | Top section flips |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["threshold_summaries"]:
        lines.append(
            "| {group} | {threshold:.1f} | {graph_top1_keyword_recall:.3f} | "
            "{graph_topk_keyword_recall:.3f} | {graph_topk_concept_recall:.3f} | "
            "{graph_section_mrr:.3f} | {graph_enabled_rows}/{row_count} | "
            "{graph_enabled_candidates} | {top_score_changed_rows} | {top_chunk_flips} | "
            "{top_section_flips} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Cross-Split Policy View",
            "",
            "| Threshold | Avg graph rows | Avg graph candidates | Avg score changed | Chunk flips | Section flips | Min top1 delta | Min top-k delta | Min concept delta | Min section MRR delta |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in experiment["aggregated_policy"]:
        lines.append(
            "| {threshold:.1f} | {avg_graph_enabled_rows:.1f} | {avg_graph_enabled_candidates:.1f} | "
            "{avg_top_score_changed_rows:.1f} | {total_top_chunk_flips} | {total_top_section_flips} | "
            "{min_delta_top1_keyword_recall:.3f} | {min_delta_topk_keyword_recall:.3f} | "
            "{min_delta_topk_concept_recall:.3f} | {min_delta_section_mrr:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Operating Modes",
            "",
            "- `0.0`: strict/cost-control mode; disables graph bonus while preserving baseline behavior.",
            f"- `{experiment['policy']['default_threshold']}`: recommended default adaptive mode.",
            "- `0.8` or `1.0`: broad-recall exploration mode; uses more graph candidates without observed rank flips on these splits.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select the default adaptive graph threshold from v22 sweeps.")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v22_4_adaptive_graph_policy_selection")
    parser.add_argument("--experiment-id", default="linear_axiom_v22_4_adaptive_graph_policy_selection")
    parser.add_argument("--runner", default="local")
    parser.add_argument("--thresholds", nargs="+", default=list(DEFAULT_THRESHOLDS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    threshold_summaries: list[dict[str, Any]] = []
    row_deltas: list[dict[str, Any]] = []
    for group, template in DEFAULT_GROUPS.items():
        for threshold in args.thresholds:
            summary, deltas = summarize_threshold(group, threshold, Path(template.format(threshold=threshold)))
            threshold_summaries.append(summary)
            row_deltas.extend(deltas)
    aggregated = aggregate_policy(threshold_summaries)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "groups": DEFAULT_GROUPS,
        "thresholds": [threshold_value(item) for item in args.thresholds],
        "threshold_summaries": threshold_summaries,
        "aggregated_policy": aggregated,
        "policy": choose_default_policy(aggregated),
        "row_deltas": row_deltas,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", row_deltas)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
