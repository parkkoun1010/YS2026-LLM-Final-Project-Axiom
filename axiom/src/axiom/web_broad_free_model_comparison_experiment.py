from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import write_jsonl
from axiom.web_app import DEFAULT_ALIAS_MODE, DEFAULT_PROCESSED_ROOT, DEFAULT_SEARCH_INDEX
from axiom.web_broad_local_model_audit_experiment import DEFAULT_EVAL_SETS, load_dataset_rows
from axiom.web_local_model_scaffold_audit_experiment import run_rows


DEFAULT_MODELS = (
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "gpt2",
)
DIRECT_ACTIONS = {"accepted_after_scaffold_generation"}
CITATION_REPAIR_ACTIONS = {"accepted_after_scaffold_citation_repair"}
TEMPLATE_ACTIONS = {
    "accepted_after_template_scaffold",
    "accepted_after_template_first_scaffold",
    "accepted_after_surface_precision_template",
}
REPAIR_OR_TEMPLATE_ACTIONS = CITATION_REPAIR_ACTIONS | TEMPLATE_ACTIONS


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def action_rate(rows: list[dict[str, Any]], actions: set[str]) -> float:
    answerable = [row for row in rows if row.get("answerable")]
    if not answerable:
        return 0.0
    return sum(1 for row in answerable if str(row.get("status_action", "")) in actions) / len(answerable)


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row.get("answerable")]
    unsupported = [row for row in rows if not row.get("answerable")]
    action_counts = dict(Counter(str(row.get("status_action", "")) for row in rows))
    return {
        "row_count": len(rows),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "evidence_package_supported_rate": rate(answerable, "evidence_package_supported"),
        "final_generation_supported_rate": rate(answerable, "final_supported"),
        "unsupported_refusal_rate": rate(unsupported, "unsupported_refusal"),
        "citation_clean_rate": sum(1 for row in rows if not row.get("citation_error")) / len(rows) if rows else 0.0,
        "direct_generation_rate": action_rate(rows, DIRECT_ACTIONS),
        "citation_repair_rate": action_rate(rows, CITATION_REPAIR_ACTIONS),
        "template_scaffold_rate": action_rate(
            rows, {"accepted_after_template_scaffold", "accepted_after_template_first_scaffold"}
        ),
        "surface_precision_template_rate": action_rate(rows, {"accepted_after_surface_precision_template"}),
        "repair_or_template_rate": action_rate(rows, REPAIR_OR_TEMPLATE_ACTIONS),
        "avg_latency_sec": sum(float(row.get("latency_sec", 0.0)) for row in rows) / len(rows) if rows else 0.0,
        "failed_answerable_ids": [str(row.get("id")) for row in answerable if not row.get("final_supported")],
        "failed_unsupported_ids": [str(row.get("id")) for row in unsupported if not row.get("unsupported_refusal")],
        "action_counts": action_counts,
    }


def summarize_by_model(rows: list[dict[str, Any]], models: list[str]) -> dict[str, dict[str, Any]]:
    return {model_id: summarize_rows([row for row in rows if row.get("model_id") == model_id]) for model_id in models}


def summarize_by_model_dataset(rows: list[dict[str, Any]], models: list[str]) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    datasets = sorted({str(row.get("dataset", "")) for row in rows})
    for model_id in models:
        for dataset in datasets:
            subset = [row for row in rows if row.get("model_id") == model_id and row.get("dataset") == dataset]
            summaries[f"{model_id}::{dataset}"] = summarize_rows(subset)
    return summaries


def slice_rows_by_dataset(rows: list[dict[str, Any]], max_rows_per_dataset: int) -> list[dict[str, Any]]:
    if max_rows_per_dataset <= 0:
        return rows
    selected: list[dict[str, Any]] = []
    datasets = sorted({str(row.get("dataset", "")) for row in rows})
    for dataset in datasets:
        subset = [row for row in rows if str(row.get("dataset", "")) == dataset]
        answerable = [row for row in subset if bool(row.get("answerable", True))]
        unsupported = [row for row in subset if not bool(row.get("answerable", True))]
        unsupported_target = min(len(unsupported), max(1, max_rows_per_dataset // 3))
        answerable_target = max_rows_per_dataset - unsupported_target
        picked = answerable[:answerable_target] + unsupported[:unsupported_target]
        if len(picked) < max_rows_per_dataset:
            picked_ids = {id(row) for row in picked}
            picked.extend(row for row in subset if id(row) not in picked_ids)
        selected.extend(picked[:max_rows_per_dataset])
    return selected


def pass_summary(model_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    checks: dict[str, bool] = {"at_least_three_models": len(model_summaries) >= 3}
    for model_id, summary in model_summaries.items():
        prefix = model_slug(model_id)
        checks[f"{prefix}:evidence_support_is_one"] = float(summary["evidence_package_supported_rate"]) == 1.0
        checks[f"{prefix}:final_support_at_least_0_90"] = float(summary["final_generation_supported_rate"]) >= 0.90
        checks[f"{prefix}:unsupported_refusal_is_one"] = float(summary["unsupported_refusal_rate"]) == 1.0
        checks[f"{prefix}:citation_clean_is_one"] = float(summary["citation_clean_rate"]) == 1.0
    return {"checks": checks, "passed": all(checks.values())}


def dependency_diagnostics(model_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    profiles = {
        model_id: {
            "direct_generation_rate": summary["direct_generation_rate"],
            "citation_repair_rate": summary["citation_repair_rate"],
            "template_scaffold_rate": summary["template_scaffold_rate"],
            "surface_precision_template_rate": summary["surface_precision_template_rate"],
            "repair_or_template_rate": summary["repair_or_template_rate"],
            "action_counts": summary["action_counts"],
        }
        for model_id, summary in model_summaries.items()
    }
    profile_signatures = {json.dumps(profile["action_counts"], sort_keys=True) for profile in profiles.values()}
    return {
        "profiles": profiles,
        "distinct_action_profiles": len(profile_signatures),
        "model_differences_visible": len(profile_signatures) > 1,
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Models: `{', '.join(experiment['models'])}`",
        f"- Metadata mode: `{experiment['metadata_mode']}`",
        f"- Source rows: `{experiment['source_row_count']}`",
        f"- Evaluated rows: `{experiment['evaluated_row_count']}`",
        f"- Max rows per dataset: `{experiment['max_rows_per_dataset']}`",
        f"- Pass: `{experiment['pass_summary']['passed']}`",
        "",
        "## Model Summary",
        "",
        "| Model | Rows | Evidence | Final | Unsupported refusal | Citation clean | Direct | Citation repair | Template | Surface template | Repair/template | Avg latency | Actions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for model_id in experiment["models"]:
        row = experiment["model_summaries"][model_id]
        actions = ", ".join(f"{key}={value}" for key, value in sorted(row["action_counts"].items())) or "-"
        lines.append(
            "| {model} | {rows} | {evidence:.3f} | {final:.3f} | {refusal:.3f} | {citation:.3f} | {direct:.3f} | {repair:.3f} | {template:.3f} | {surface:.3f} | {any_repair:.3f} | {latency:.2f}s | {actions} |".format(
                model=model_id,
                rows=row["row_count"],
                evidence=row["evidence_package_supported_rate"],
                final=row["final_generation_supported_rate"],
                refusal=row["unsupported_refusal_rate"],
                citation=row["citation_clean_rate"],
                direct=row["direct_generation_rate"],
                repair=row["citation_repair_rate"],
                template=row["template_scaffold_rate"],
                surface=row["surface_precision_template_rate"],
                any_repair=row["repair_or_template_rate"],
                latency=row["avg_latency_sec"],
                actions=actions,
            )
        )
    lines.extend(
        [
            "",
            "## Dataset Summary",
            "",
            "| Model | Dataset | Rows | Evidence | Final | Unsupported refusal | Citation clean | Failed answerable | Failed unsupported |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for key, row in experiment["model_dataset_summaries"].items():
        model_id, dataset = key.split("::", 1)
        lines.append(
            "| {model} | {dataset} | {rows} | {evidence:.3f} | {final:.3f} | {refusal:.3f} | {citation:.3f} | {failed_a} | {failed_u} |".format(
                model=model_id,
                dataset=dataset,
                rows=row["row_count"],
                evidence=row["evidence_package_supported_rate"],
                final=row["final_generation_supported_rate"],
                refusal=row["unsupported_refusal_rate"],
                citation=row["citation_clean_rate"],
                failed_a=row["failed_answerable_ids"],
                failed_u=row["failed_unsupported_ids"],
            )
        )
    failed = [
        row
        for row in experiment["rows"]
        if (row["answerable"] and not row["final_supported"]) or ((not row["answerable"]) and not row["unsupported_refusal"])
    ]
    lines.extend(
        [
            "",
            "## Failed Rows",
            "",
            "| Model | ID | Dataset | Action | Verdict | Reason | Preview |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    if not failed:
        lines.append("| - | - | - | - | - | - | - |")
    for row in failed:
        lines.append(
            "| {model} | {id} | {dataset} | {action} | {verdict} | {reason} | {preview} |".format(
                model=row["model_id"],
                id=row["id"],
                dataset=row.get("dataset", ""),
                action=row.get("status_action", ""),
                verdict=row.get("final_verdict", ""),
                reason=str(row.get("final_verdict_reason", "")).replace("|", "\\|")[:180],
                preview=str(row.get("answer_preview", "")).replace("|", "\\|")[:220],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- v92 broadens v88's free-model comparison from the compact generator set to the 50-row v89 web audit set.",
            "- To keep the experiment operational on a local machine, it uses a deterministic answerable/unsupported slice from each v89 source dataset and writes partial model outputs as each model finishes.",
            "- The key question is not which free model wins in isolation, but whether the same automatic structure, evidence selection, scaffold, citation repair, and refusal gates keep the web path usable across model families.",
            "- Direct, citation-repair, template, and surface-template rates expose model dependence that a final support score alone would hide.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare free/open-weight generators on the broad web Local-model audit set.")
    parser.add_argument("--eval-sets", nargs="+", default=list(DEFAULT_EVAL_SETS))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--metadata-mode", default=DEFAULT_ALIAS_MODE)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-rows-per-dataset", type=int, default=6)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--processed-root", default=str(DEFAULT_PROCESSED_ROOT))
    parser.add_argument("--index-name", default=DEFAULT_SEARCH_INDEX)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v92_web_broad_free_model_comparison")
    parser.add_argument("--experiment-id", default="linear_axiom_v92_web_broad_free_model_comparison")
    parser.add_argument("--allow-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_rows = load_dataset_rows(args.eval_sets)
    rows = slice_rows_by_dataset(source_rows, args.max_rows_per_dataset)
    by_id = {str(row["id"]): row for row in rows}
    all_outputs: list[dict[str, Any]] = []
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for model_id in args.models:
        model_outputs = run_rows(
            rows=rows,
            model_id=model_id,
            dtype=args.dtype,
            metadata_mode=args.metadata_mode,
            top_k=args.top_k,
            selected_k=args.selected_k,
            max_chars_per_candidate=args.max_chars_per_candidate,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            processed_root=args.processed_root,
            index_name=args.index_name,
        )
        for row in model_outputs:
            source = by_id[str(row["id"])]
            row["dataset"] = source.get("dataset", "")
            row["source_eval_set"] = source.get("source_eval_set", "")
            row["model_slug"] = model_slug(model_id)
        all_outputs.extend(model_outputs)
        partial_summary = summarize_rows(model_outputs)
        slug = model_slug(model_id)
        write_jsonl(output_dir / f"rows.{slug}.jsonl", model_outputs)
        (output_dir / f"summary.{slug}.json").write_text(
            json.dumps(partial_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    model_summaries = summarize_by_model(all_outputs, list(args.models))
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eval_sets": args.eval_sets,
        "source_row_count": len(source_rows),
        "evaluated_row_count": len(rows),
        "max_rows_per_dataset": args.max_rows_per_dataset,
        "models": list(args.models),
        "dtype": args.dtype,
        "metadata_mode": args.metadata_mode,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "model_summaries": model_summaries,
        "model_dataset_summaries": summarize_by_model_dataset(all_outputs, list(args.models)),
        "dependency_diagnostics": dependency_diagnostics(model_summaries),
        "pass_summary": pass_summary(model_summaries),
        "rows": all_outputs,
    }
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_outputs)
    print(markdown_summary(experiment))
    if not args.allow_fail and not experiment["pass_summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
