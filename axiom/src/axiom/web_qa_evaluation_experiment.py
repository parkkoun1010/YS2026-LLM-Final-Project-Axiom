from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl, write_jsonl
from axiom.metadata_ablation_experiment import evidence_package_verdict
from axiom.targeted_broad_retry_experiment import select_targeted_evidence, strict_citation_error
from axiom.web_app import (
    DEFAULT_ALIAS_MODE,
    extractive_answer,
    get_chunk_cache,
    get_retriever,
    runtime_row_for_question,
    select_web_evidence,
)


DEFAULT_EVAL_SET = "axiom/data/eval_sets/linear_algebra_v48_fresh_localized_alias_retrieval_v0.jsonl"
DEFAULT_UNSUPPORTED_SET = "axiom/data/eval_sets/linear_algebra_v48_fresh_localized_alias_unsupported_v0.jsonl"
DEFAULT_PROCESSED_ROOT = "axiom/data/processed"
DEFAULT_INDEX_NAME = "linear_algebra_graph_section_v0"
DEFAULT_MODES = (
    "localized_registry_query",
    "query_signal_guard",
    DEFAULT_ALIAS_MODE,
)


def load_rows(eval_set: Path, unsupported_set: Path) -> list[dict[str, Any]]:
    return read_jsonl(eval_set) + read_jsonl(unsupported_set)


def run_web_condition(
    *,
    condition: str,
    metadata_mode: str,
    rows: list[dict[str, Any]],
    processed_root: str,
    index_name: str,
    alias_dtype: str,
    top_k: int,
    selected_k: int,
    max_chars_per_candidate: int,
) -> list[dict[str, Any]]:
    retriever = get_retriever(processed_root, index_name)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        started = time.perf_counter()
        question = str(row.get("question", ""))
        retrieved = retriever.search(question, top_k=top_k, max_chars=max_chars_per_candidate)
        runtime = runtime_row_for_question(
            question,
            metadata_mode,
            retrieved,
            processed_root=processed_root,
            alias_dtype=alias_dtype,
        )
        if condition == "legacy":
            selected = select_targeted_evidence(
                runtime,
                selected_k=selected_k,
                processed_root=Path(processed_root),
                chunk_cache=get_chunk_cache(processed_root),
            )
        elif condition == "guarded":
            selected = select_web_evidence(
                runtime,
                selected_k=selected_k,
                processed_root=processed_root,
                safety_gate=True,
            )
        else:
            raise ValueError(f"Unknown condition: {condition}")

        answer = extractive_answer(question, runtime, selected)
        supported, missing = evidence_package_verdict(row, selected)
        answerable = bool(row.get("answerable", True))
        elapsed = time.perf_counter() - started
        outputs.append(
            {
                "condition": condition,
                "mode": metadata_mode,
                "id": row.get("id"),
                "intent": row.get("intent") if answerable else "unsupported",
                "answerable": answerable,
                "question": question,
                "runtime_concepts": runtime.get("expected_concepts", []),
                "runtime_sections": runtime.get("expected_section_labels", []),
                "runtime_roles": runtime.get("expected_source_roles", []),
                "web_refusal_reason": runtime.get("web_refusal_reason", ""),
                "retrieved_chunk_ids": [item.get("chunk_id") for item in retrieved],
                "selected_chunk_ids": [item.get("chunk_id") for item in selected],
                "selected_sections": [item.get("section_label") for item in selected],
                "selected_roles": [item.get("source_role") for item in selected],
                "evidence_package_supported": supported,
                "evidence_package_missing": missing,
                "answer": answer,
                "citation_error": strict_citation_error(answer, selected),
                "latency_sec": elapsed,
            }
        )
    return outputs


def summarize(rows: list[dict[str, Any]], condition: str, mode: str) -> dict[str, Any]:
    selected = [row for row in rows if row["condition"] == condition and row["mode"] == mode]
    answerable = [row for row in selected if row["answerable"]]
    unsupported = [row for row in selected if not row["answerable"]]
    supported = [row for row in answerable if row["evidence_package_supported"]]
    unsupported_empty = [row for row in unsupported if not row["selected_chunk_ids"]]
    citation_clean = [row for row in selected if not row["citation_error"]]
    latencies = [float(row["latency_sec"]) for row in selected]
    return {
        "condition": condition,
        "mode": mode,
        "row_count": len(selected),
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "answerable_evidence_support_rate": len(supported) / len(answerable) if answerable else 0.0,
        "unsupported_empty_selection_rate": len(unsupported_empty) / len(unsupported) if unsupported else 0.0,
        "unsupported_false_evidence_rate": 1.0 - (len(unsupported_empty) / len(unsupported) if unsupported else 0.0),
        "citation_clean_rate": len(citation_clean) / len(selected) if selected else 0.0,
        "avg_latency_sec": statistics.mean(latencies) if latencies else 0.0,
        "p95_latency_sec": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else 0.0,
        "failed_answerable_ids": [str(row["id"]) for row in answerable if not row["evidence_package_supported"]],
        "unsupported_with_evidence_ids": [str(row["id"]) for row in unsupported if row["selected_chunk_ids"]],
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Processed root: `{experiment['processed_root']}`",
        f"- Index: `{experiment['index_name']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Unsupported eval set: `{experiment['unsupported_eval_set']}`",
        "",
        "## Summary",
        "",
        "| Condition | Mode | Evidence support | Unsupported empty | Unsupported false evidence | Avg sec | Failed answerable | Unsupported with evidence |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {condition} | {mode} | {answerable_evidence_support_rate:.3f} | "
            "{unsupported_empty_selection_rate:.3f} | {unsupported_false_evidence_rate:.3f} | "
            "{avg_latency_sec:.2f} | {failed_answerable_ids} | {unsupported_with_evidence_ids} |".format(**row)
        )
    lines.extend(["", "## Safety Notes", ""])
    lines.append(
        "- `legacy` uses the old web behavior: if the structured query has no reliable target, retrieval fallback can still select evidence."
    )
    lines.append(
        "- `guarded` adds web-time out-of-scope and no-target gates before evidence selection."
    )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the user-facing LinearAXIOM web QA evidence path.")
    parser.add_argument("--processed-root", default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--index-name", default=DEFAULT_INDEX_NAME)
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--unsupported-eval-set", default=DEFAULT_UNSUPPORTED_SET)
    parser.add_argument("--modes", nargs="+", default=list(DEFAULT_MODES))
    parser.add_argument("--conditions", nargs="+", default=["legacy", "guarded"])
    parser.add_argument("--alias-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selected-k", type=int, default=3)
    parser.add_argument("--max-chars-per-candidate", type=int, default=1400)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v49_web_qa_evaluation")
    parser.add_argument("--experiment-id", default="linear_axiom_v49_web_qa_evaluation")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(Path(args.eval_set), Path(args.unsupported_eval_set))
    all_rows: list[dict[str, Any]] = []
    for condition in args.conditions:
        for mode in args.modes:
            all_rows.extend(
                run_web_condition(
                    condition=condition,
                    metadata_mode=mode,
                    rows=rows,
                    processed_root=args.processed_root,
                    index_name=args.index_name,
                    alias_dtype=args.alias_dtype,
                    top_k=args.top_k,
                    selected_k=args.selected_k,
                    max_chars_per_candidate=args.max_chars_per_candidate,
                )
            )

    summaries = [
        summarize(all_rows, condition, mode)
        for condition in args.conditions
        for mode in args.modes
    ]
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "processed_root": args.processed_root,
        "index_name": args.index_name,
        "eval_set": args.eval_set,
        "unsupported_eval_set": args.unsupported_eval_set,
        "modes": args.modes,
        "conditions": args.conditions,
        "summaries": summaries,
        "rows": all_rows,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
