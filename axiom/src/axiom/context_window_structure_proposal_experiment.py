from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from axiom.automatic_layout_structure_benchmark_experiment import extract_lines
from axiom.io import write_jsonl
from axiom.linear_structuring import DEFAULT_SOLUTIONS, DEFAULT_TEXTBOOK, filter_body_pages
from axiom.local_model_structure_induction_experiment import (
    DEFAULT_LABELS,
    DEFAULT_MODELS,
    STRUCTURAL_LABELS,
    compact_text,
    line_is_sampleable,
    parse_label,
    select_evenly,
    silver_label,
    validator_supports,
)
from axiom.real_parser_adapter_benchmark_experiment import EXTRACTORS


PROMPT_MODES = ("single_line", "context_window")


def build_context_lines(lines: list[dict[str, Any]], index: int, window: int, max_chars: int) -> list[dict[str, Any]]:
    start = max(0, index - window)
    end = min(len(lines), index + window + 1)
    rows: list[dict[str, Any]] = []
    for offset in range(start, end):
        line = lines[offset]
        rows.append(
            {
                "relative_index": offset - index,
                "page": line.get("page"),
                "role": line.get("role"),
                "section_label": line.get("section_label"),
                "exercise_label": line.get("exercise_label"),
                "text": compact_text(str(line.get("text", "")), max_chars),
            }
        )
    return rows


def build_context_samples(
    *,
    textbook: Path,
    solutions: Path,
    adapters: list[str],
    mode: str,
    max_samples_per_label: int,
    max_chars: int,
    context_window: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    failures: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    source_root = textbook.parent

    for adapter in adapters:
        if adapter not in EXTRACTORS:
            raise ValueError(f"Unknown adapter: {adapter}. Available: {', '.join(EXTRACTORS)}")
        extractor: Callable[[Path, Path], list[dict[str, Any]]] = EXTRACTORS[adapter]
        try:
            raw_textbook = extractor(textbook, source_root)
            raw_solutions = extractor(solutions, source_root)
        except Exception as exc:
            failures.append({"adapter": adapter, "error": str(exc)})
            continue
        pages = filter_body_pages(raw_textbook, 24) + filter_body_pages(raw_solutions, 9)
        lines = extract_lines(pages, mode=mode)
        buckets: dict[str, list[tuple[int, dict[str, Any]]]] = {label: [] for label in DEFAULT_LABELS}
        seen_texts: set[tuple[str, str]] = set()
        for index, line in enumerate(lines):
            if not line_is_sampleable(line):
                continue
            label = silver_label(line)
            text = compact_text(str(line.get("text", "")), max_chars)
            key = (label, text.lower())
            if key in seen_texts:
                continue
            seen_texts.add(key)
            buckets[label].append((index, line))
        for label in DEFAULT_LABELS:
            for sample_index, (line_index, line) in enumerate(
                select_evenly(buckets[label], max_samples_per_label), start=1
            ):
                samples.append(
                    {
                        "row_type": "sample",
                        "sample_id": f"{adapter}_{label}_{sample_index:02d}",
                        "adapter": adapter,
                        "mode": mode,
                        "silver_label": label,
                        "role": line.get("role"),
                        "page": line.get("page"),
                        "line_index": line.get("line_index"),
                        "global_line_index": line_index,
                        "section_label": line.get("section_label"),
                        "exercise_label": line.get("exercise_label"),
                        "is_formula_line": bool(line.get("is_formula_line")),
                        "is_table_like": bool(line.get("is_table_like")),
                        "text": compact_text(str(line.get("text", "")), max_chars),
                        "context_lines": build_context_lines(lines, line_index, context_window, max_chars),
                    }
                )
    return samples, failures


def render_context(row: dict[str, Any]) -> str:
    lines: list[str] = []
    for context in row.get("context_lines", []):
        prefix = "CURRENT" if context["relative_index"] == 0 else f"{context['relative_index']:+d}"
        section = context.get("section_label") or "-"
        exercise = context.get("exercise_label") or "-"
        lines.append(
            f"[{prefix}] page={context.get('page')} role={context.get('role')} "
            f"section={section} exercise={exercise}: {context.get('text')}"
        )
    return "\n".join(lines)


def build_prompt(row: dict[str, Any], prompt_mode: str) -> list[dict[str, str]]:
    labels = ", ".join(DEFAULT_LABELS)
    system = (
        "You label exactly one CURRENT parsed line from a linear algebra textbook or solution manual. "
        f"Choose one label from: {labels}. "
        "heading means a section title like 4.6 Diagonalization. "
        "exercise means a solution-manual exercise item. "
        "theorem/example/proof are semantic block starts. "
        "formula means mathematical notation or equations. "
        "irrelevant means ordinary prose, page text, or unclear material. "
        "Return only JSON like {\"label\":\"formula\"}."
    )
    if prompt_mode == "single_line":
        user = (
            f"Source role: {row['role']}\n"
            f"Page: {row['page']}\n"
            f"CURRENT line: {row['text']}\n"
            "JSON:"
        )
    elif prompt_mode == "context_window":
        user = (
            "Use the nearby parser lines only to label the CURRENT line. "
            "Do not label the previous or next lines.\n"
            f"Context window:\n{render_context(row)}\n"
            "JSON:"
        )
    else:
        raise ValueError(f"Unknown prompt mode: {prompt_mode}")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def render_messages(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(f"{message['role'].upper()}:\n{message['content']}" for message in messages)


class ContextStructureLabeler:
    def __init__(self, model_id: str, dtype: str, max_new_tokens: int) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            local_files_only=True,
            torch_dtype=dtype_map[dtype],
            device_map="auto",
        )
        self.load_sec = time.perf_counter() - started

    def classify(self, row: dict[str, Any], prompt_mode: str) -> tuple[str, str, float]:
        import torch

        messages = build_prompt(row, prompt_mode)
        if getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = render_messages(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        first_device = next(self.model.parameters()).device
        inputs = {key: value.to(first_device) for key, value in inputs.items()}
        started = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - started
        new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return parse_label(raw), raw, elapsed


def evaluate_models(
    *,
    model_id: str,
    samples: list[dict[str, Any]],
    prompt_modes: list[str],
    dtype: str,
    max_new_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    labeler = ContextStructureLabeler(model_id, dtype, max_new_tokens)
    rows: list[dict[str, Any]] = []
    for prompt_mode in prompt_modes:
        for sample in samples:
            prediction, raw, latency = labeler.classify(sample, prompt_mode)
            guarded_prediction = prediction if validator_supports(prediction, sample) else "irrelevant"
            silver = str(sample["silver_label"])
            rows.append(
                {
                    **sample,
                    "row_type": "prediction",
                    "model_id": model_id,
                    "prompt_mode": prompt_mode,
                    "model_label": prediction,
                    "model_raw": raw,
                    "model_correct": prediction == silver,
                    "guarded_label": guarded_prediction,
                    "guarded_correct": guarded_prediction == silver,
                    "guard_rejected": guarded_prediction != prediction,
                    "model_false_structural_on_irrelevant": silver == "irrelevant"
                    and prediction in STRUCTURAL_LABELS,
                    "guarded_false_structural_on_irrelevant": silver == "irrelevant"
                    and guarded_prediction in STRUCTURAL_LABELS,
                    "latency_sec": latency,
                }
            )
    return rows, {"model_id": model_id, "model_load_sec": labeler.load_sec}


def rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(1 for row in rows if row.get(field)) / len(rows) if rows else 0.0


def macro_f1(rows: list[dict[str, Any]], prediction_field: str) -> float:
    scores: list[float] = []
    for label in DEFAULT_LABELS:
        tp = sum(1 for row in rows if row["silver_label"] == label and row[prediction_field] == label)
        fp = sum(1 for row in rows if row["silver_label"] != label and row[prediction_field] == label)
        fn = sum(1 for row in rows if row["silver_label"] == label and row[prediction_field] != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return statistics.mean(scores) if scores else 0.0


def summarize_subset(rows: list[dict[str, Any]], load_sec: float) -> dict[str, Any]:
    structural = [row for row in rows if row["silver_label"] in STRUCTURAL_LABELS]
    irrelevant = [row for row in rows if row["silver_label"] == "irrelevant"]
    latencies = [float(row["latency_sec"]) for row in rows]
    return {
        "model_id": rows[0]["model_id"] if rows else "",
        "prompt_mode": rows[0]["prompt_mode"] if rows else "",
        "sample_count": len(rows),
        "model_load_sec": load_sec,
        "model_accuracy": rate(rows, "model_correct"),
        "guarded_accuracy": rate(rows, "guarded_correct"),
        "model_macro_f1": macro_f1(rows, "model_label"),
        "guarded_macro_f1": macro_f1(rows, "guarded_label"),
        "model_structural_recall": rate(structural, "model_correct"),
        "guarded_structural_recall": rate(structural, "guarded_correct"),
        "model_false_structural_on_irrelevant_rate": rate(irrelevant, "model_false_structural_on_irrelevant"),
        "guarded_false_structural_on_irrelevant_rate": rate(
            irrelevant, "guarded_false_structural_on_irrelevant"
        ),
        "guard_rejection_rate": rate(rows, "guard_rejected"),
        "avg_latency_sec": statistics.mean(latencies) if latencies else 0.0,
        "p95_latency_sec": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else 0.0,
        "failed_structural_ids": [
            str(row["sample_id"]) for row in structural if not row["guarded_correct"]
        ],
        "false_structural_irrelevant_ids": [
            str(row["sample_id"]) for row in irrelevant if row["model_false_structural_on_irrelevant"]
        ],
        "prediction_counts": dict(Counter(row["model_label"] for row in rows)),
        "guarded_prediction_counts": dict(Counter(row["guarded_label"] for row in rows)),
    }


def summarize_predictions(rows: list[dict[str, Any]], load_info: dict[str, Any]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for prompt_mode in PROMPT_MODES:
        subset = [row for row in rows if row["prompt_mode"] == prompt_mode]
        if subset:
            summaries.append(summarize_subset(subset, float(load_info["model_load_sec"])))
    return summaries


def comparison_summary(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by_model = {row["model_id"] for row in summaries}
    for model_id in sorted(by_model):
        single = next(
            (row for row in summaries if row["model_id"] == model_id and row["prompt_mode"] == "single_line"),
            None,
        )
        context = next(
            (row for row in summaries if row["model_id"] == model_id and row["prompt_mode"] == "context_window"),
            None,
        )
        if not single or not context:
            continue
        rows.append(
            {
                "model_id": model_id,
                "guarded_accuracy_delta": context["guarded_accuracy"] - single["guarded_accuracy"],
                "guarded_macro_f1_delta": context["guarded_macro_f1"] - single["guarded_macro_f1"],
                "guarded_structural_recall_delta": context["guarded_structural_recall"]
                - single["guarded_structural_recall"],
                "model_false_structural_delta": context["model_false_structural_on_irrelevant_rate"]
                - single["model_false_structural_on_irrelevant_rate"],
                "avg_latency_delta_sec": context["avg_latency_sec"] - single["avg_latency_sec"],
                "single_failed_structural_ids": single["failed_structural_ids"],
                "context_failed_structural_ids": context["failed_structural_ids"],
                "recovered_structural_ids": sorted(
                    set(single["failed_structural_ids"]) - set(context["failed_structural_ids"])
                ),
                "new_failed_structural_ids": sorted(
                    set(context["failed_structural_ids"]) - set(single["failed_structural_ids"])
                ),
            }
        )
    return rows


def sample_summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "sample_count": len(samples),
        "label_counts": dict(Counter(row["silver_label"] for row in samples)),
        "adapter_counts": dict(Counter(row["adapter"] for row in samples)),
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Textbook: `{experiment['textbook']}`",
        f"- Solutions: `{experiment['solutions']}`",
        f"- Adapters: `{', '.join(experiment['adapters'])}`",
        f"- Parser mode: `{experiment['parser_mode']}`",
        f"- Context window: `{experiment['context_window']}`",
        f"- Sample count: `{experiment['sample_summary']['sample_count']}`",
        "",
        "## Context-Window Structure Labeling",
        "",
        "| Model | Prompt | Samples | Model acc | Guarded acc | Model macro F1 | Guarded macro F1 | Structural recall | False structural on irrelevant | Guarded false structural | Guard reject | Avg sec |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {model_id} | {prompt_mode} | {sample_count} | {model_accuracy:.3f} | "
            "{guarded_accuracy:.3f} | {model_macro_f1:.3f} | {guarded_macro_f1:.3f} | "
            "{guarded_structural_recall:.3f} | {model_false_structural_on_irrelevant_rate:.3f} | "
            "{guarded_false_structural_on_irrelevant_rate:.3f} | {guard_rejection_rate:.3f} | "
            "{avg_latency_sec:.2f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Single-Line To Context Delta",
            "",
            "| Model | Guarded acc delta | Guarded macro F1 delta | Structural recall delta | False structural delta | Avg sec delta | Recovered structural | New structural failures |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in experiment["comparisons"]:
        lines.append(
            "| {model_id} | {guarded_accuracy_delta:.3f} | {guarded_macro_f1_delta:.3f} | "
            "{guarded_structural_recall_delta:.3f} | {model_false_structural_delta:.3f} | "
            "{avg_latency_delta_sec:.2f} | {recovered_structural_ids} | {new_failed_structural_ids} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This keeps the v60 silver-label and guard setup, but tests whether nearby parser lines help the model recover missed structure labels.",
            "- A useful context window should increase guarded structural recall without increasing guarded false structural labels.",
            "- If context worsens recall or increases model-only false structure, the next repair should be more selective context construction rather than longer prompts alone.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test parser context windows for local model structure labeling.")
    parser.add_argument("--textbook", default=str(DEFAULT_TEXTBOOK))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS))
    parser.add_argument("--adapters", nargs="+", default=["pypdf", "poppler_layout"])
    parser.add_argument("--parser-mode", default="normalized_inline")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--prompt-modes", nargs="+", default=list(PROMPT_MODES))
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-samples-per-label", type=int, default=4)
    parser.add_argument("--max-line-chars", type=int, default=220)
    parser.add_argument("--context-window", type=int, default=2)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v61_context_window_structure_proposal")
    parser.add_argument("--experiment-id", default="linear_axiom_v61_context_window_structure_proposal")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    textbook = Path(args.textbook).expanduser()
    solutions = Path(args.solutions).expanduser()
    samples, failures = build_context_samples(
        textbook=textbook,
        solutions=solutions,
        adapters=args.adapters,
        mode=args.parser_mode,
        max_samples_per_label=args.max_samples_per_label,
        max_chars=args.max_line_chars,
        context_window=args.context_window,
    )
    all_rows: list[dict[str, Any]] = list(samples)
    summaries: list[dict[str, Any]] = []
    for model_id in args.models:
        prediction_rows, load_info = evaluate_models(
            model_id=model_id,
            samples=samples,
            prompt_modes=args.prompt_modes,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
        )
        all_rows.extend(prediction_rows)
        summaries.extend(summarize_predictions(prediction_rows, load_info))
    comparisons = comparison_summary(summaries)
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "textbook": str(textbook),
        "solutions": str(solutions),
        "adapters": args.adapters,
        "parser_mode": args.parser_mode,
        "context_window": args.context_window,
        "models": args.models,
        "prompt_modes": args.prompt_modes,
        "sample_summary": sample_summary(samples),
        "failures": failures,
        "summaries": summaries,
        "comparisons": comparisons,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    print(markdown_summary(experiment))
    if failures:
        print("Adapter failures:", json.dumps(failures, ensure_ascii=False))


if __name__ == "__main__":
    main()
