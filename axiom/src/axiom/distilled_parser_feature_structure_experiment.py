from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.context_window_structure_proposal_experiment import (
    build_context_samples,
    render_context,
    sample_summary,
    summarize_subset,
)
from axiom.io import write_jsonl
from axiom.linear_structuring import DEFAULT_SOLUTIONS, DEFAULT_TEXTBOOK
from axiom.local_model_structure_induction_experiment import (
    DEFAULT_LABELS,
    DEFAULT_MODELS,
    STRONG_FORMULA_RE,
    STRUCTURAL_LABELS,
    compact_text,
    parse_label,
    validator_supports,
)


PROMPT_MODES = ("single_line", "context_window", "feature_hints")


def block_start_type(text: str) -> str:
    lower = text.strip().lower()
    if re.match(r"^(theorem|lemma|corollary|proposition)\b", lower):
        return "theorem"
    if re.match(r"^(example|example\s+\d+)\b", lower):
        return "example"
    if re.match(r"^(proof\b|proof\.|proof:|solution\.|solution:)\b", lower):
        return "proof"
    return "none"


def parser_feature_type(line: dict[str, Any]) -> str:
    text = str(line.get("text", ""))
    role = str(line.get("role", ""))
    if line.get("section_label"):
        return "heading_anchor"
    if role == "solution_manual" and line.get("exercise_label"):
        return "solution_exercise_anchor"
    start_type = block_start_type(text)
    if start_type != "none":
        return f"{start_type}_start"
    if bool(line.get("is_formula_line")) or bool(STRONG_FORMULA_RE.search(text)):
        return "formula_signal"
    return "ordinary"


def current_features(row: dict[str, Any]) -> dict[str, Any]:
    text = str(row.get("text", ""))
    role = str(row.get("role", ""))
    return {
        "role": role,
        "page": row.get("page"),
        "parser_type": parser_feature_type(row),
        "section_anchor": bool(row.get("section_label")),
        "section_label": row.get("section_label") or "",
        "solution_exercise_anchor": role == "solution_manual" and bool(row.get("exercise_label")),
        "exercise_label": row.get("exercise_label") or "",
        "block_start_type": block_start_type(text),
        "formula_signal": bool(row.get("is_formula_line")) or bool(STRONG_FORMULA_RE.search(text)),
        "table_like_signal": bool(row.get("is_table_like")),
        "char_count": len(text),
    }


def neighbor_features(row: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for context in row.get("context_lines", []):
        if context.get("relative_index") == 0:
            continue
        text = str(context.get("text", ""))
        feature_row = {
            "role": context.get("role"),
            "text": text,
            "section_label": context.get("section_label"),
            "exercise_label": context.get("exercise_label"),
            "is_formula_line": bool(STRONG_FORMULA_RE.search(text)),
            "is_table_like": False,
        }
        rows.append(
            {
                "relative_index": context.get("relative_index"),
                "role": context.get("role"),
                "parser_type": parser_feature_type(feature_row),
                "section_anchor": bool(context.get("section_label")),
                "solution_exercise_anchor": context.get("role") == "solution_manual"
                and bool(context.get("exercise_label")),
                "block_start_type": block_start_type(text),
                "formula_signal": bool(STRONG_FORMULA_RE.search(text)),
            }
        )
    return rows


def render_feature_hints(row: dict[str, Any]) -> str:
    payload = {
        "current_line_features": current_features(row),
        "neighbor_feature_types_only": neighbor_features(row),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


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
    elif prompt_mode == "feature_hints":
        user = (
            "Use the CURRENT line text plus the distilled parser features below. "
            "Neighbor features are type hints only; never label a neighbor line. "
            "If current-line features conflict, prefer section_anchor, then solution_exercise_anchor, "
            "then block_start_type, then formula_signal, then irrelevant.\n"
            f"CURRENT line: {compact_text(str(row['text']), 220)}\n"
            f"Distilled parser features:\n{render_feature_hints(row)}\n"
            "JSON:"
        )
    else:
        raise ValueError(f"Unknown prompt mode: {prompt_mode}")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def render_messages(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(f"{message['role'].upper()}:\n{message['content']}" for message in messages)


class FeatureStructureLabeler:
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
    labeler = FeatureStructureLabeler(model_id, dtype, max_new_tokens)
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
                    "current_features": current_features(sample),
                    "neighbor_features": neighbor_features(sample),
                }
            )
    return rows, {"model_id": model_id, "model_load_sec": labeler.load_sec}


def summarize_predictions(
    rows: list[dict[str, Any]], load_info: dict[str, Any], prompt_modes: list[str]
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for prompt_mode in prompt_modes:
        subset = [row for row in rows if row["prompt_mode"] == prompt_mode]
        if subset:
            summaries.append(summarize_subset(subset, float(load_info["model_load_sec"])))
    return summaries


def comparison_summary(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_id in sorted({row["model_id"] for row in summaries}):
        single = next(
            (row for row in summaries if row["model_id"] == model_id and row["prompt_mode"] == "single_line"),
            None,
        )
        if not single:
            continue
        for candidate in summaries:
            if candidate["model_id"] != model_id or candidate["prompt_mode"] == "single_line":
                continue
            rows.append(
                {
                    "model_id": model_id,
                    "candidate_prompt_mode": candidate["prompt_mode"],
                    "guarded_accuracy_delta": candidate["guarded_accuracy"] - single["guarded_accuracy"],
                    "guarded_macro_f1_delta": candidate["guarded_macro_f1"] - single["guarded_macro_f1"],
                    "guarded_structural_recall_delta": candidate["guarded_structural_recall"]
                    - single["guarded_structural_recall"],
                    "model_false_structural_delta": candidate["model_false_structural_on_irrelevant_rate"]
                    - single["model_false_structural_on_irrelevant_rate"],
                    "avg_latency_delta_sec": candidate["avg_latency_sec"] - single["avg_latency_sec"],
                    "recovered_structural_ids": sorted(
                        set(single["failed_structural_ids"]) - set(candidate["failed_structural_ids"])
                    ),
                    "new_failed_structural_ids": sorted(
                        set(candidate["failed_structural_ids"]) - set(single["failed_structural_ids"])
                    ),
                }
            )
    return rows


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
        "## Distilled Parser-Feature Structure Labeling",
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
            "## Single-Line Delta",
            "",
            "| Model | Candidate prompt | Guarded acc delta | Guarded macro F1 delta | Structural recall delta | False structural delta | Avg sec delta | Recovered structural | New structural failures |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in experiment["comparisons"]:
        lines.append(
            "| {model_id} | {candidate_prompt_mode} | {guarded_accuracy_delta:.3f} | "
            "{guarded_macro_f1_delta:.3f} | {guarded_structural_recall_delta:.3f} | "
            "{model_false_structural_delta:.3f} | {avg_latency_delta_sec:.2f} | "
            "{recovered_structural_ids} | {new_failed_structural_ids} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This keeps the v60/v61 balanced silver-label setup and tests whether compact parser features repair the raw-context failure.",
            "- A successful feature-hint prompt should improve guarded structural recall over both single-line and raw-context prompts while keeping guarded false structural labels at zero.",
            "- If feature hints work, the system lesson is that automatic PDF structure should be distilled into validated signals before a small model sees it.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test distilled parser features for local model structure labeling."
    )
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
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v62_distilled_parser_features")
    parser.add_argument("--experiment-id", default="linear_axiom_v62_distilled_parser_features")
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
        summaries.extend(summarize_predictions(prediction_rows, load_info, args.prompt_modes))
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
