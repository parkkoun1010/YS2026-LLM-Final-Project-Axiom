from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from axiom.automatic_layout_structure_benchmark_experiment import extract_lines
from axiom.io import write_jsonl
from axiom.linear_structuring import DEFAULT_SOLUTIONS, DEFAULT_TEXTBOOK, filter_body_pages
from axiom.real_parser_adapter_benchmark_experiment import EXTRACTORS


DEFAULT_MODELS = ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct")
DEFAULT_LABELS = ("heading", "exercise", "theorem", "example", "proof", "formula", "irrelevant")
STRUCTURAL_LABELS = tuple(label for label in DEFAULT_LABELS if label != "irrelevant")
STRONG_FORMULA_RE = re.compile(
    r"[=^{}]|[⟨⟩∈⊂⊆×→λΛαβγσΣ∗⊥]|det\(|span\{|A\^T|R\^T|XDX|x_\d|u_\d|v_\d",
    re.IGNORECASE,
)


def compact_text(text: str, max_chars: int) -> str:
    return re.sub(r"\s+", " ", text).strip()[:max_chars]


def silver_label(line: dict[str, Any]) -> str:
    text = str(line.get("text", "")).strip()
    lower = text.lower()
    if line.get("section_label"):
        return "heading"
    if line.get("exercise_label") and line.get("role") == "solution_manual":
        return "exercise"
    if re.match(r"^(theorem|lemma|corollary|proposition)\b", lower):
        return "theorem"
    if re.match(r"^(example|example\s+\d+)\b", lower):
        return "example"
    if re.match(r"^(proof\b|proof\.|proof:|solution\.|solution:)\b", lower):
        return "proof"
    if STRONG_FORMULA_RE.search(text):
        return "formula"
    return "irrelevant"


def validator_supports(label: str, line: dict[str, Any]) -> bool:
    if label not in DEFAULT_LABELS:
        return False
    if label == "irrelevant":
        return silver_label(line) == "irrelevant"
    return silver_label(line) == label


def select_evenly(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if count <= 0 or not rows:
        return []
    if len(rows) <= count:
        return rows
    if count == 1:
        return [rows[len(rows) // 2]]
    step = (len(rows) - 1) / (count - 1)
    return [rows[round(index * step)] for index in range(count)]


def line_is_sampleable(line: dict[str, Any]) -> bool:
    text = compact_text(str(line.get("text", "")), 260)
    if len(text) < 4:
        return False
    if text.lower() in {"contents", "index", "chapter"}:
        return False
    return True


def build_samples(
    *,
    textbook: Path,
    solutions: Path,
    adapters: list[str],
    mode: str,
    max_samples_per_label: int,
    max_chars: int,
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
        buckets: dict[str, list[dict[str, Any]]] = {label: [] for label in DEFAULT_LABELS}
        seen_texts: set[tuple[str, str]] = set()
        for line in lines:
            if not line_is_sampleable(line):
                continue
            label = silver_label(line)
            text = compact_text(str(line.get("text", "")), max_chars)
            key = (label, text.lower())
            if key in seen_texts:
                continue
            seen_texts.add(key)
            buckets[label].append(line)
        for label in DEFAULT_LABELS:
            for index, line in enumerate(select_evenly(buckets[label], max_samples_per_label), start=1):
                samples.append(
                    {
                        "row_type": "sample",
                        "sample_id": f"{adapter}_{label}_{index:02d}",
                        "adapter": adapter,
                        "mode": mode,
                        "silver_label": label,
                        "role": line.get("role"),
                        "page": line.get("page"),
                        "line_index": line.get("line_index"),
                        "section_label": line.get("section_label"),
                        "exercise_label": line.get("exercise_label"),
                        "is_formula_line": bool(line.get("is_formula_line")),
                        "is_table_like": bool(line.get("is_table_like")),
                        "text": compact_text(str(line.get("text", "")), max_chars),
                    }
                )
    return samples, failures


def build_prompt(row: dict[str, Any]) -> list[dict[str, str]]:
    labels = ", ".join(DEFAULT_LABELS)
    system = (
        "You label one parsed line from a linear algebra textbook or solution manual. "
        f"Choose exactly one label from: {labels}. "
        "heading means a section title like 4.6 Diagonalization. "
        "exercise means a solution-manual exercise item. "
        "theorem/example/proof are semantic block starts. "
        "formula means mathematical notation or equations. "
        "irrelevant means ordinary prose, page text, or unclear material. "
        "Return only JSON like {\"label\":\"formula\"}."
    )
    user = (
        f"Source role: {row['role']}\n"
        f"Page: {row['page']}\n"
        f"Line: {row['text']}\n"
        "JSON:"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def render_messages(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(f"{message['role'].upper()}:\n{message['content']}" for message in messages)


def parse_label(output: str) -> str:
    try:
        parsed = json.loads(output)
        if isinstance(parsed, dict):
            candidate = str(parsed.get("label", "")).strip().lower()
            if candidate in DEFAULT_LABELS:
                return candidate
        if isinstance(parsed, str) and parsed.strip().lower() in DEFAULT_LABELS:
            return parsed.strip().lower()
    except json.JSONDecodeError:
        pass
    lower = output.lower()
    for label in DEFAULT_LABELS:
        if re.search(r"(?<![a-z])" + re.escape(label) + r"(?![a-z])", lower):
            return label
    return "parse_error"


class LocalStructureLabeler:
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

    def classify(self, row: dict[str, Any]) -> tuple[str, str, float]:
        import torch

        messages = build_prompt(row)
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


def evaluate_model(
    *,
    model_id: str,
    samples: list[dict[str, Any]],
    dtype: str,
    max_new_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    labeler = LocalStructureLabeler(model_id, dtype, max_new_tokens)
    rows: list[dict[str, Any]] = []
    for sample in samples:
        prediction, raw, latency = labeler.classify(sample)
        guarded_prediction = prediction if validator_supports(prediction, sample) else "irrelevant"
        silver = str(sample["silver_label"])
        rows.append(
            {
                **sample,
                "row_type": "prediction",
                "model_id": model_id,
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


def summarize_predictions(rows: list[dict[str, Any]], load_info: dict[str, Any]) -> dict[str, Any]:
    structural = [row for row in rows if row["silver_label"] in STRUCTURAL_LABELS]
    irrelevant = [row for row in rows if row["silver_label"] == "irrelevant"]
    latencies = [float(row["latency_sec"]) for row in rows]
    return {
        "model_id": load_info["model_id"],
        "sample_count": len(rows),
        "model_load_sec": load_info["model_load_sec"],
        "model_accuracy": rate(rows, "model_correct"),
        "guarded_accuracy": rate(rows, "guarded_correct"),
        "model_macro_f1": macro_f1(rows, "model_label"),
        "guarded_macro_f1": macro_f1(rows, "guarded_label"),
        "model_structural_recall": rate([row for row in structural], "model_correct"),
        "guarded_structural_recall": rate([row for row in structural], "guarded_correct"),
        "model_false_structural_on_irrelevant_rate": rate(
            irrelevant, "model_false_structural_on_irrelevant"
        ),
        "guarded_false_structural_on_irrelevant_rate": rate(
            irrelevant, "guarded_false_structural_on_irrelevant"
        ),
        "guard_rejection_rate": rate(rows, "guard_rejected"),
        "avg_latency_sec": statistics.mean(latencies) if latencies else 0.0,
        "p95_latency_sec": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else 0.0,
        "prediction_counts": dict(Counter(row["model_label"] for row in rows)),
        "guarded_prediction_counts": dict(Counter(row["guarded_label"] for row in rows)),
        "failed_structural_ids": [
            str(row["sample_id"]) for row in structural if not row["guarded_correct"]
        ],
        "false_structural_irrelevant_ids": [
            str(row["sample_id"]) for row in irrelevant if row["model_false_structural_on_irrelevant"]
        ],
    }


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
        f"- Labels: `{', '.join(DEFAULT_LABELS)}`",
        f"- Sample count: `{experiment['sample_summary']['sample_count']}`",
        "",
        "## Silver Sample Distribution",
        "",
        "| Group | Counts |",
        "| --- | --- |",
        f"| Labels | `{experiment['sample_summary']['label_counts']}` |",
        f"| Adapters | `{experiment['sample_summary']['adapter_counts']}` |",
        "",
        "## Model Structure Labeling",
        "",
        "| Model | Samples | Load sec | Model acc | Guarded acc | Model macro F1 | Guarded macro F1 | Structural recall | False structural on irrelevant | Guarded false structural | Guard reject | Avg sec |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in experiment["summaries"]:
        lines.append(
            "| {model_id} | {sample_count} | {model_load_sec:.2f} | {model_accuracy:.3f} | "
            "{guarded_accuracy:.3f} | {model_macro_f1:.3f} | {guarded_macro_f1:.3f} | "
            "{model_structural_recall:.3f} | {model_false_structural_on_irrelevant_rate:.3f} | "
            "{guarded_false_structural_on_irrelevant_rate:.3f} | {guard_rejection_rate:.3f} | "
            "{avg_latency_sec:.2f} |".format(**row)
        )
    lines.extend(["", "## Interpretation", ""])
    lines.extend(
        [
            "- The labels are parser/rule-derived silver labels, so this is a bounded structure-induction stress test rather than a final human annotation benchmark.",
            "- Model-only labels measure whether a small open-weight model can directly infer parser block structure.",
            "- Guarded labels measure the production pattern: treat model output as a candidate and accept it only when parser/rule evidence supports it.",
            "- If guarded false structural labels drop while structural recall remains imperfect, the next bottleneck is recall-oriented candidate generation, not blind trust in model labels.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate small local models as guarded structure-label proposers.")
    parser.add_argument("--textbook", default=str(DEFAULT_TEXTBOOK))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS))
    parser.add_argument("--adapters", nargs="+", default=["pypdf", "poppler_layout"])
    parser.add_argument("--parser-mode", default="normalized_inline")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-samples-per-label", type=int, default=4)
    parser.add_argument("--max-line-chars", type=int, default=220)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v60_local_model_structure_induction")
    parser.add_argument("--experiment-id", default="linear_axiom_v60_local_model_structure_induction")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    textbook = Path(args.textbook).expanduser()
    solutions = Path(args.solutions).expanduser()
    samples, failures = build_samples(
        textbook=textbook,
        solutions=solutions,
        adapters=args.adapters,
        mode=args.parser_mode,
        max_samples_per_label=args.max_samples_per_label,
        max_chars=args.max_line_chars,
    )
    all_rows: list[dict[str, Any]] = list(samples)
    summaries: list[dict[str, Any]] = []
    for model_id in args.models:
        prediction_rows, load_info = evaluate_model(
            model_id=model_id,
            samples=samples,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
        )
        all_rows.extend(prediction_rows)
        summaries.append(summarize_predictions(prediction_rows, load_info))

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "textbook": str(textbook),
        "solutions": str(solutions),
        "adapters": args.adapters,
        "parser_mode": args.parser_mode,
        "models": args.models,
        "sample_summary": sample_summary(samples),
        "failures": failures,
        "summaries": summaries,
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
