from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl, write_jsonl
from axiom.retrieval_experiment import first_matching_rank
from axiom.routed_retrieval_experiment import result_row_key


DEFAULT_ROW_IDS = (
    "la_hybrid_001",
    "la_hybrid_003",
    "la_hybrid_006",
    "la_hybrid_010",
    "la_hybrid_012",
    "la_hybrid_013",
)


CONDITIONS = {
    "no_retrieval": {"run_dir": None, "strategy": None},
    "v4_hybrid": {
        "run_dir": "axiom/runs/linear_axiom_v4_source_routed_hybrid",
        "strategy": "source_routed_hybrid_exact_metadata",
    },
    "v5_reranked": {
        "run_dir": "axiom/runs/linear_axiom_v5_hybrid_reranked",
        "strategy": "source_routed_hybrid_cross_encoder_reranked",
    },
}


def load_eval_rows(path: Path, row_ids: tuple[str, ...]) -> list[dict[str, Any]]:
    wanted = set(row_ids)
    rows = [row for row in read_jsonl(path) if row.get("id") in wanted]
    rows_by_id = {str(row["id"]): row for row in rows}
    missing = [row_id for row_id in row_ids if row_id not in rows_by_id]
    if missing:
        raise ValueError(f"Missing eval rows: {missing}")
    return [rows_by_id[row_id] for row_id in row_ids]


def load_run_rows(run_dir: Path, strategy: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(run_dir / "rows.jsonl"):
        if row.get("strategy") == strategy:
            rows[str(row["id"])] = row
    return rows


def chunk_lookup(processed_root: Path, strategy: str) -> dict[tuple[Any, ...], dict[str, Any]]:
    chunks = read_jsonl(processed_root / f"linear_algebra_{strategy}_v0" / "chunks.jsonl")
    lookup: dict[tuple[Any, ...], dict[str, Any]] = {}
    for chunk in chunks:
        row = {
            "chunk_id": str(chunk["chunk_id"]),
            "page": int(chunk.get("page", 0)),
            "section_label": chunk.get("section_label"),
            "exercise_label": chunk.get("exercise_label"),
            "text_words": len(str(chunk.get("text", "")).split()),
        }
        lookup[result_row_key(row)] = chunk
    return lookup


def build_evidence(
    *,
    processed_root: Path,
    run_row: dict[str, Any] | None,
    top_k: int,
    max_chars_per_evidence: int,
) -> list[dict[str, Any]]:
    if run_row is None:
        return []
    strategy = str(run_row["routed_strategy"])
    lookup = chunk_lookup(processed_root, strategy)
    evidence: list[dict[str, Any]] = []
    for index, result in enumerate(run_row.get("results", [])[:top_k], start=1):
        chunk = lookup.get(result_row_key(result), {})
        text = " ".join(str(chunk.get("text", "")).split())
        if len(text) > max_chars_per_evidence:
            text = text[:max_chars_per_evidence].rstrip() + "..."
        evidence.append(
            {
                "evidence_id": f"E{index}",
                "chunk_id": result.get("chunk_id"),
                "source_role": result.get("source_role"),
                "section_label": result.get("section_label"),
                "section_title": result.get("section_title"),
                "exercise_label": result.get("exercise_label"),
                "page": result.get("page"),
                "score": result.get("score"),
                "text": text,
            }
        )
    return evidence


def format_evidence(evidence: list[dict[str, Any]]) -> str:
    if not evidence:
        return "No evidence was retrieved."
    entries = []
    for item in evidence:
        meta = [
            f"Evidence ID: {item['evidence_id']}",
            f"Chunk ID: {item.get('chunk_id')}",
            f"Role: {item.get('source_role')}",
            f"Section: {item.get('section_label')} {item.get('section_title') or ''}".strip(),
        ]
        if item.get("exercise_label") is not None:
            meta.append(f"Exercise: {item.get('exercise_label')}")
        meta.append(f"Page: {item.get('page')}")
        meta.append(f"Text: {item.get('text')}")
        entries.append("\n".join(meta))
    return "\n\n".join(entries)


def build_messages(row: dict[str, Any], evidence: list[dict[str, Any]]) -> list[dict[str, str]]:
    system = (
        "You are LinearAXIOM, a careful linear algebra tutor. "
        "Use only the provided evidence. Cite evidence ids exactly in square brackets, for example [E1]. "
        "If the evidence is missing or insufficient, say so explicitly and write `Citations: none`."
    )
    user = (
        "Question:\n"
        f"{row['question']}\n\n"
        "Evidence:\n"
        f"{format_evidence(evidence)}\n\n"
        "Answer requirements:\n"
        "- Answer in English.\n"
        "- Keep the answer concise but complete.\n"
        "- Use bracket citations like [E1] or [E2] after claims supported by evidence.\n"
        "- End with a final line exactly like `Citations: [E1], [E2]` or `Citations: none`.\n"
        "- Do not cite chunk ids, section labels, or exercise labels unless they appear as evidence ids.\n"
        "- If no evidence is provided, state that the answer cannot be grounded in the retrieved material.\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def render_messages(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(f"{message['role'].upper()}:\n{message['content']}" for message in messages)


def load_generator(model_id: str, dtype: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype_map[dtype],
        device_map="auto",
    )
    return tokenizer, model


def generate_answer(
    *,
    tokenizer: Any,
    model: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
) -> str:
    import torch

    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = render_messages(messages)

    inputs = tokenizer(prompt, return_tensors="pt")
    first_device = next(model.parameters()).device
    inputs = {key: value.to(first_device) for key, value in inputs.items()}
    do_sample = temperature > 0
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = temperature
    else:
        model.generation_config.temperature = 1.0
        model.generation_config.top_p = 1.0
        model.generation_config.top_k = 50
    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_kwargs)
    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def cited_evidence_ids(answer: str) -> list[str]:
    return sorted(set(re.findall(r"\bE\d+\b", answer)))


def lower_contains(text: str, needle: str) -> bool:
    return needle.lower() in text.lower()


def section_matches(actual: Any, expected: str) -> bool:
    actual_text = str(actual)
    return actual_text == expected or actual_text.startswith(expected + ".")


def evaluate_answer(
    *,
    answer: str,
    row: dict[str, Any],
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    cited_ids = cited_evidence_ids(answer)
    evidence_by_id = {str(item["evidence_id"]): item for item in evidence}
    valid_cited_ids = [item for item in cited_ids if item in evidence_by_id]
    expected_keywords = list(row.get("expected_keywords", []))
    expected_sections = [str(item) for item in row.get("expected_section_labels", [])]
    expected_exercises = [str(item) for item in row.get("expected_exercise_labels", [])]

    keyword_recall = (
        sum(1 for keyword in expected_keywords if lower_contains(answer, keyword)) / len(expected_keywords)
        if expected_keywords
        else 1.0
    )
    cited_rows = [evidence_by_id[item] for item in valid_cited_ids]
    source_roles = list(row.get("expected_source_roles", []))
    source_role_rank = first_matching_rank(cited_rows, "source_role", [str(item) for item in source_roles])

    cited_expected_section = False
    if expected_sections:
        for item in cited_rows:
            actual = item.get("section_label")
            if actual is not None and any(section_matches(actual, expected) for expected in expected_sections):
                cited_expected_section = True
                break

    cited_expected_exercise = False
    if expected_exercises:
        for item in cited_rows:
            if str(item.get("exercise_label")) in expected_exercises:
                cited_expected_exercise = True
                break

    insufficient = "insufficient" in answer.lower() or "no evidence" in answer.lower() or "cannot be grounded" in answer.lower()
    return {
        "cited_ids": cited_ids,
        "valid_cited_ids": valid_cited_ids,
        "citation_coverage": 1.0 if cited_ids else 0.0,
        "valid_citation_rate": len(valid_cited_ids) / len(cited_ids) if cited_ids else 0.0,
        "keyword_recall": keyword_recall,
        "source_role_rr": 0.0 if source_role_rank is None else 1.0 / source_role_rank,
        "cited_expected_section": cited_expected_section,
        "cited_expected_exercise": cited_expected_exercise,
        "insufficient_answer": insufficient,
    }


def run_condition(
    *,
    condition_name: str,
    condition: dict[str, Any],
    eval_rows: list[dict[str, Any]],
    processed_root: Path,
    runs_root: Path,
    top_k: int,
    max_chars_per_evidence: int,
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> list[dict[str, Any]]:
    run_rows = {}
    if condition["run_dir"]:
        run_rows = load_run_rows(runs_root / Path(condition["run_dir"]).name, str(condition["strategy"]))

    outputs: list[dict[str, Any]] = []
    for row in eval_rows:
        run_row = run_rows.get(str(row["id"]))
        evidence = build_evidence(
            processed_root=processed_root,
            run_row=run_row,
            top_k=top_k,
            max_chars_per_evidence=max_chars_per_evidence,
        )
        messages = build_messages(row, evidence)
        answer = generate_answer(
            tokenizer=tokenizer,
            model=model,
            messages=messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        metrics = evaluate_answer(answer=answer, row=row, evidence=evidence)
        outputs.append(
            {
                "condition": condition_name,
                "id": row["id"],
                "intent": row.get("intent"),
                "question": row["question"],
                "evidence": evidence,
                "answer": answer,
                **metrics,
            }
        )
    return outputs


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key: str) -> float:
        return statistics.mean(float(row[key]) for row in rows) if rows else 0.0

    exercise_rows = [row for row in rows if row["intent"] == "exercise_solution"]
    return {
        "condition": rows[0]["condition"] if rows else "unknown",
        "row_count": len(rows),
        "citation_coverage": mean("citation_coverage"),
        "valid_citation_rate": mean("valid_citation_rate"),
        "keyword_recall": mean("keyword_recall"),
        "source_role_mrr_from_citations": mean("source_role_rr"),
        "cited_expected_section_rate": mean("cited_expected_section"),
        "exercise_row_count": len(exercise_rows),
        "cited_expected_exercise_rate": statistics.mean(float(row["cited_expected_exercise"]) for row in exercise_rows)
        if exercise_rows
        else 0.0,
        "insufficient_answer_rate": mean("insufficient_answer"),
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Runner: `{experiment['runner']}`",
        "",
        "## Summary",
        "",
        "| Condition | Rows | Citation coverage | Valid citation rate | Keyword recall | Citation source-role MRR | Cited section rate | Cited exercise rate | Insufficient rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {condition} | {row_count} | {citation_coverage:.3f} | {valid_citation_rate:.3f} | "
            "{keyword_recall:.3f} | {source_role_mrr_from_citations:.3f} | {cited_expected_section_rate:.3f} | "
            "{cited_expected_exercise_rate:.3f} | {insufficient_answer_rate:.3f} |".format(**summary)
        )

    lines.extend(["", "## Answers", ""])
    for row in experiment["rows"]:
        first_line = " ".join(row["answer"].split())[:240]
        lines.append(
            f"- `{row['condition']}` `{row['id']}` citations={row['cited_ids']} "
            f"valid={row['valid_cited_ids']} answer={first_line}"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run citation-grounded generation for LinearAXIOM.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--runs-root", default="axiom/runs")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v6_citation_grounded_generation")
    parser.add_argument("--experiment-id", default="linear_axiom_v6_citation_grounded_generation")
    parser.add_argument("--row-ids", nargs="+", default=list(DEFAULT_ROW_IDS))
    parser.add_argument("--conditions", nargs="+", default=["no_retrieval", "v4_hybrid", "v5_reranked"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-chars-per-evidence", type=int, default=1400)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    row_ids = tuple(str(item) for item in args.row_ids)
    eval_rows = load_eval_rows(Path(args.eval_set), row_ids)
    tokenizer, model = load_generator(args.model_id, args.dtype)

    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for condition_name in args.conditions:
        if condition_name not in CONDITIONS:
            raise ValueError(f"Unknown condition: {condition_name}")
        condition_rows = run_condition(
            condition_name=condition_name,
            condition=CONDITIONS[condition_name],
            eval_rows=eval_rows,
            processed_root=Path(args.processed_root),
            runs_root=Path(args.runs_root),
            top_k=args.top_k,
            max_chars_per_evidence=args.max_chars_per_evidence,
            tokenizer=tokenizer,
            model=model,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        rows.extend(condition_rows)
        summaries.append(summarize(condition_rows))

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "row_ids": list(row_ids),
        "conditions": args.conditions,
        "top_k": args.top_k,
        "model_id": args.model_id,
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
