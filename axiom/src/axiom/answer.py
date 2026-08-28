from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from axiom.io import read_jsonl
from axiom.retrieve import SearchResult, load_retriever


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def load_prompt(prompts_path: str | Path, task: str, prompt_id: str | None) -> dict[str, str]:
    with Path(prompts_path).open("r", encoding="utf-8") as handle:
        prompts = json.load(handle)

    candidates = prompts.get(task)
    if not candidates:
        raise ValueError(f"No prompts configured for task={task!r}")

    if prompt_id is None:
        return candidates[0]

    for prompt in candidates:
        if prompt["id"] == prompt_id:
            return prompt
    raise ValueError(f"No prompt with id={prompt_id!r} for task={task!r}")


def load_eval_row(eval_set_path: str | Path, row_id: str) -> dict[str, Any]:
    for row in read_jsonl(eval_set_path):
        if row.get("id") == row_id:
            return row
    raise ValueError(f"No eval row with id={row_id!r}")


def build_query(question: str, rubric: str | None, student_answer: str | None) -> str:
    parts = [question]
    if rubric:
        parts.append(f"Rubric: {rubric}")
    if student_answer:
        parts.append(f"Student answer: {student_answer}")
    return "\n".join(parts)


def format_context(results: list[SearchResult], max_chars_per_chunk: int, context_style: str = "default") -> str:
    formatted = []
    for result in results:
        text = " ".join(result.text.split())
        if len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk].rstrip() + "..."
        if context_style == "citation_id":
            formatted.append(
                f"Chunk {result.rank}\n"
                f"Citation ID: {result.chunk_id}\n"
                f"Title: {result.title}\n"
                f"Page: {result.page}\n"
                f"Retrieval score: {result.score:.4f}\n"
                f"Text: {text}"
            )
        else:
            formatted.append(
                f"[{result.chunk_id}] {result.title} p.{result.page} "
                f"(score={result.score:.4f})\n{text}"
            )
    return "\n\n".join(formatted)


def build_messages(
    *,
    task: str,
    instruction: str,
    question: str,
    context: str,
    rubric: str | None = None,
    student_answer: str | None = None,
) -> list[dict[str, str]]:
    system = (
        "You are AXIOM, a university STEM tutor for exam preparation. "
        "Use only the provided lecture context. If the context is insufficient, "
        "say what is missing. Cite chunk ids for important claims. "
        "Answer in the same language as the user's question."
    )

    user_parts = [
        f"Task: {task}",
        f"Instruction: {instruction}",
        "Lecture context:",
        context,
        f"Question: {question}",
    ]
    if rubric:
        user_parts.append(f"Rubric: {rubric}")
    if student_answer:
        user_parts.append(f"Student answer: {student_answer}")
    user_parts.append("Response:")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def render_messages_for_debug(messages: list[dict[str, str]]) -> str:
    rendered = []
    for message in messages:
        rendered.append(f"## {message['role'].upper()}\n{message['content']}")
    return "\n\n".join(rendered)


def generate_with_hf(
    *,
    model_id: str,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
    dtype: str,
) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[dtype]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="auto",
    )

    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = render_messages_for_debug(messages)

    inputs = tokenizer(prompt, return_tensors="pt")
    first_device = next(model.parameters()).device
    inputs = {key: value.to(first_device) for key, value in inputs.items()}

    do_sample = temperature > 0
    if not do_sample:
        model.generation_config.temperature = 1.0
        model.generation_config.top_p = 1.0
        model.generation_config.top_k = 50

    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generate_kwargs["temperature"] = temperature

    with torch.no_grad():
        output_ids = model.generate(**inputs, **generate_kwargs)

    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG answer generation for AXIOM.")
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--prompts", default="axiom/configs/prompts.json")
    parser.add_argument("--task", choices=["qa", "grading"], default="qa")
    parser.add_argument("--prompt-id")
    parser.add_argument("--question")
    parser.add_argument("--rubric")
    parser.add_argument("--student-answer")
    parser.add_argument("--eval-set")
    parser.add_argument("--eval-row-id")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-chars-per-chunk", type=int, default=1200)
    parser.add_argument("--context-style", choices=["default", "citation_id"], default="default")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Print the assembled prompt without loading a model.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.eval_row_id:
        if not args.eval_set:
            raise ValueError("--eval-set is required with --eval-row-id")
        row = load_eval_row(args.eval_set, args.eval_row_id)
        args.task = str(row.get("task", args.task))
        args.question = str(row["question"])
        args.rubric = row.get("rubric")
        args.student_answer = row.get("student_answer")

    if not args.question:
        raise ValueError("Provide --question or --eval-row-id")

    prompt = load_prompt(args.prompts, args.task, args.prompt_id)
    retriever = load_retriever(args.chunks)
    query = build_query(args.question, args.rubric, args.student_answer)
    results = retriever.search(query, top_k=args.top_k)
    context = format_context(results, args.max_chars_per_chunk, args.context_style)
    messages = build_messages(
        task=args.task,
        instruction=prompt["text"],
        question=args.question,
        context=context,
        rubric=args.rubric,
        student_answer=args.student_answer,
    )

    print(f"model={args.model_id}")
    print(f"prompt_id={prompt['id']}")
    print("retrieved_chunks=" + ",".join(result.chunk_id for result in results))
    print()

    if args.dry_run:
        print(render_messages_for_debug(messages))
        return

    answer = generate_with_hf(
        model_id=args.model_id,
        messages=messages,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        dtype=args.dtype,
    )
    print(answer)


if __name__ == "__main__":
    main()
