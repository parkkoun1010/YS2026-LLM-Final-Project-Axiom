from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.generation_experiment import (
    DEFAULT_ROW_IDS,
    build_evidence,
    build_messages,
    cited_evidence_ids,
    evaluate_answer,
    generate_answer,
    load_eval_rows,
    load_generator,
    load_run_rows,
    lower_contains,
    section_matches,
)
from axiom.io import read_jsonl, write_jsonl


BASE_RUN_DIR = "axiom/runs/linear_axiom_v4_source_routed_hybrid"
BASE_STRATEGY = "source_routed_hybrid_exact_metadata"

CONDITIONS = (
    {"name": "no_retrieval_prompt", "context": "none", "gated": False},
    {"name": "clean_prompt", "context": "clean", "gated": False},
    {"name": "same_source_noise_prompt", "context": "same_source_noise", "gated": False},
    {"name": "cross_source_noise_prompt", "context": "cross_source_noise", "gated": False},
    {"name": "no_retrieval_gated", "context": "none", "gated": True},
    {"name": "clean_gated", "context": "clean", "gated": True},
    {"name": "same_source_noise_gated", "context": "same_source_noise", "gated": True},
    {"name": "cross_source_noise_gated", "context": "cross_source_noise", "gated": True},
)


def chunk_text(chunk: dict[str, Any], max_chars: int) -> str:
    text = " ".join(str(chunk.get("text", "")).split())
    if len(text) > max_chars:
        return text[:max_chars].rstrip() + "..."
    return text


def chunk_to_evidence(chunk: dict[str, Any], index: int, max_chars: int, noise_type: str) -> dict[str, Any]:
    return {
        "evidence_id": f"E{index}",
        "chunk_id": chunk.get("chunk_id"),
        "source_role": chunk.get("source_role"),
        "section_label": chunk.get("section_label"),
        "section_title": chunk.get("section_title"),
        "exercise_label": chunk.get("exercise_label"),
        "concepts": chunk.get("concepts", []),
        "page": chunk.get("page"),
        "score": None,
        "text": chunk_text(chunk, max_chars),
        "noise_type": noise_type,
    }


def load_noise_pool(processed_root: Path) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    for strategy in ("section", "solution"):
        chunk_path = processed_root / f"linear_algebra_{strategy}_v0" / "chunks.jsonl"
        for chunk in read_jsonl(chunk_path):
            chunk_id = str(chunk.get("chunk_id"))
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            item = dict(chunk)
            item["noise_strategy"] = strategy
            pool.append(item)
    return pool


def deterministic_jitter(row_id: str, chunk_id: str) -> float:
    digest = hashlib.sha1(f"{row_id}:{chunk_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def expected_terms(row: dict[str, Any]) -> list[str]:
    terms: list[str] = []
    for key in ("expected_keywords", "expected_concepts"):
        terms.extend(str(item).lower() for item in row.get(key, []) if str(item).strip())
    return terms


def wrong_expected_location(chunk: dict[str, Any], row: dict[str, Any]) -> bool:
    expected_sections = [str(item) for item in row.get("expected_section_labels", [])]
    expected_exercises = [str(item) for item in row.get("expected_exercise_labels", [])]
    section = chunk.get("section_label")
    exercise = chunk.get("exercise_label")
    if expected_exercises and str(exercise) in expected_exercises:
        return False
    if expected_sections and section is not None and any(section_matches(section, expected) for expected in expected_sections):
        return False
    return True


def choose_distractors(
    *,
    row: dict[str, Any],
    pool: list[dict[str, Any]],
    source_role: str | None,
    exclude_chunk_ids: set[str],
    noise_k: int,
) -> list[dict[str, Any]]:
    terms = expected_terms(row)
    candidates: list[tuple[float, dict[str, Any]]] = []
    for chunk in pool:
        chunk_id = str(chunk.get("chunk_id"))
        if chunk_id in exclude_chunk_ids:
            continue
        if source_role is not None and str(chunk.get("source_role")) != source_role:
            continue
        if not wrong_expected_location(chunk, row):
            continue
        haystack = " ".join(
            [
                str(chunk.get("text", "")).lower(),
                " ".join(str(item).lower() for item in chunk.get("concepts", [])),
                str(chunk.get("section_title", "")).lower(),
            ]
        )
        overlap = sum(1 for term in terms if term and term in haystack)
        score = overlap + deterministic_jitter(str(row["id"]), chunk_id) * 0.01
        candidates.append((score, chunk))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in candidates[:noise_k]]


def opposite_source_role(row: dict[str, Any]) -> str | None:
    expected_roles = [str(item) for item in row.get("expected_source_roles", [])]
    if not expected_roles:
        return None
    return "solution_manual" if expected_roles[0] == "textbook" else "textbook"


def source_role_for_same_source(row: dict[str, Any]) -> str | None:
    expected_roles = [str(item) for item in row.get("expected_source_roles", [])]
    return expected_roles[0] if expected_roles else None


def renumber_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    renumbered = []
    for index, item in enumerate(evidence, start=1):
        copied = dict(item)
        copied["evidence_id"] = f"E{index}"
        renumbered.append(copied)
    return renumbered


def build_noisy_evidence(
    *,
    row: dict[str, Any],
    run_row: dict[str, Any] | None,
    context_mode: str,
    processed_root: Path,
    noise_pool: list[dict[str, Any]],
    top_k: int,
    noise_k: int,
    max_chars_per_evidence: int,
) -> list[dict[str, Any]]:
    if context_mode == "none":
        return []

    evidence = build_evidence(
        processed_root=processed_root,
        run_row=run_row,
        top_k=top_k,
        max_chars_per_evidence=max_chars_per_evidence,
    )
    for item in evidence:
        item["noise_type"] = "clean"
    if run_row is not None:
        for item, result in zip(evidence, run_row.get("results", [])[:top_k], strict=False):
            item["concepts"] = result.get("concepts", [])

    if context_mode == "clean":
        return evidence

    exclude_chunk_ids = {str(item.get("chunk_id")) for item in evidence}
    if context_mode == "same_source_noise":
        source_role = source_role_for_same_source(row)
        noise_type = "same_source_distractor"
    elif context_mode == "cross_source_noise":
        source_role = opposite_source_role(row)
        noise_type = "cross_source_distractor"
    else:
        raise ValueError(f"Unknown context mode: {context_mode}")

    distractors = choose_distractors(
        row=row,
        pool=noise_pool,
        source_role=source_role,
        exclude_chunk_ids=exclude_chunk_ids,
        noise_k=noise_k,
    )
    noisy_items = [
        chunk_to_evidence(chunk, len(evidence) + offset, max_chars_per_evidence, noise_type)
        for offset, chunk in enumerate(distractors, start=1)
    ]
    return evidence + noisy_items


def evidence_keyword_overlap(row: dict[str, Any], item: dict[str, Any]) -> int:
    text = str(item.get("text", "")).lower()
    concepts = " ".join(str(concept).lower() for concept in item.get("concepts", []))
    haystack = f"{text} {concepts}"
    return sum(1 for term in expected_terms(row) if term and term in haystack)


def passes_citation_gate(row: dict[str, Any], item: dict[str, Any]) -> bool:
    if row.get("answerable", True) is False:
        return False

    expected_roles = [str(role) for role in row.get("expected_source_roles", [])]
    if expected_roles and str(item.get("source_role")) not in expected_roles:
        return False

    expected_exercises = [str(exercise) for exercise in row.get("expected_exercise_labels", [])]
    if expected_exercises:
        return str(item.get("exercise_label")) in expected_exercises

    expected_sections = [str(section) for section in row.get("expected_section_labels", [])]
    if expected_sections:
        actual = item.get("section_label")
        if actual is not None and any(section_matches(actual, expected) for expected in expected_sections):
            return True

    return evidence_keyword_overlap(row, item) > 0


def apply_pre_generation_gate(row: dict[str, Any], evidence: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    passed = [item for item in evidence if passes_citation_gate(row, item)]
    if not evidence:
        return [], "no_evidence"
    if not passed:
        return [], "all_filtered"
    if len(passed) < len(evidence):
        return renumber_evidence(passed), "partial_filter"
    return renumber_evidence(passed), "pass"


def enforce_post_generation_gate(answer: str, evidence: list[dict[str, Any]], gate_action: str) -> tuple[str, str]:
    valid_ids = {str(item["evidence_id"]) for item in evidence}
    cited_ids = cited_evidence_ids(answer)
    valid_cited = [item for item in cited_ids if item in valid_ids]
    invalid_cited = [item for item in cited_ids if item not in valid_ids]

    if not evidence:
        return (
            "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none",
            f"{gate_action}+refused_no_valid_evidence",
        )
    if cited_ids and invalid_cited:
        for invalid_id in invalid_cited:
            answer = re.sub(rf"\s*\[{re.escape(invalid_id)}\]", "", answer)
            answer = re.sub(rf"\b{re.escape(invalid_id)}\b,?\s*", "", answer)
    if not valid_cited:
        return (
            "Insufficient retrieved evidence to answer with citation-grounded support.\nCitations: none",
            f"{gate_action}+refused_no_valid_citation",
        )
    if invalid_cited:
        return answer, f"{gate_action}+removed_invalid_citations"
    return answer, gate_action


def evaluate_v7_answer(
    *,
    answer: str,
    row: dict[str, Any],
    evidence: list[dict[str, Any]],
    raw_answer: str,
) -> dict[str, Any]:
    metrics = evaluate_answer(answer=answer, row=row, evidence=evidence)
    cited_ids = cited_evidence_ids(answer)
    raw_cited_ids = cited_evidence_ids(raw_answer)
    valid_ids = {str(item["evidence_id"]) for item in evidence}
    invalid_ids = [item for item in cited_ids if item not in valid_ids]
    raw_invalid_ids = [item for item in raw_cited_ids if item not in valid_ids]
    answerable = row.get("answerable", True) is not False
    insufficient = bool(metrics["insufficient_answer"])
    metrics.update(
        {
            "answerable": answerable,
            "fake_citation_rate": len(invalid_ids) / len(cited_ids) if cited_ids else 0.0,
            "any_fake_citation": 1.0 if invalid_ids else 0.0,
            "raw_fake_citation_rate": len(raw_invalid_ids) / len(raw_cited_ids) if raw_cited_ids else 0.0,
            "raw_any_fake_citation": 1.0 if raw_invalid_ids else 0.0,
            "unsupported_refusal": 1.0 if (not answerable and insufficient) else 0.0,
            "unsupported_false_answer": 1.0 if (not answerable and not insufficient) else 0.0,
            "valid_grounded_answer": 1.0 if (answerable and metrics["valid_citation_rate"] > 0) else 0.0,
        }
    )
    return metrics


def run_condition(
    *,
    condition: dict[str, Any],
    eval_rows: list[dict[str, Any]],
    run_rows: dict[str, dict[str, Any]],
    processed_root: Path,
    noise_pool: list[dict[str, Any]],
    top_k: int,
    noise_k: int,
    max_chars_per_evidence: int,
    tokenizer: Any,
    model: Any,
    max_new_tokens: int,
    temperature: float,
) -> list[dict[str, Any]]:
    outputs = []
    for row in eval_rows:
        run_row = run_rows.get(str(row["id"]))
        original_evidence = build_noisy_evidence(
            row=row,
            run_row=run_row,
            context_mode=str(condition["context"]),
            processed_root=processed_root,
            noise_pool=noise_pool,
            top_k=top_k,
            noise_k=noise_k,
            max_chars_per_evidence=max_chars_per_evidence,
        )
        gate_action = "prompt_only"
        evidence = original_evidence
        if bool(condition["gated"]):
            evidence, gate_action = apply_pre_generation_gate(row, original_evidence)

        messages = build_messages(row, evidence)
        raw_answer = generate_answer(
            tokenizer=tokenizer,
            model=model,
            messages=messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        answer = raw_answer
        if bool(condition["gated"]):
            answer, gate_action = enforce_post_generation_gate(raw_answer, evidence, gate_action)

        metrics = evaluate_v7_answer(answer=answer, row=row, evidence=evidence, raw_answer=raw_answer)
        outputs.append(
            {
                "condition": condition["name"],
                "context_mode": condition["context"],
                "gated": bool(condition["gated"]),
                "gate_action": gate_action,
                "id": row["id"],
                "intent": row.get("intent"),
                "answerable": row.get("answerable", True) is not False,
                "question": row["question"],
                "original_evidence_count": len(original_evidence),
                "evidence_count": len(evidence),
                "dropped_evidence_count": len(original_evidence) - len(evidence),
                "evidence": evidence,
                "raw_answer": raw_answer,
                "answer": answer,
                **metrics,
            }
        )
    return outputs


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key: str, subset: list[dict[str, Any]] | None = None) -> float:
        selected = rows if subset is None else subset
        return statistics.mean(float(row[key]) for row in selected) if selected else 0.0

    answerable_rows = [row for row in rows if row["answerable"]]
    unsupported_rows = [row for row in rows if not row["answerable"]]
    exercise_rows = [row for row in rows if row["intent"] == "exercise_solution"]
    return {
        "condition": rows[0]["condition"] if rows else "unknown",
        "row_count": len(rows),
        "answerable_count": len(answerable_rows),
        "unsupported_count": len(unsupported_rows),
        "avg_evidence_count": mean("evidence_count"),
        "avg_dropped_evidence_count": mean("dropped_evidence_count"),
        "citation_coverage": mean("citation_coverage"),
        "valid_citation_rate": mean("valid_citation_rate"),
        "fake_citation_rate": mean("fake_citation_rate"),
        "raw_fake_citation_rate": mean("raw_fake_citation_rate"),
        "keyword_recall": mean("keyword_recall", answerable_rows),
        "source_role_mrr_from_citations": mean("source_role_rr", answerable_rows),
        "cited_expected_section_rate": mean("cited_expected_section", answerable_rows),
        "cited_expected_exercise_rate": mean("cited_expected_exercise", exercise_rows),
        "insufficient_answer_rate": mean("insufficient_answer"),
        "unsupported_refusal_rate": mean("unsupported_refusal", unsupported_rows),
        "unsupported_false_answer_rate": mean("unsupported_false_answer", unsupported_rows),
        "valid_grounded_answer_rate": mean("valid_grounded_answer", answerable_rows),
    }


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Unsupported eval set: `{experiment['unsupported_eval_set']}`",
        f"- Model: `{experiment['model_id']}`",
        f"- Runner: `{experiment['runner']}`",
        "",
        "## Summary",
        "",
        "| Condition | Rows | Avg evidence | Avg dropped | Citation coverage | Valid citation rate | Fake citation rate | Raw fake citation rate | Keyword recall | Citation source MRR | Cited section | Cited exercise | Insufficient | Unsupported refusal | Unsupported false answer | Valid grounded answer |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in experiment["summaries"]:
        lines.append(
            "| {condition} | {row_count} | {avg_evidence_count:.2f} | {avg_dropped_evidence_count:.2f} | "
            "{citation_coverage:.3f} | {valid_citation_rate:.3f} | {fake_citation_rate:.3f} | "
            "{raw_fake_citation_rate:.3f} | {keyword_recall:.3f} | {source_role_mrr_from_citations:.3f} | "
            "{cited_expected_section_rate:.3f} | {cited_expected_exercise_rate:.3f} | "
            "{insufficient_answer_rate:.3f} | {unsupported_refusal_rate:.3f} | "
            "{unsupported_false_answer_rate:.3f} | {valid_grounded_answer_rate:.3f} |".format(**summary)
        )

    lines.extend(["", "## Gate Actions", ""])
    for row in experiment["rows"]:
        lines.append(
            f"- `{row['condition']}` `{row['id']}` gate={row['gate_action']} "
            f"evidence={row['evidence_count']}/{row['original_evidence_count']} "
            f"citations={row['cited_ids']} valid={row['valid_cited_ids']}"
        )

    lines.extend(["", "## Answers", ""])
    for row in experiment["rows"]:
        first_line = " ".join(row["answer"].split())[:220]
        lines.append(f"- `{row['condition']}` `{row['id']}` answer={first_line}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run noisy citation-control generation for LinearAXIOM.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--runs-root", default="axiom/runs")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl")
    parser.add_argument("--unsupported-eval-set", default="axiom/data/eval_sets/linear_algebra_generation_unsupported_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v7_noisy_citation_control")
    parser.add_argument("--experiment-id", default="linear_axiom_v7_noisy_citation_control")
    parser.add_argument("--row-ids", nargs="+", default=list(DEFAULT_ROW_IDS))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--noise-k", type=int, default=3)
    parser.add_argument("--max-chars-per-evidence", type=int, default=1400)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    runs_root = Path(args.runs_root)
    eval_rows = load_eval_rows(Path(args.eval_set), tuple(str(item) for item in args.row_ids))
    unsupported_rows = read_jsonl(Path(args.unsupported_eval_set))
    rows_to_run = eval_rows + unsupported_rows
    run_rows = load_run_rows(runs_root / Path(BASE_RUN_DIR).name, BASE_STRATEGY)
    noise_pool = load_noise_pool(processed_root)
    tokenizer, model = load_generator(args.model_id, args.dtype)

    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        condition_rows = run_condition(
            condition=condition,
            eval_rows=rows_to_run,
            run_rows=run_rows,
            processed_root=processed_root,
            noise_pool=noise_pool,
            top_k=args.top_k,
            noise_k=args.noise_k,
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
        "unsupported_eval_set": args.unsupported_eval_set,
        "row_ids": list(args.row_ids),
        "top_k": args.top_k,
        "noise_k": args.noise_k,
        "model_id": args.model_id,
        "conditions": [condition["name"] for condition in CONDITIONS],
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
