from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.hybrid_retrieval_experiment import (
    CONCEPT_ALIASES,
    HybridRoutedRetriever,
    chunk_to_result_row,
    evaluate_hybrid,
    minmax_scores,
)
from axiom.io import read_jsonl, write_jsonl
from axiom.retrieval_experiment import (
    as_result_rows,
    concept_recall,
    first_matching_rank,
    keyword_recall,
    reciprocal_rank,
    words,
)
from axiom.retrieve import SearchResult
from axiom.routed_retrieval_experiment import (
    ROUTES,
    extract_section_exercise,
    rerank_by_explicit_metadata,
    rerank_by_source_role,
    result_row_key,
    section_matches,
)


GRAPH_QUERY_ALIASES: dict[str, tuple[str, ...]] = {
    **CONCEPT_ALIASES,
    "characteristic polynomial": (
        "characteristic polynomial",
        "polynomial equation",
        "finding roots",
    ),
    "determinant": (
        "determinant",
        "det",
        "scalar test",
        "changes sign",
        "columns are swapped",
        "linearly dependent",
    ),
    "diagonalization": (
        "diagonalization",
        "diagonalizable",
        "change of basis",
        "diagonal matrix",
        "matrix and its inverse",
        "rewritten",
    ),
    "injective": ("injective", "one-to-one", "one to one"),
    "invertible": ("invertible", "inverse", "nonsingular", "full rank"),
    "projection": ("projection", "best approximation", "closest vector"),
    "spectral theorem": (
        "spectral theorem",
        "real symmetric matrix",
        "symmetric matrix",
        "orthonormal eigenvector",
        "orthonormal eigenvectors",
    ),
    "surjective": ("surjective", "onto"),
}


def normalize_text(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9+-]+", " ", text.lower()).split())


def alias_present(text: str, alias: str) -> bool:
    normalized = normalize_text(text)
    alias_normalized = normalize_text(alias)
    if not alias_normalized:
        return False
    return alias_normalized in normalized


def extract_graph_query_concepts(question: str) -> list[str]:
    concepts: list[str] = []
    for concept, aliases in GRAPH_QUERY_ALIASES.items():
        if any(alias_present(question, alias) for alias in aliases):
            concepts.append(concept)
    selected = set(concepts)
    if "diagonalization" in selected:
        selected.difference_update({"basis", "invertible", "change of basis"})
    if "spectral theorem" in selected:
        selected.difference_update({"basis", "eigenvalue", "eigenvector", "orthogonal", "orthonormal"})
    if "characteristic polynomial" in selected:
        selected.discard("eigenvalue")
    return sorted(selected)


def load_concept_neighbors(relations_path: Path) -> dict[str, Counter[str]]:
    graph: dict[str, Counter[str]] = defaultdict(Counter)
    if not relations_path.exists():
        return graph
    for relation in read_jsonl(relations_path):
        if relation.get("relation_type") != "concept_cooccurs":
            continue
        left = str(relation.get("source_id", "")).removeprefix("concept:")
        right = str(relation.get("target_id", "")).removeprefix("concept:")
        if not left or not right:
            continue
        weight = float(relation.get("weight", 1.0))
        graph[left][right] += weight
        graph[right][left] += weight
    return graph


def title_bonus(row: dict[str, Any], query_concepts: set[str]) -> float:
    if not query_concepts:
        return 0.0
    title = f"{row.get('section_title', '')} {row.get('title', '')}"
    hits = 0
    for concept in query_concepts:
        aliases = GRAPH_QUERY_ALIASES.get(concept, (concept,))
        if alias_present(title, concept) or any(alias_present(title, alias) for alias in aliases):
            hits += 1
    return hits / len(query_concepts)


class GraphMetadataHybridRetriever(HybridRoutedRetriever):
    def __init__(
        self,
        *,
        processed_root: Path,
        model_name: str,
        device: str | None,
        batch_size: int,
        max_chars: int,
        sparse_weight: float,
        dense_weight: float,
        source_bonus_weight: float,
        concept_bonus_weight: float,
        graph_direct_weight: float,
        graph_neighbor_weight: float,
        graph_title_weight: float,
        max_graph_neighbors: int,
        graph_routing_mode: str,
        graph_confidence_threshold: float,
    ) -> None:
        super().__init__(
            processed_root=processed_root,
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            max_chars=max_chars,
            sparse_weight=sparse_weight,
            dense_weight=dense_weight,
            source_bonus_weight=source_bonus_weight,
            concept_bonus_weight=concept_bonus_weight,
        )
        self.graph_direct_weight = graph_direct_weight
        self.graph_neighbor_weight = graph_neighbor_weight
        self.graph_title_weight = graph_title_weight
        self.max_graph_neighbors = max_graph_neighbors
        self.graph_routing_mode = graph_routing_mode
        self.graph_confidence_threshold = graph_confidence_threshold
        self._neighbors: dict[str, dict[str, Counter[str]]] = {}

    @staticmethod
    def _query_has_explicit_reference(question: str) -> bool:
        section, exercise = extract_section_exercise(question)
        return section is not None and exercise is not None

    @staticmethod
    def _strategy_label(graph_routing_mode: str) -> str:
        if graph_routing_mode == "always":
            return "graph_metadata"
        if graph_routing_mode == "adaptive":
            return "graph_metadata_adaptive"
        return "no_graph_metadata"

    @staticmethod
    def _summary_strategy_name(graph_routing_mode: str, exact_metadata_first: bool) -> str:
        strategy = GraphMetadataHybridRetriever._strategy_label(graph_routing_mode)
        if exact_metadata_first:
            return f"source_routed_hybrid_{strategy}_exact_metadata"
        return f"source_routed_hybrid_{strategy}"

    def load_strategy(self, strategy: str) -> None:
        super().load_strategy(strategy)
        if strategy in self._neighbors:
            return
        relations_path = self.processed_root / f"linear_algebra_{strategy}_v0" / "relations.jsonl"
        self._neighbors[strategy] = load_concept_neighbors(relations_path)

    def graph_neighbors_for(self, strategy: str, query_concepts: set[str]) -> set[str]:
        neighbors = self._neighbors.get(strategy, {})
        expanded: set[str] = set()
        for concept in query_concepts:
            expanded.update(node for node, _ in neighbors.get(concept, Counter()).most_common(self.max_graph_neighbors))
        return expanded - query_concepts

    def _should_enable_graph(self, *, intent: str, question: str, query_concepts: set[str], top_rows: list[dict[str, Any]]) -> bool:
        if self.graph_routing_mode == "none":
            return False
        if self.graph_routing_mode == "always":
            return True

        # Adaptive mode: apply graph bonus only when concept-source confidence is weak.
        if not query_concepts:
            return False
        if intent not in {"conceptual", "definition", "theorem", "broad"}:
            return False
        if self._query_has_explicit_reference(question):
            return False
        if not top_rows:
            return True

        top_row = top_rows[0]
        concept_confident = float(top_row.get("concept_bonus", 0.0)) >= self.graph_confidence_threshold
        source_confident = True
        if "target_source_role" in top_row and top_row["target_source_role"]:
            source_confident = float(top_row.get("source_bonus", 0.0)) >= self.graph_confidence_threshold
        return not (concept_confident and source_confident)

    def search(
        self,
        *,
        question: str,
        intent: str,
        top_k: int,
        candidate_k: int,
        exact_metadata_first: bool,
    ) -> tuple[str, str | None, list[dict[str, Any]]]:
        route = ROUTES.get(intent, ROUTES["broad"])
        strategy = route["strategy"]
        target_source_role = route["target_source_role"]
        self.load_strategy(strategy)

        sparse_results = self._sparse[strategy].search(question, top_k=candidate_k)
        sparse_rows = [{**row, "retrieval_signal": "sparse"} for row in as_result_rows(sparse_results, self._chunk_by_id[strategy])]
        dense_hits = self._dense[strategy].search(question, top_k=candidate_k)

        rows_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
        sparse_scores: dict[tuple[Any, ...], float] = {}
        dense_scores: dict[tuple[Any, ...], float] = {}

        for sparse_row in sparse_rows:
            key = result_row_key(sparse_row)
            rows_by_key[key] = sparse_row
            sparse_scores[key] = float(sparse_row["score"])

        for dense_rank, (chunk_index, dense_score) in enumerate(dense_hits, start=1):
            chunk = self._chunks[strategy][chunk_index]
            dense_row = chunk_to_result_row(
                chunk=chunk,
                rank=dense_rank,
                score=dense_score,
                retrieval_signal="dense",
            )
            key = result_row_key(dense_row)
            if key in rows_by_key:
                rows_by_key[key]["retrieval_signal"] = "hybrid"
            else:
                rows_by_key[key] = dense_row
            dense_scores[key] = dense_score

        sparse_norm = minmax_scores(sparse_scores)
        dense_norm = minmax_scores(dense_scores)
        query_concepts = set(extract_graph_query_concepts(question))

        base_rows: list[dict[str, Any]] = []
        for key, row in rows_by_key.items():
            source_bonus = 1.0 if target_source_role is not None and row.get("source_role") == target_source_role else 0.0
            row_concepts = {str(item) for item in row.get("concepts", [])}
            concept_bonus = len(query_concepts & row_concepts) / len(query_concepts) if query_concepts else 0.0
            base_score = (
                self.sparse_weight * sparse_norm.get(key, 0.0)
                + self.dense_weight * dense_norm.get(key, 0.0)
                + self.source_bonus_weight * source_bonus
                + self.concept_bonus_weight * concept_bonus
            )
            base_scored = dict(row)
            base_scored["sparse_score"] = sparse_scores.get(key)
            base_scored["dense_score"] = dense_scores.get(key)
            base_scored["source_bonus"] = source_bonus
            base_scored["concept_bonus"] = concept_bonus
            base_scored["score"] = base_score
            base_rows.append(base_scored)

        base_rows.sort(key=lambda row: float(row["score"]), reverse=True)
        query_context_rows = [
            {
                "concept_bonus": row["concept_bonus"],
                "source_bonus": row["source_bonus"],
                "target_source_role": target_source_role,
            }
            for row in base_rows
        ]
        enable_graph = self._should_enable_graph(
            intent=intent,
            question=question,
            query_concepts=query_concepts,
            top_rows=query_context_rows,
        )
        graph_neighbors = self.graph_neighbors_for(strategy, query_concepts)

        scored_rows: list[dict[str, Any]] = []
        for key, row in rows_by_key.items():
            source_bonus = 1.0 if target_source_role is not None and row.get("source_role") == target_source_role else 0.0
            row_concepts = {str(item) for item in row.get("concepts", [])}
            concept_bonus = len(query_concepts & row_concepts) / len(query_concepts) if query_concepts else 0.0
            graph_neighbor_bonus = (
                len(graph_neighbors & row_concepts) / min(len(graph_neighbors), self.max_graph_neighbors)
                if graph_neighbors
                else 0.0
            )
            graph_title_bonus = title_bonus(row, query_concepts)
            effective_graph_direct_weight = self.graph_direct_weight if enable_graph else 0.0
            effective_graph_neighbor_weight = self.graph_neighbor_weight if enable_graph else 0.0
            effective_graph_title_weight = self.graph_title_weight if enable_graph else 0.0

            hybrid_score = (
                self.sparse_weight * sparse_norm.get(key, 0.0)
                + self.dense_weight * dense_norm.get(key, 0.0)
                + self.source_bonus_weight * source_bonus
                + self.concept_bonus_weight * concept_bonus
                + effective_graph_direct_weight * concept_bonus
                + effective_graph_neighbor_weight * graph_neighbor_bonus
                + effective_graph_title_weight * graph_title_bonus
            )
            scored = dict(row)
            scored["sparse_score"] = sparse_scores.get(key)
            scored["dense_score"] = dense_scores.get(key)
            scored["source_bonus"] = source_bonus
            scored["concept_bonus"] = concept_bonus
            scored["graph_query_concepts"] = sorted(query_concepts)
            scored["graph_neighbor_concepts"] = sorted(graph_neighbors)
            scored["graph_neighbor_bonus"] = graph_neighbor_bonus
            scored["graph_title_bonus"] = graph_title_bonus
            scored["graph_enabled"] = enable_graph
            scored["graph_routing_mode"] = self.graph_routing_mode
            scored["score"] = hybrid_score
            scored_rows.append(scored)

        scored_rows.sort(key=lambda row: float(row["score"]), reverse=True)
        for rank, row in enumerate(scored_rows, start=1):
            row["rank"] = rank

        expected_section, expected_exercise = extract_section_exercise(question)
        if exact_metadata_first:
            exact_rows = self.exact_metadata_rows(
                strategy=strategy,
                expected_section=expected_section,
                expected_exercise=expected_exercise,
                target_source_role=target_source_role,
            )
            seen = {result_row_key(row) for row in exact_rows}
            scored_rows = exact_rows + [row for row in scored_rows if result_row_key(row) not in seen]

        if expected_section or expected_exercise:
            scored_rows = rerank_by_explicit_metadata(
                scored_rows,
                expected_section=expected_section,
                expected_exercise=expected_exercise,
                target_source_role=target_source_role,
            )
        else:
            scored_rows = rerank_by_source_role(scored_rows, target_source_role)

        return strategy, target_source_role, scored_rows[:top_k]


def evaluate_graph_metadata(
    *,
    processed_root: Path,
    eval_rows: list[dict[str, Any]],
    top_k: int,
    candidate_k: int,
    exact_metadata_first: bool,
    graph_routing_mode: str,
    graph_confidence_threshold: float,
    model_name: str,
    device: str | None,
    batch_size: int,
    max_chars: int,
    sparse_weight: float,
    dense_weight: float,
    source_bonus_weight: float,
    concept_bonus_weight: float,
    graph_direct_weight: float,
    graph_neighbor_weight: float,
    graph_title_weight: float,
    max_graph_neighbors: int,
) -> dict[str, Any]:
    retriever = GraphMetadataHybridRetriever(
        processed_root=processed_root,
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        max_chars=max_chars,
        sparse_weight=sparse_weight,
        dense_weight=dense_weight,
        source_bonus_weight=source_bonus_weight,
        concept_bonus_weight=concept_bonus_weight,
        graph_direct_weight=graph_direct_weight,
        graph_neighbor_weight=graph_neighbor_weight,
        graph_title_weight=graph_title_weight,
        max_graph_neighbors=max_graph_neighbors,
        graph_routing_mode=graph_routing_mode,
        graph_confidence_threshold=graph_confidence_threshold,
    )
    per_row: list[dict[str, Any]] = []

    for row in eval_rows:
        question = str(row["question"])
        intent = str(row.get("intent") or "broad")
        strategy, target_source_role, result_rows = retriever.search(
            question=question,
            intent=intent,
            top_k=top_k,
            candidate_k=candidate_k,
            exact_metadata_first=exact_metadata_first,
        )
        text_by_key = {
            result_row_key(chunk_to_result_row(chunk=chunk, rank=0, score=0.0, retrieval_signal="lookup")): str(
                chunk.get("text", "")
            )
            for chunk in retriever._chunks[strategy]
        }
        keyword_results = [
            SearchResult(
                rank=int(result["rank"]),
                score=float(result["score"]),
                chunk_id=str(result["chunk_id"]),
                title=str(result["title"]),
                page=int(result["page"]),
                text=text_by_key.get(result_row_key(result), ""),
            )
            for result in result_rows
        ]

        expected_keywords = list(row.get("expected_keywords", []))
        expected_concepts = list(row.get("expected_concepts", []))
        expected_sections = list(row.get("expected_section_labels", []))
        expected_source_roles = list(row.get("expected_source_roles", []))
        expected_exercises = [str(item) for item in row.get("expected_exercise_labels", [])]

        section_rank = first_matching_rank(result_rows, "section_label", expected_sections)
        source_role_rank = first_matching_rank(result_rows, "source_role", expected_source_roles)
        exercise_rank = first_matching_rank(result_rows, "exercise_label", expected_exercises)

        per_row.append(
            {
                "id": row["id"],
                "intent": intent,
                "routed_strategy": strategy,
                "target_source_role": target_source_role,
                "graph_routing_mode": graph_routing_mode,
                "question": question,
                "top_chunk": result_rows[0]["chunk_id"] if result_rows else None,
                "top_source_role": result_rows[0].get("source_role") if result_rows else None,
                "top_section_label": result_rows[0].get("section_label") if result_rows else None,
                "top_score": result_rows[0]["score"] if result_rows else None,
                "top1_keyword_recall": keyword_recall(keyword_results, expected_keywords, top_k=1),
                "topk_keyword_recall": keyword_recall(keyword_results, expected_keywords, top_k=top_k),
                "topk_concept_recall": concept_recall(result_rows, expected_concepts, top_k=top_k),
                "section_rank": section_rank,
                "section_rr": reciprocal_rank(section_rank),
                "source_role_rank": source_role_rank,
                "source_role_rr": reciprocal_rank(source_role_rank),
                "exercise_rank": exercise_rank,
                "exercise_rr": reciprocal_rank(exercise_rank),
                "has_expected_exercise": bool(expected_exercises),
                "results": result_rows,
            }
        )

    exercise_rows = [row for row in per_row if row["has_expected_exercise"]]
    summary = {
        "strategy": GraphMetadataHybridRetriever._summary_strategy_name(graph_routing_mode, exact_metadata_first),
        "chunk_count": sum(len(chunks) for chunks in retriever._chunks.values()),
        "avg_chunk_words": statistics.mean(
            len(words(str(chunk.get("text", "")))) for chunks in retriever._chunks.values() for chunk in chunks
        )
        if retriever._chunks
        else 0,
        "top_k": top_k,
        "row_count": len(per_row),
        "top1_keyword_recall": statistics.mean(row["top1_keyword_recall"] for row in per_row) if per_row else 0,
        "topk_keyword_recall": statistics.mean(row["topk_keyword_recall"] for row in per_row) if per_row else 0,
        "topk_concept_recall": statistics.mean(row["topk_concept_recall"] for row in per_row) if per_row else 0,
        "section_mrr": statistics.mean(row["section_rr"] for row in per_row) if per_row else 0,
        "source_role_mrr": statistics.mean(row["source_role_rr"] for row in per_row) if per_row else 0,
        "exercise_mrr": statistics.mean(row["exercise_rr"] for row in per_row) if per_row else 0,
        "exercise_query_count": len(exercise_rows),
        "exercise_query_mrr": statistics.mean(row["exercise_rr"] for row in exercise_rows) if exercise_rows else 0,
        "exercise_query_top1_rate": statistics.mean(1.0 if row["exercise_rank"] == 1 else 0.0 for row in exercise_rows)
        if exercise_rows
        else 0,
        "top1_textbook_rate": statistics.mean(1.0 if row["top_source_role"] == "textbook" else 0.0 for row in per_row)
        if per_row
        else 0,
        "top1_solution_rate": statistics.mean(1.0 if row["top_source_role"] == "solution_manual" else 0.0 for row in per_row)
        if per_row
        else 0,
        "exact_metadata_first": exact_metadata_first,
        "dense_model": model_name,
        "sparse_weight": sparse_weight,
        "dense_weight": dense_weight,
        "source_bonus_weight": source_bonus_weight,
        "concept_bonus_weight": concept_bonus_weight,
        "graph_direct_weight": graph_direct_weight,
        "graph_neighbor_weight": graph_neighbor_weight,
        "graph_title_weight": graph_title_weight,
        "max_graph_neighbors": max_graph_neighbors,
        "graph_routing_mode": graph_routing_mode,
        "graph_confidence_threshold": graph_confidence_threshold,
    }
    return {"summary": summary, "rows": per_row}


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Eval set: `{experiment['eval_set']}`",
        f"- Top-k: `{experiment['top_k']}`",
        f"- Runner: `{experiment.get('runner', 'unknown')}`",
        "",
        "## Strategy Summary",
        "",
        "| Strategy | Chunks | Avg words | Top1 keyword recall | Top-k keyword recall | Concept recall | Section MRR | Source-role MRR | Exercise MRR | Top1 textbook | Top1 solution |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in experiment["results"]:
        summary = result["summary"]
        lines.append(
            "| {strategy} | {chunk_count} | {avg_chunk_words:.1f} | {top1_keyword_recall:.3f} | "
            "{topk_keyword_recall:.3f} | {topk_concept_recall:.3f} | {section_mrr:.3f} | "
            "{source_role_mrr:.3f} | {exercise_mrr:.3f} | {top1_textbook_rate:.3f} | {top1_solution_rate:.3f} |".format(
                **summary
            )
        )

    lines.extend(["", "## Graph Weights", ""])
    lines.append("| Strategy | Direct | Neighbor | Title | Max neighbors |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for result in experiment["results"]:
        summary = result["summary"]
        lines.append(
            "| {strategy} | {graph_direct_weight:.3f} | {graph_neighbor_weight:.3f} | "
            "{graph_title_weight:.3f} | {max_graph_neighbors} |".format(
                graph_direct_weight=float(summary.get("graph_direct_weight", 0.0)),
                graph_neighbor_weight=float(summary.get("graph_neighbor_weight", 0.0)),
                graph_title_weight=float(summary.get("graph_title_weight", 0.0)),
                max_graph_neighbors=int(summary.get("max_graph_neighbors", 0)),
                strategy=summary["strategy"],
            )
        )

    lines.extend(["", "## Top-1 Retrievals", ""])
    for result in experiment["results"]:
        lines.extend(["", f"### {result['summary']['strategy']}", ""])
        lines.append("| Row | Top chunk | Role | Section | Score |")
        lines.append("| --- | --- | --- | --- | ---: |")
        for row in result["rows"]:
            lines.append(
                f"| {row['id']} | `{row['top_chunk']}` | {row['top_source_role']} | "
                f"{row['top_section_label']} | {row['top_score']:.4f} |"
            )

    lines.extend(["", "## Per-row Deltas", ""])
    if len(experiment["results"]) >= 2:
        baseline = {row["id"]: row for row in experiment["results"][0]["rows"]}
        graph = {row["id"]: row for row in experiment["results"][-1]["rows"]}
        lines.append("| Row | Baseline top section | Graph top section | Baseline section RR | Graph section RR | Baseline top-k keyword | Graph top-k keyword |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: |")
        for row_id in sorted(graph):
            base = baseline.get(row_id, {})
            item = graph[row_id]
            lines.append(
                f"| {row_id} | {base.get('top_section_label')} | {item.get('top_section_label')} | "
                f"{float(base.get('section_rr', 0.0)):.3f} | {float(item.get('section_rr', 0.0)):.3f} | "
                f"{float(base.get('topk_keyword_recall', 0.0)):.3f} | {float(item.get('topk_keyword_recall', 0.0)):.3f} |"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v16 graph-metadata retrieval experiment for LinearAXIOM.")
    parser.add_argument("--processed-root", default="axiom/data/processed")
    parser.add_argument("--eval-set", default="axiom/data/eval_sets/linear_algebra_v15_holdout_retrieval_v0.jsonl")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v16_graph_metadata_retrieval")
    parser.add_argument("--experiment-id", default="linear_axiom_v16_graph_metadata_retrieval")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--runner", default="local")
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-chars", type=int, default=6000)
    parser.add_argument("--sparse-weight", type=float, default=0.45)
    parser.add_argument("--dense-weight", type=float, default=0.45)
    parser.add_argument("--source-bonus-weight", type=float, default=0.08)
    parser.add_argument("--concept-bonus-weight", type=float, default=0.02)
    parser.add_argument("--graph-direct-weight", type=float, default=0.06)
    parser.add_argument("--graph-neighbor-weight", type=float, default=0.04)
    parser.add_argument("--graph-title-weight", type=float, default=0.08)
    parser.add_argument("--max-graph-neighbors", type=int, default=8)
    parser.add_argument(
        "--graph-routing-mode",
        choices=("always", "adaptive", "none"),
        default="always",
        help="Control when graph-based bonuses are applied.",
    )
    parser.add_argument(
        "--graph-confidence-threshold",
        type=float,
        default=1.0,
        help="Adaptive routing threshold for source/concept confidence.",
    )
    parser.add_argument("--exact-metadata-first", dest="exact_metadata_first", action="store_true")
    parser.add_argument("--no-exact-metadata-first", dest="exact_metadata_first", action="store_false")
    parser.set_defaults(exact_metadata_first=True)
    parser.add_argument("--skip-baseline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_root = Path(args.processed_root)
    eval_rows = [row for row in read_jsonl(args.eval_set) if row.get("task") == "qa"]

    results = []
    if not args.skip_baseline:
        results.append(
            evaluate_hybrid(
                processed_root=processed_root,
                eval_rows=eval_rows,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                exact_metadata_first=args.exact_metadata_first,
                model_name=args.model_name,
                device=args.device,
                batch_size=args.batch_size,
                max_chars=args.max_chars,
                sparse_weight=args.sparse_weight,
                dense_weight=args.dense_weight,
                source_bonus_weight=args.source_bonus_weight,
                concept_bonus_weight=args.concept_bonus_weight,
            )
        )
        results.append(
            evaluate_graph_metadata(
                processed_root=processed_root,
                eval_rows=eval_rows,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                exact_metadata_first=args.exact_metadata_first,
                graph_routing_mode=args.graph_routing_mode,
                graph_confidence_threshold=args.graph_confidence_threshold,
                model_name=args.model_name,
                device=args.device,
                batch_size=args.batch_size,
                max_chars=args.max_chars,
            sparse_weight=args.sparse_weight,
            dense_weight=args.dense_weight,
            source_bonus_weight=args.source_bonus_weight,
            concept_bonus_weight=args.concept_bonus_weight,
            graph_direct_weight=args.graph_direct_weight,
            graph_neighbor_weight=args.graph_neighbor_weight,
            graph_title_weight=args.graph_title_weight,
            max_graph_neighbors=args.max_graph_neighbors,
        )
    )

    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "eval_set": args.eval_set,
        "top_k": args.top_k,
        "candidate_k": args.candidate_k,
        "exact_metadata_first": args.exact_metadata_first,
        "dense_model": args.model_name,
        "results": results,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", [{"strategy": result["summary"]["strategy"], **row} for result in results for row in result["rows"]])
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
