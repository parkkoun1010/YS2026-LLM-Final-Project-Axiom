from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from axiom.io import read_jsonl


@dataclass
class SearchResult:
    rank: int
    score: float
    chunk_id: str
    title: str
    page: int
    text: str


class TfidfRetriever:
    def __init__(self, chunks: list[dict[str, object]]) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=50000,
            stop_words="english",
        )
        self.matrix = self.vectorizer.fit_transform(str(row["text"]) for row in chunks)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        query_vec = self.vectorizer.transform([query])
        scores = (self.matrix @ query_vec.T).toarray().ravel()
        if len(scores) == 0:
            return []
        indices = np.argsort(scores)[::-1][:top_k]
        results: list[SearchResult] = []
        for rank, index in enumerate(indices, start=1):
            row = self.chunks[int(index)]
            results.append(
                SearchResult(
                    rank=rank,
                    score=float(scores[int(index)]),
                    chunk_id=str(row["chunk_id"]),
                    title=str(row["title"]),
                    page=int(row["page"]),
                    text=str(row["text"]),
                )
            )
        return results


def load_retriever(chunks_path: str | Path) -> TfidfRetriever:
    return TfidfRetriever(read_jsonl(chunks_path))


def keyword_hit(results: list[SearchResult], keywords: list[str]) -> bool:
    if not keywords:
        return True
    haystack = "\n".join(result.text for result in results).lower()
    return any(keyword.lower() in haystack for keyword in keywords)


def evaluate_retrieval(retriever: TfidfRetriever, eval_set_path: str | Path, top_k: int) -> dict[str, object]:
    rows = read_jsonl(eval_set_path)
    scored_rows = []
    hits = 0

    for row in rows:
        if row.get("task") not in {"qa", "grading"}:
            continue
        query = str(row["question"])
        if row.get("rubric"):
            query = f"{query}\nRubric: {row['rubric']}"
        if row.get("student_answer"):
            query = f"{query}\nStudent answer: {row['student_answer']}"
        results = retriever.search(query, top_k=top_k)
        hit = keyword_hit(results, list(row.get("expected_keywords", [])))
        hits += int(hit)
        scored_rows.append(
            {
                "id": row["id"],
                "task": row["task"],
                "hit": hit,
                "top_chunk": results[0].chunk_id if results else None,
                "top_title": results[0].title if results else None,
                "top_page": results[0].page if results else None,
                "top_score": results[0].score if results else None,
            }
        )

    total = len(scored_rows)
    hit_rate = hits / total if total else 0.0
    return {"total": total, "hits": hits, "hit_rate": hit_rate, "rows": scored_rows}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TF-IDF retrieval for AXIOM chunks.")
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--query")
    parser.add_argument("--eval-set")
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    retriever = load_retriever(args.chunks)

    if args.query:
        for result in retriever.search(args.query, top_k=args.top_k):
            snippet = result.text[:500].replace("\n", " ")
            print(f"[{result.rank}] {result.chunk_id} score={result.score:.4f} {result.title} p.{result.page}")
            print(snippet)
            print()

    if args.eval_set:
        summary = evaluate_retrieval(retriever, args.eval_set, top_k=args.top_k)
        print(f"retrieval_hit_rate={summary['hit_rate']:.3f} hits={summary['hits']}/{summary['total']}")
        for row in summary["rows"]:
            status = "HIT" if row["hit"] else "MISS"
            print(
                f"{status}\t{row['id']}\t{row['top_chunk']}\t"
                f"{row['top_title']} p.{row['top_page']}\t{row['top_score']:.4f}"
            )


if __name__ == "__main__":
    main()
