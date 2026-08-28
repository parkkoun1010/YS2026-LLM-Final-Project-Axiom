from __future__ import annotations

import argparse
import itertools
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from axiom.ingest import chunk_page, clean_text, extract_pdf_pages
from axiom.io import write_jsonl


DEFAULT_TEXTBOOK = Path(
    os.environ.get("AXIOM_TEXTBOOK_PATH", "axiom/data/sources/textbook.pdf")
)
DEFAULT_SOLUTIONS = Path(
    os.environ.get("AXIOM_SOLUTIONS_PATH", "axiom/data/sources/solutions.pdf")
)

STRATEGIES = ("page", "fixed", "section", "solution", "graph_section")

SECTION_LABEL_RE = re.compile(r"^\d+(?:\.\d+){1,3}$")
INLINE_SECTION_RE = re.compile(r"^(?P<label>\d+(?:\.\d+){1,3})\s+(?P<title>[A-Za-z][A-Za-z0-9 ,;:'()/-]{2,100})$")
EXERCISE_START_RE = re.compile(r"^(?P<label>\d+)\.\s*(?P<rest>.*)$")
SECTION_PAGE_HEADER_RE = re.compile(
    r"^(?P<label>\d+(?:\.\d+){1,3})\.\s+(?P<title>[A-Z][A-Z0-9 ,;:'()/-]{2,100})\s+\d{1,4}$"
)

CONCEPT_ALIASES: dict[str, tuple[str, ...]] = {
    "basis": ("basis", "bases"),
    "cayley-hamilton theorem": ("cayley-hamilton", "cayley hamilton"),
    "change of basis": ("change of basis", "change-of-basis"),
    "characteristic polynomial": ("characteristic polynomial",),
    "coordinate vector": ("coordinate vector", "coordinate vectors"),
    "diagonalization": ("diagonalization", "diagonalizable"),
    "dimension": ("dimension", "dimensions"),
    "eigenvalue": ("eigenvalue", "eigenvalues"),
    "eigenvector": ("eigenvector", "eigenvectors"),
    "field": ("field", "fields"),
    "gaussian elimination": ("gaussian elimination", "row reduction", "row-reduction"),
    "gram-schmidt": ("gram-schmidt", "gram schmidt"),
    "inner product": ("inner product", "inner-product"),
    "isomorphism": ("isomorphism", "isomorphic"),
    "kernel": ("kernel", "null space", "nullspace"),
    "lagrange basis": ("lagrange basis", "lagrange interpolation"),
    "least squares": ("least squares", "least-squares"),
    "linear combination": ("linear combination", "linear combinations"),
    "linear independence": ("linear independence", "linearly independent", "linearly dependent"),
    "linear operator": ("linear operator", "linear transformation", "linear map"),
    "matrix representation": ("matrix representation", "standard matrix"),
    "minimal polynomial": ("minimal polynomial",),
    "orthogonal": ("orthogonal", "orthogonality"),
    "orthonormal": ("orthonormal",),
    "projection": ("projection", "orthogonal projection"),
    "rank": ("rank",),
    "rank-nullity theorem": ("rank-nullity", "rank nullity"),
    "range": ("range", "image"),
    "singular value decomposition": ("singular value decomposition", "svd"),
    "span": ("span", "spanning set", "spanning sets"),
    "subspace": ("subspace", "subspaces"),
    "vector space": ("vector space", "vector spaces"),
}


def source_role(row: dict[str, object]) -> str:
    title = unicodedata.normalize("NFC", str(row.get("title", ""))).lower()
    source_path = unicodedata.normalize("NFC", str(row.get("source_path", ""))).lower()
    if "솔루션" in title or "solution" in title or "솔루션" in source_path or "solution" in source_path:
        return "solution_manual"
    return "textbook"


def normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def plausible_title(line: str) -> bool:
    if not line or len(line) > 120:
        return False
    lower = line.lower()
    blocked = ("chapter", "contents", "exercises", "definition", "theorem", "example", "proof")
    if lower.startswith(blocked):
        return False
    return bool(re.search(r"[A-Za-z]", line))


def plausible_section_label(label: str) -> bool:
    try:
        chapter = int(label.split(".", 1)[0])
    except ValueError:
        return False
    return 1 <= chapter <= 10


def find_section_heading(text: str) -> tuple[str, str] | None:
    lines = [normalize_line(line) for line in text.splitlines()]
    lines = [line for line in lines if line]

    for line in lines[:80]:
        inline = INLINE_SECTION_RE.match(line)
        if inline and plausible_section_label(inline.group("label")) and plausible_title(inline.group("title")):
            return inline.group("label"), inline.group("title")

    for index, line in enumerate(lines[:80]):
        if SECTION_LABEL_RE.match(line) and plausible_section_label(line):
            for candidate in lines[index + 1 : index + 4]:
                if plausible_title(candidate):
                    return line, candidate
    return None


def find_section_page_header(line: str) -> tuple[str, str] | None:
    header = SECTION_PAGE_HEADER_RE.match(normalize_line(line))
    if not header:
        return None
    label = header.group("label")
    if not plausible_section_label(label):
        return None
    title = header.group("title").strip().title()
    if not plausible_title(title):
        return None
    return label, title


def extract_concepts(text: str) -> list[str]:
    normalized = re.sub(r"[^a-z0-9+-]+", " ", text.lower())
    concepts: list[str] = []
    for concept, aliases in CONCEPT_ALIASES.items():
        for alias in aliases:
            pattern = r"(?<![a-z0-9])" + re.escape(alias.lower()).replace(r"\ ", r"\s+") + r"(?![a-z0-9])"
            if re.search(pattern, normalized):
                concepts.append(concept)
                break
    return sorted(set(concepts))


def with_concepts(chunk: dict[str, object]) -> dict[str, object]:
    chunk["concepts"] = extract_concepts(str(chunk.get("text", "")))
    return chunk


def split_words(text: str, max_words: int, overlap_words: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]

    parts: list[str] = []
    step = max(1, max_words - overlap_words)
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        parts.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return parts


def build_page_chunks(pages: list[dict[str, object]]) -> list[dict[str, object]]:
    chunks: list[dict[str, object]] = []
    for row in pages:
        chunk = {
            "chunk_id": f"{row['doc_id']}:p{row['page']}:page",
            "doc_id": row["doc_id"],
            "source_path": row["source_path"],
            "source_role": source_role(row),
            "structure": "page",
            "title": row["title"],
            "page": row["page"],
            "chunk_index": 0,
            "text": row["text"],
        }
        chunks.append(with_concepts(chunk))
    return chunks


def build_fixed_chunks(pages: list[dict[str, object]], chunk_words: int, overlap_words: int) -> list[dict[str, object]]:
    chunks: list[dict[str, object]] = []
    for row in pages:
        for chunk in chunk_page(row, chunk_words=chunk_words, overlap_words=overlap_words):
            chunk["source_role"] = source_role(row)
            chunk["structure"] = "fixed"
            chunks.append(with_concepts(chunk))
    return chunks


def flush_section(
    chunks: list[dict[str, object]],
    doc_id: str,
    source_path: str,
    title: str,
    source: str,
    section_label: str,
    section_title: str,
    pages: list[int],
    lines: list[str],
    max_words: int,
    overlap_words: int,
) -> None:
    text = clean_text("\n".join(lines))
    if not text:
        return

    for part_index, part in enumerate(split_words(text, max_words=max_words, overlap_words=overlap_words)):
        chunk = {
            "chunk_id": f"{doc_id}:sec:{section_label}:c{part_index}",
            "doc_id": doc_id,
            "source_path": source_path,
            "source_role": source,
            "structure": "section",
            "title": title,
            "page": min(pages) if pages else 0,
            "pages": pages,
            "section_label": section_label,
            "section_title": section_title,
            "chunk_index": part_index,
            "text": part,
        }
        chunks.append(with_concepts(chunk))


def build_section_chunks(
    pages: list[dict[str, object]],
    max_words: int,
    overlap_words: int,
) -> list[dict[str, object]]:
    chunks: list[dict[str, object]] = []
    current_key: tuple[str, str] | None = None
    current_meta: dict[str, object] | None = None
    current_pages: list[int] = []
    current_lines: list[str] = []

    for row in pages:
        heading = find_section_heading(str(row["text"]))
        if heading is not None and current_key is not None:
            assert current_meta is not None
            flush_section(
                chunks,
                doc_id=str(current_meta["doc_id"]),
                source_path=str(current_meta["source_path"]),
                title=str(current_meta["title"]),
                source=str(current_meta["source_role"]),
                section_label=current_key[0],
                section_title=current_key[1],
                pages=current_pages,
                lines=current_lines,
                max_words=max_words,
                overlap_words=overlap_words,
            )
            current_pages = []
            current_lines = []

        if heading is not None:
            current_key = heading
            current_meta = {
                "doc_id": row["doc_id"],
                "source_path": row["source_path"],
                "title": row["title"],
                "source_role": source_role(row),
            }
        elif current_key is None:
            current_key = ("front_matter", "Front matter")
            current_meta = {
                "doc_id": row["doc_id"],
                "source_path": row["source_path"],
                "title": row["title"],
                "source_role": source_role(row),
            }

        current_pages.append(int(row["page"]))
        current_lines.append(str(row["text"]))

    if current_key is not None and current_meta is not None:
        flush_section(
            chunks,
            doc_id=str(current_meta["doc_id"]),
            source_path=str(current_meta["source_path"]),
            title=str(current_meta["title"]),
            source=str(current_meta["source_role"]),
            section_label=current_key[0],
            section_title=current_key[1],
            pages=current_pages,
            lines=current_lines,
            max_words=max_words,
            overlap_words=overlap_words,
        )
    return chunks


def build_solution_exercise_chunks(
    pages: list[dict[str, object]],
    *,
    inline_section_headings: bool = False,
) -> list[dict[str, object]]:
    chunks: list[dict[str, object]] = []
    current_section = ("unknown", "Unknown section")
    current_exercise: str | None = None
    current_meta: dict[str, object] | None = None
    current_pages: list[int] = []
    current_lines: list[str] = []
    exercise_index = 0

    def flush() -> None:
        nonlocal exercise_index, current_exercise, current_lines, current_pages, current_meta
        if current_exercise is None or current_meta is None:
            current_lines = []
            current_pages = []
            return
        text = clean_text("\n".join(current_lines))
        if not text:
            return
        section_label, section_title = current_section
        chunk = {
            "chunk_id": f"{current_meta['doc_id']}:sol:{section_label}:ex{current_exercise}:c0",
            "doc_id": current_meta["doc_id"],
            "source_path": current_meta["source_path"],
            "source_role": "solution_manual",
            "structure": "solution_exercise",
            "title": current_meta["title"],
            "page": min(current_pages) if current_pages else 0,
            "pages": current_pages,
            "section_label": section_label,
            "section_title": section_title,
            "exercise_label": current_exercise,
            "chunk_index": exercise_index,
            "text": f"Section {section_label} {section_title}\nExercise {current_exercise}.\n{text}",
        }
        chunks.append(with_concepts(chunk))
        exercise_index += 1
        current_lines = []
        current_pages = []

    for row in pages:
        current_meta = {
            "doc_id": row["doc_id"],
            "source_path": row["source_path"],
            "title": row["title"],
        }
        lines = [normalize_line(line) for line in str(row["text"]).splitlines()]
        lines = [line for line in lines if line]
        index = 0
        while index < len(lines):
            line = lines[index]
            page_header = find_section_page_header(line)
            if page_header is not None:
                flush()
                current_section = page_header
                current_exercise = None
                index += 1
                continue

            inline = INLINE_SECTION_RE.match(line) if inline_section_headings else None
            if (
                inline
                and plausible_section_label(inline.group("label"))
                and plausible_title(inline.group("title"))
            ):
                flush()
                current_section = (inline.group("label"), inline.group("title"))
                current_exercise = None
                index += 1
                continue

            if SECTION_LABEL_RE.match(line) and plausible_section_label(line):
                title = None
                for candidate in lines[index + 1 : index + 4]:
                    if plausible_title(candidate):
                        title = candidate
                        break
                if title:
                    flush()
                    current_section = (line, title)
                    current_exercise = None
                    index += 1
                    continue

            exercise = EXERCISE_START_RE.match(line)
            if exercise and current_section[0] != "unknown":
                flush()
                current_exercise = exercise.group("label")
                rest = exercise.group("rest")
                current_pages = [int(row["page"])]
                current_lines = [rest] if rest else []
            elif current_exercise is not None:
                current_pages.append(int(row["page"]))
                current_lines.append(line)
            index += 1

    flush()
    return chunks


def build_graph_relations(chunks: list[dict[str, object]]) -> list[dict[str, object]]:
    relations: list[dict[str, object]] = []
    cooccurrence: Counter[tuple[str, str]] = Counter()

    for chunk in chunks:
        concepts = list(chunk.get("concepts", []))
        for concept in concepts:
            relations.append(
                {
                    "relation_type": "mentions",
                    "source_id": chunk["chunk_id"],
                    "target_id": f"concept:{concept}",
                    "source_role": chunk.get("source_role"),
                    "weight": 1,
                }
            )
        for left, right in itertools.combinations(sorted(concepts), 2):
            cooccurrence[(left, right)] += 1

        if chunk.get("structure") == "solution_exercise":
            relations.append(
                {
                    "relation_type": "solution_for_section_exercise",
                    "source_id": chunk["chunk_id"],
                    "target_id": f"exercise:{chunk.get('section_label')}:{chunk.get('exercise_label')}",
                    "source_role": chunk.get("source_role"),
                    "weight": 1,
                }
            )

    for (left, right), weight in cooccurrence.items():
        relations.append(
            {
                "relation_type": "concept_cooccurs",
                "source_id": f"concept:{left}",
                "target_id": f"concept:{right}",
                "weight": weight,
            }
        )
    return relations


def concept_neighbors(relations: list[dict[str, object]]) -> dict[str, list[str]]:
    graph: dict[str, Counter[str]] = defaultdict(Counter)
    for relation in relations:
        if relation.get("relation_type") != "concept_cooccurs":
            continue
        left = str(relation["source_id"]).removeprefix("concept:")
        right = str(relation["target_id"]).removeprefix("concept:")
        weight = int(relation.get("weight", 1))
        graph[left][right] += weight
        graph[right][left] += weight
    return {concept: [node for node, _ in neighbors.most_common(8)] for concept, neighbors in graph.items()}


def augment_with_graph_context(chunks: list[dict[str, object]], relations: list[dict[str, object]]) -> list[dict[str, object]]:
    neighbors = concept_neighbors(relations)
    augmented: list[dict[str, object]] = []
    for chunk in chunks:
        row = dict(chunk)
        concepts = list(row.get("concepts", []))
        related: list[str] = []
        for concept in concepts:
            related.extend(neighbors.get(concept, []))
        related = [concept for concept in dict.fromkeys(related) if concept not in concepts]
        if related:
            row["graph_context"] = "Related concepts: " + ", ".join(related[:10])
            row["text"] = str(row["text"]) + "\n\n[Graph context]\n" + str(row["graph_context"])
        else:
            row["graph_context"] = ""
        row["structure"] = "graph_section"
        augmented.append(row)
    return augmented


def build_strategy_chunks(
    strategy: str,
    textbook_pages: list[dict[str, object]],
    solution_pages: list[dict[str, object]],
    chunk_words: int,
    overlap_words: int,
    max_section_words: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    all_pages = textbook_pages + solution_pages
    if strategy == "page":
        chunks = build_page_chunks(all_pages)
        return chunks, build_graph_relations(chunks)
    if strategy == "fixed":
        chunks = build_fixed_chunks(all_pages, chunk_words=chunk_words, overlap_words=overlap_words)
        return chunks, build_graph_relations(chunks)
    if strategy == "section":
        chunks = build_section_chunks(textbook_pages, max_words=max_section_words, overlap_words=overlap_words)
        chunks.extend(build_section_chunks(solution_pages, max_words=max_section_words, overlap_words=overlap_words))
        return chunks, build_graph_relations(chunks)
    if strategy in {"solution", "graph_section"}:
        chunks = build_section_chunks(textbook_pages, max_words=max_section_words, overlap_words=overlap_words)
        chunks.extend(build_solution_exercise_chunks(solution_pages))
        relations = build_graph_relations(chunks)
        if strategy == "graph_section":
            chunks = augment_with_graph_context(chunks, relations)
            relations = build_graph_relations(chunks)
        return chunks, relations
    raise ValueError(f"Unknown strategy: {strategy}")


def filter_body_pages(pages: list[dict[str, object]], start_page: int) -> list[dict[str, object]]:
    return [row for row in pages if int(row.get("page", 0)) >= start_page]


def write_strategy(
    strategy: str,
    output_root: Path,
    textbook_pages: list[dict[str, object]],
    solution_pages: list[dict[str, object]],
    chunk_words: int,
    overlap_words: int,
    max_section_words: int,
) -> dict[str, object]:
    chunks, relations = build_strategy_chunks(
        strategy=strategy,
        textbook_pages=textbook_pages,
        solution_pages=solution_pages,
        chunk_words=chunk_words,
        overlap_words=overlap_words,
        max_section_words=max_section_words,
    )
    output = output_root / f"linear_algebra_{strategy}_v0"
    pages = textbook_pages + solution_pages
    write_jsonl(output / "pages.jsonl", pages)
    write_jsonl(output / "chunks.jsonl", chunks)
    write_jsonl(output / "relations.jsonl", relations)

    concept_counts = Counter(concept for chunk in chunks for concept in chunk.get("concepts", []))
    manifest = {
        "dataset": "linear_algebra",
        "strategy": strategy,
        "textbook_path": str(DEFAULT_TEXTBOOK),
        "solutions_path": str(DEFAULT_SOLUTIONS),
        "page_count": len(pages),
        "chunk_count": len(chunks),
        "relation_count": len(relations),
        "chunk_words": chunk_words,
        "overlap_words": overlap_words,
        "max_section_words": max_section_words,
        "top_concepts": concept_counts.most_common(20),
    }
    write_jsonl(output / "manifest.jsonl", [manifest])
    return {"strategy": strategy, "output": str(output), **manifest}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build linear algebra RAG corpora with multiple structure strategies.")
    parser.add_argument("--textbook", default=str(DEFAULT_TEXTBOOK))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS))
    parser.add_argument("--output-root", default="axiom/data/processed")
    parser.add_argument("--strategy", choices=("all", *STRATEGIES), default="all")
    parser.add_argument("--chunk-words", type=int, default=220)
    parser.add_argument("--overlap-words", type=int, default=40)
    parser.add_argument("--max-section-words", type=int, default=900)
    parser.add_argument("--textbook-body-start-page", type=int, default=24)
    parser.add_argument("--solutions-body-start-page", type=int, default=9)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    textbook = Path(args.textbook).expanduser()
    solutions = Path(args.solutions).expanduser()
    output_root = Path(args.output_root)
    source_root = textbook.parent

    raw_textbook_pages = extract_pdf_pages(textbook, source_root)
    raw_solution_pages = extract_pdf_pages(solutions, source_root)
    textbook_pages = filter_body_pages(raw_textbook_pages, args.textbook_body_start_page)
    solution_pages = filter_body_pages(raw_solution_pages, args.solutions_body_start_page)
    strategies: Iterable[str] = STRATEGIES if args.strategy == "all" else (args.strategy,)

    print(
        "body_pages="
        f"textbook {len(textbook_pages)}/{len(raw_textbook_pages)} from page {args.textbook_body_start_page}, "
        f"solutions {len(solution_pages)}/{len(raw_solution_pages)} from page {args.solutions_body_start_page}"
    )

    for strategy in strategies:
        summary = write_strategy(
            strategy=strategy,
            output_root=output_root,
            textbook_pages=textbook_pages,
            solution_pages=solution_pages,
            chunk_words=args.chunk_words,
            overlap_words=args.overlap_words,
            max_section_words=args.max_section_words,
        )
        print(
            f"{summary['strategy']}: pages={summary['page_count']} "
            f"chunks={summary['chunk_count']} relations={summary['relation_count']} "
            f"output={summary['output']}"
        )


if __name__ == "__main__":
    main()
