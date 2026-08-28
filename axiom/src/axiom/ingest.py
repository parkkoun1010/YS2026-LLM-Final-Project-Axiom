from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import fitz

from axiom.io import write_jsonl


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def stable_doc_id(path: Path) -> str:
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:10]
    stem = re.sub(r"[^A-Za-z0-9]+", "_", path.stem).strip("_").lower()
    if not stem:
        stem = "doc"
    return f"{stem}_{digest}"


def extract_pdf_pages(path: Path, root: Path) -> list[dict[str, object]]:
    doc_id = stable_doc_id(path.relative_to(root.parent) if root.parent in path.parents else path)
    rows: list[dict[str, object]] = []
    with fitz.open(path) as doc:
        for page_index, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))
            if not text:
                continue
            rows.append(
                {
                    "doc_id": doc_id,
                    "source_path": str(path),
                    "title": path.stem,
                    "page": page_index,
                    "text": text,
                }
            )
    return rows


def chunk_page(row: dict[str, object], chunk_words: int, overlap_words: int) -> list[dict[str, object]]:
    words = str(row["text"]).split()
    if not words:
        return []

    chunks: list[dict[str, object]] = []
    start = 0
    chunk_index = 0
    step = max(1, chunk_words - overlap_words)

    while start < len(words):
        end = min(len(words), start + chunk_words)
        text = " ".join(words[start:end])
        chunks.append(
            {
                "chunk_id": f"{row['doc_id']}:p{row['page']}:c{chunk_index}",
                "doc_id": row["doc_id"],
                "source_path": row["source_path"],
                "title": row["title"],
                "page": row["page"],
                "chunk_index": chunk_index,
                "text": text,
            }
        )
        if end == len(words):
            break
        start += step
        chunk_index += 1

    return chunks


def is_excluded(path: Path, exclude_terms: list[str]) -> bool:
    text = str(path)
    return any(term and term in text for term in exclude_terms)


def ingest(
    source: Path,
    output: Path,
    chunk_words: int,
    overlap_words: int,
    exclude_terms: list[str],
) -> tuple[int, int, int]:
    pdf_paths = sorted(path for path in source.rglob("*.pdf") if not is_excluded(path, exclude_terms))
    pages: list[dict[str, object]] = []
    chunks: list[dict[str, object]] = []

    for pdf_path in pdf_paths:
        page_rows = extract_pdf_pages(pdf_path, source)
        pages.extend(page_rows)
        for row in page_rows:
            chunks.extend(chunk_page(row, chunk_words=chunk_words, overlap_words=overlap_words))

    write_jsonl(output / "pages.jsonl", pages)
    write_jsonl(output / "chunks.jsonl", chunks)

    manifest = [
        {
            "source": str(source),
            "pdf_count": len(pdf_paths),
            "page_count": len(pages),
            "chunk_count": len(chunks),
            "chunk_words": chunk_words,
            "overlap_words": overlap_words,
            "exclude_terms": exclude_terms,
        }
    ]
    write_jsonl(output / "manifest.jsonl", manifest)
    return len(pdf_paths), len(pages), len(chunks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract PDF pages and build text chunks.")
    parser.add_argument("--source", required=True, help="Directory containing source PDFs.")
    parser.add_argument("--output", required=True, help="Output directory for pages/chunks JSONL.")
    parser.add_argument("--chunk-words", type=int, default=220)
    parser.add_argument("--overlap-words", type=int, default=40)
    parser.add_argument("--exclude", action="append", default=[], help="Exclude PDFs whose path contains this text.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pdf_count, page_count, chunk_count = ingest(
        source=Path(args.source),
        output=Path(args.output),
        chunk_words=args.chunk_words,
        overlap_words=args.overlap_words,
        exclude_terms=args.exclude,
    )
    print(f"ingested pdfs={pdf_count} pages={page_count} chunks={chunk_count}")


if __name__ == "__main__":
    main()
