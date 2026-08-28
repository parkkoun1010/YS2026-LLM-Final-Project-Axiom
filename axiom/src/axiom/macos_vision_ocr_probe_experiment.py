from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz

from axiom.io import write_jsonl
from axiom.linear_structuring import DEFAULT_SOLUTIONS, DEFAULT_TEXTBOOK


DEFAULT_CASES = (
    {
        "id": "vision_textbook_subspace",
        "pdf_kind": "textbook",
        "required_terms": ["subspace", "closed under addition"],
        "expected_terms": ["subspace", "closed", "addition"],
    },
    {
        "id": "vision_textbook_definition_159",
        "pdf_kind": "textbook",
        "required_terms": ["definition 159", "eigenvalue"],
        "expected_terms": ["definition", "159", "eigenvalue", "eigenvector"],
    },
    {
        "id": "vision_textbook_normal_equations",
        "pdf_kind": "textbook",
        "required_terms": ["normal equations"],
        "expected_terms": ["normal", "equations", "system"],
    },
    {
        "id": "vision_solution_diagonalizable",
        "pdf_kind": "solutions",
        "required_terms": ["diagonalizable"],
        "expected_terms": ["diagonalizable", "where", "eigenvalue"],
    },
)

BROAD_CASES = (
    *DEFAULT_CASES,
    {
        "id": "vision_textbook_cholesky",
        "pdf_kind": "textbook",
        "min_page_number": 100,
        "required_terms": ["cholesky factorization", "positive definite"],
        "expected_terms": ["cholesky", "factorization", "positive"],
    },
    {
        "id": "vision_textbook_gram_schmidt",
        "pdf_kind": "textbook",
        "min_page_number": 100,
        "required_terms": ["gram-schmidt", "orthonormal"],
        "expected_terms": ["gram", "schmidt", "orthonormal"],
    },
    {
        "id": "vision_textbook_kernel_range",
        "pdf_kind": "textbook",
        "min_page_number": 30,
        "required_terms": ["kernel", "range", "linear operator"],
        "expected_terms": ["kernel", "range", "operator"],
    },
    {
        "id": "vision_textbook_determinant_function",
        "pdf_kind": "textbook",
        "min_page_number": 100,
        "required_terms": ["determinant function", "definition"],
        "expected_terms": ["determinant", "function", "definition"],
    },
    {
        "id": "vision_solution_subspace",
        "pdf_kind": "solutions",
        "min_page_number": 9,
        "required_terms": ["alternate definition of subspace"],
        "expected_terms": ["definition", "subspace"],
    },
    {
        "id": "vision_solution_cholesky",
        "pdf_kind": "solutions",
        "min_page_number": 9,
        "required_terms": ["cholesky factorization", "positive definite"],
        "expected_terms": ["cholesky", "factorization", "positive"],
    },
    {
        "id": "vision_solution_normal_equations",
        "pdf_kind": "solutions",
        "min_page_number": 9,
        "required_terms": ["normal equations"],
        "expected_terms": ["normal", "equations"],
    },
    {
        "id": "vision_solution_projection_theorem",
        "pdf_kind": "solutions",
        "min_page_number": 100,
        "required_terms": ["projection theorem", "orthogonal"],
        "expected_terms": ["projection", "theorem", "orthogonal"],
    },
)


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text)).lower()
    value = value.replace("−", "-").replace("×", "x")
    return re.sub(r"\s+", " ", value).strip()


def term_hit(text: str, term: str) -> bool:
    normalized = normalize_text(text)
    target = normalize_text(term)
    if not target:
        return False
    return target in normalized


def term_recall(text: str, terms: list[str]) -> tuple[float, dict[str, bool]]:
    hits = {term: term_hit(text, term) for term in terms}
    return (sum(1 for hit in hits.values() if hit) / len(terms) if terms else 0.0, hits)


def locate_page(doc: fitz.Document, required_terms: list[str], *, min_page_number: int = 1) -> tuple[int | None, str]:
    for index, page in enumerate(doc):
        if index + 1 < min_page_number:
            continue
        text = page.get_text()
        if all(term_hit(text, term) for term in required_terms):
            return index, text
    return None, ""


def render_page(doc: fitz.Document, page_index: int, image_path: Path, zoom: float) -> None:
    pixmap = doc[page_index].get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    pixmap.save(image_path)


def run_vision_ocr(swift_script: Path, image_paths: list[Path]) -> list[dict[str, Any]]:
    command = ["swift", str(swift_script), *[str(path) for path in image_paths]]
    completed = subprocess.run(command, check=False, text=True, capture_output=True)
    records: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            records.append({"ok": False, "error": "non_json_stdout", "text": line})
    if completed.returncode != 0:
        records.append(
            {
                "ok": False,
                "error": "swift_failed",
                "returncode": completed.returncode,
                "stderr": completed.stderr,
            }
        )
    return records


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Overall passed: `{experiment['pass_summary']['passed']}`",
        f"- Swift available: `{experiment['environment']['swift_available']}`",
        f"- Vision helper: `{experiment['vision_helper']}`",
        "",
        "## Vision OCR Probe",
        "",
        "| Case | PDF | Page | Parser recall | Vision recall | OCR lines | Missing OCR terms |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in experiment["rows"]:
        missing = [term for term, hit in row.get("vision_hits", {}).items() if not hit]
        lines.append(
            "| {id} | {pdf_kind} | {page_number} | {parser_recall:.3f} | {vision_recall:.3f} | "
            "{ocr_line_count} | {missing} |".format(
                id=row["id"],
                pdf_kind=row["pdf_kind"],
                page_number=row.get("page_number") or 0,
                parser_recall=float(row.get("parser_recall", 0.0)),
                vision_recall=float(row.get("vision_recall", 0.0)),
                ocr_line_count=int(row.get("ocr_line_count", 0)),
                missing=missing,
            )
        )
    lines.extend(["", "## Pass Checks", "", "| Check | Passed |", "| --- | ---: |"])
    for check, passed in experiment["pass_summary"]["checks"].items():
        lines.append(f"| `{check}` | {passed} |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This is a small real-OCR feasibility probe using macOS Vision over rendered PDF pages.",
            "- It is not a full scanned-PDF OCR benchmark, but it checks whether a free/local OCR path can recover key textbook and solution terms.",
            "- Parser recall is measured on the source PDF text; Vision recall is measured on OCR text from rendered page images.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe macOS Vision OCR over rendered linear algebra PDF pages.")
    parser.add_argument("--textbook", default=str(DEFAULT_TEXTBOOK))
    parser.add_argument("--solutions", default=str(DEFAULT_SOLUTIONS))
    parser.add_argument("--swift-helper", default="axiom/scripts/macos_vision_ocr.swift")
    parser.add_argument("--case-set", choices=["small", "broad"], default="small")
    parser.add_argument("--zoom", type=float, default=2.0)
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v81_macos_vision_ocr_probe")
    parser.add_argument("--experiment-id", default="linear_axiom_v81_macos_vision_ocr_probe")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    swift_helper = Path(args.swift_helper)
    environment = {
        "swift_available": shutil.which("swift") is not None,
        "vision_helper_exists": swift_helper.exists(),
    }
    pdf_paths = {
        "textbook": Path(args.textbook).expanduser(),
        "solutions": Path(args.solutions).expanduser(),
    }
    docs = {kind: fitz.open(path) for kind, path in pdf_paths.items()}

    cases = BROAD_CASES if args.case_set == "broad" else DEFAULT_CASES
    rows: list[dict[str, Any]] = []
    images: list[Path] = []
    for case in cases:
        doc = docs[case["pdf_kind"]]
        page_index, parser_text = locate_page(
            doc,
            list(case["required_terms"]),
            min_page_number=int(case.get("min_page_number", 1)),
        )
        row: dict[str, Any] = {
            "id": case["id"],
            "pdf_kind": case["pdf_kind"],
            "required_terms": case["required_terms"],
            "expected_terms": case["expected_terms"],
            "min_page_number": case.get("min_page_number", 1),
            "page_index": page_index,
            "page_number": None if page_index is None else page_index + 1,
        }
        parser_recall, parser_hits = term_recall(parser_text, list(case["expected_terms"]))
        row["parser_recall"] = parser_recall
        row["parser_hits"] = parser_hits
        if page_index is not None:
            image_path = image_dir / f"{case['id']}.png"
            render_page(doc, page_index, image_path, args.zoom)
            row["image_path"] = str(image_path)
            images.append(image_path)
        rows.append(row)

    ocr_records = run_vision_ocr(swift_helper, images) if environment["swift_available"] and swift_helper.exists() else []
    ocr_by_path = {str(record.get("image_path")): record for record in ocr_records if record.get("image_path")}
    for row in rows:
        record = ocr_by_path.get(str(row.get("image_path")), {})
        ocr_text = str(record.get("text", ""))
        vision_recall, vision_hits = term_recall(ocr_text, list(row["expected_terms"]))
        row["vision_ok"] = bool(record.get("ok", False))
        row["vision_recall"] = vision_recall
        row["vision_hits"] = vision_hits
        row["ocr_line_count"] = int(record.get("line_count", 0) or 0)
        row["ocr_preview"] = "\n".join(ocr_text.splitlines()[:12])
        if record.get("error"):
            row["vision_error"] = record.get("error")

    checks = {
        "swift_and_helper_available": bool(environment["swift_available"] and environment["vision_helper_exists"]),
        "all_pages_located": all(row.get("page_index") is not None for row in rows),
        "parser_text_has_expected_terms": all(float(row.get("parser_recall", 0.0)) >= 0.99 for row in rows),
        "vision_ocr_ran_for_all_pages": all(bool(row.get("vision_ok")) for row in rows),
        "vision_ocr_recovers_most_terms": sum(float(row.get("vision_recall", 0.0)) for row in rows) / len(rows) >= 0.75,
    }
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "textbook": str(pdf_paths["textbook"]),
        "solutions": str(pdf_paths["solutions"]),
        "vision_helper": str(swift_helper),
        "case_set": args.case_set,
        "environment": environment,
        "rows": rows,
        "ocr_records": ocr_records,
        "pass_summary": {"checks": checks, "passed": all(checks.values())},
    }

    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", rows)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
