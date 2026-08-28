# AXIOM

AXIOM is a source archive of a 2026 large-language-model course final project.
It explores whether automatic PDF structure diagnosis, evidence-aware retrieval,
and refusal gates can make small or free-model RAG more reliable.

The system can:

- diagnose text-layer and OCR requirements,
- build structure-aware evidence registries from PDFs,
- retrieve and rerank evidence,
- answer with citations when support is sufficient, and
- refuse unsupported questions.

## Repository layout

- `axiom/src/axiom/`: ingestion, retrieval, answering, web UI, and experiments
- `axiom/scripts/`: experiment runners and utility scripts
- `axiom/configs/`: prompt configuration and source-path example
- `axiom/docs/`: design and experiment-planning notes
- `axiom/PROJECT_STATUS.md`: detailed historical project status

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r axiom/requirements_web.txt
chmod +x run_axiom_demo.sh
./run_axiom_demo.sh
```

The default local URL is `http://127.0.0.1:7862/`.

## Data and evidence boundary

Raw textbooks, solution manuals, course PDFs, processed corpora, model caches,
and generated run artifacts are intentionally not versioned. They may be
copyrighted, personally identifying, or too large for source control. Copy
`axiom/configs/linear_axiom_sources.example.json` to a local configuration and
provide documents you are authorized to use.

This repository preserves implementation evidence. It does not, by itself,
reproduce the historical experiment results recorded in `PROJECT_STATUS.md`.

