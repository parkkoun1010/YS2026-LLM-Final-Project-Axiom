#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.parser_ocr_structure_benchmark_experiment \
  --processed-root axiom/data/processed \
  --output-dir axiom/runs/linear_axiom_v42_parser_ocr_structure_benchmark \
  --experiment-id linear_axiom_v42_parser_ocr_structure_benchmark \
  --runner local
