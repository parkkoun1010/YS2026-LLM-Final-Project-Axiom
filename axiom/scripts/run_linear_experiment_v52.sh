#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.formula_ocr_normalization_experiment \
  --output-dir axiom/runs/linear_axiom_v52_formula_ocr_normalization \
  --experiment-id linear_axiom_v52_formula_ocr_normalization \
  --runner local
