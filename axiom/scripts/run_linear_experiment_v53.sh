#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=axiom/src python3 -m axiom.formula_evidence_path_experiment \
  --output-dir axiom/runs/linear_axiom_v53_formula_evidence_path \
  --experiment-id linear_axiom_v53_formula_evidence_path
