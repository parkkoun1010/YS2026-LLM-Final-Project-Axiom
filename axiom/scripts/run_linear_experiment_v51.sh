#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.automatic_layout_structure_benchmark_experiment \
  --output-dir axiom/runs/linear_axiom_v51_automatic_layout_structure_benchmark \
  --experiment-id linear_axiom_v51_automatic_layout_structure_benchmark \
  --runner local
