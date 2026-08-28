#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.real_parser_adapter_benchmark_experiment \
  --solution-heading-mode inline \
  --output-dir axiom/runs/linear_axiom_v45_parser_robust_solution_heading_recovery \
  --experiment-id linear_axiom_v45_parser_robust_solution_heading_recovery \
  --runner local
