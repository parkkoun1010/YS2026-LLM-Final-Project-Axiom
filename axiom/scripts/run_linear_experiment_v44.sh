#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.real_parser_adapter_benchmark_experiment \
  --solution-heading-mode strict \
  --output-dir axiom/runs/linear_axiom_v44_real_parser_adapter_benchmark \
  --experiment-id linear_axiom_v44_real_parser_adapter_benchmark \
  --runner local
