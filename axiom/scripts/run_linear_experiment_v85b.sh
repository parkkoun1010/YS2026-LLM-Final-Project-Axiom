#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHONPATH=axiom/src python3 -m axiom.free_generator_comparison_experiment \
  --selected-k 3 \
  --output-dir axiom/runs/linear_axiom_v85b_free_generator_comparison_k3 \
  --experiment-id linear_axiom_v85b_free_generator_comparison_k3 \
  "$@"
