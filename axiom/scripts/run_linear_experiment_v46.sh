#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.real_parser_registry_stress_experiment \
  --output-dir axiom/runs/linear_axiom_v46_real_parser_registry_stress \
  --experiment-id linear_axiom_v46_real_parser_registry_stress \
  --runner local
