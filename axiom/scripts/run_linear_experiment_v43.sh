#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.parser_assisted_registry_experiment \
  --processed-root axiom/data/processed \
  --output-dir axiom/runs/linear_axiom_v43_parser_assisted_registry \
  --experiment-id linear_axiom_v43_parser_assisted_registry \
  --runner local
