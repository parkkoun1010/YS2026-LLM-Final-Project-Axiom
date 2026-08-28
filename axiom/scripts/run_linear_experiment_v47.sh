#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.localized_alias_induction_experiment \
  --output-dir axiom/runs/linear_axiom_v47_localized_alias_induction \
  --experiment-id linear_axiom_v47_localized_alias_induction \
  --runner local
