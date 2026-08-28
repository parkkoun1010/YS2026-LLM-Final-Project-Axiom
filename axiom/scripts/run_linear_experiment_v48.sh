#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.localized_alias_induction_experiment \
  --eval-set axiom/data/eval_sets/linear_algebra_v48_fresh_localized_alias_retrieval_v0.jsonl \
  --unsupported-eval-set axiom/data/eval_sets/linear_algebra_v48_fresh_localized_alias_unsupported_v0.jsonl \
  --include-query-signal \
  --output-dir axiom/runs/linear_axiom_v48_fresh_localized_alias_holdout \
  --experiment-id linear_axiom_v48_fresh_localized_alias_holdout \
  --runner local
