#!/usr/bin/env bash
set -euo pipefail

for strategy in page fixed section solution graph_section; do
  echo "== ${strategy} =="
  PYTHONPATH=axiom/src python3 -m axiom.retrieve \
    --chunks "axiom/data/processed/linear_algebra_${strategy}_v0/chunks.jsonl" \
    --eval-set axiom/data/eval_sets/linear_algebra_retrieval_v0.jsonl \
    --top-k 5
done
