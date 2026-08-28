#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.generation_experiment \
  --experiment-id linear_axiom_v6_citation_grounded_generation \
  --eval-set axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl \
  --output-dir axiom/runs/linear_axiom_v6_citation_grounded_generation \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --model-id "${LINEAR_AXIOM_GENERATION_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
  --dtype float16 \
  --top-k 5 \
  --max-new-tokens 220 \
  --temperature 0.0
