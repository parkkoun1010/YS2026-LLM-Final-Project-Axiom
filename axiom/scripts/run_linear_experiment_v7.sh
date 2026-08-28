#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.noisy_generation_experiment \
  --experiment-id linear_axiom_v7_noisy_citation_control \
  --eval-set axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl \
  --unsupported-eval-set axiom/data/eval_sets/linear_algebra_generation_unsupported_v0.jsonl \
  --output-dir axiom/runs/linear_axiom_v7_noisy_citation_control \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --model-id "${LINEAR_AXIOM_GENERATION_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
  --dtype float16 \
  --top-k 5 \
  --noise-k 3 \
  --max-new-tokens 220 \
  --temperature 0.0
