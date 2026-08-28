#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.support_verifier_experiment \
  --experiment-id linear_axiom_v9_evidence_support_verifier \
  --v8-run-dir axiom/runs/linear_axiom_v8_adaptive_citation_gate \
  --eval-set axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl \
  --unsupported-eval-set axiom/data/eval_sets/linear_algebra_generation_unsupported_v0.jsonl \
  --label-set axiom/data/eval_sets/linear_algebra_support_verifier_v0.jsonl \
  --output-dir axiom/runs/linear_axiom_v9_evidence_support_verifier \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --model-id "${LINEAR_AXIOM_GENERATION_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
  --dtype float16 \
  --retry-max-new-tokens 200 \
  --temperature 0.0
