#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.constraint_retry_experiment \
  --experiment-id linear_axiom_v11_constraint_aware_retry \
  --v8-run-dir axiom/runs/linear_axiom_v8_adaptive_citation_gate \
  --v9-run-dir axiom/runs/linear_axiom_v9_evidence_support_verifier \
  --v10-run-dir axiom/runs/linear_axiom_v10_verifier_aware_evidence_selection \
  --eval-set axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl \
  --unsupported-eval-set axiom/data/eval_sets/linear_algebra_generation_unsupported_v0.jsonl \
  --label-set axiom/data/eval_sets/linear_algebra_support_verifier_v0.jsonl \
  --output-dir axiom/runs/linear_axiom_v11_constraint_aware_retry \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --model-id "${LINEAR_AXIOM_GENERATION_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
  --dtype float16 \
  --selected-k 3 \
  --retry-max-new-tokens 180 \
  --temperature 0.0
