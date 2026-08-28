#!/usr/bin/env bash
set -euo pipefail

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src python3 -m axiom.reranked_retrieval_experiment \
  --experiment-id linear_axiom_v5_hybrid_reranked \
  --eval-set axiom/data/eval_sets/linear_algebra_hybrid_retrieval_v0.jsonl \
  --output-dir axiom/runs/linear_axiom_v5_hybrid_reranked \
  --runner "${LINEAR_AXIOM_RUNNER:-local}" \
  --top-k 5 \
  --candidate-k 80 \
  --rerank-k 30 \
  --embedding-model-name "${LINEAR_AXIOM_DENSE_MODEL:-sentence-transformers/all-MiniLM-L6-v2}" \
  --reranker-model-name "${LINEAR_AXIOM_RERANKER_MODEL:-cross-encoder/ms-marco-MiniLM-L-6-v2}" \
  --device "${LINEAR_AXIOM_DEVICE:-cuda}" \
  --batch-size 32 \
  --reranker-batch-size 16
