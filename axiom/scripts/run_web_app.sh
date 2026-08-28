#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.web_app \
  --processed-root "${PROCESSED_ROOT:-axiom/data/processed_exercise_anchor_guard_v0}" \
  --index-name "${INDEX_NAME:-linear_algebra_graph_section_v0}" \
  --model-id "${MODEL_ID:-Qwen/Qwen2.5-0.5B-Instruct}" \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-7860}" \
  "$@"
