#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src "$PYTHON_BIN" -m axiom.generic_document_web_app \
  --processed-root "${PROCESSED_ROOT:-axiom/data/processed_adaptive_document_router_v0}" \
  --index-name "${INDEX_NAME:-adaptive_documents_v0}" \
  --build-index \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-7861}" \
  "$@"
