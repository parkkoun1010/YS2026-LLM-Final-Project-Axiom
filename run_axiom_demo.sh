#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${AXIOM_PORT:-7862}"

if [[ -f "${ROOT_DIR}/axiom_implementation_codes.zip" ]]; then
  RUNTIME_DIR="${ROOT_DIR}/.axiom_runtime"
  if [[ ! -d "${RUNTIME_DIR}/axiom_code/axiom" ]]; then
    mkdir -p "${RUNTIME_DIR}"
    unzip -q "${ROOT_DIR}/axiom_implementation_codes.zip" -d "${RUNTIME_DIR}"
  fi
  cd "${RUNTIME_DIR}/axiom_code"
elif [[ -d "${ROOT_DIR}/axiom" ]]; then
  cd "${ROOT_DIR}"
elif [[ -d "${ROOT_DIR}/../axiom" ]]; then
  cd "${ROOT_DIR}/.."
else
  echo "Could not find axiom/ or axiom_implementation_codes.zip" >&2
  exit 1
fi

if [[ "${AXIOM_SKIP_INSTALL:-0}" != "1" ]]; then
  python3 -m pip install -r axiom/requirements_web.txt
fi

echo "Starting AXIOM at http://127.0.0.1:${PORT}/"
echo "Tip: add '--share' to request a temporary public Gradio URL."
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=axiom/src \
  python3 -m axiom.fresh_external_pdf_web_app --host 127.0.0.1 --port "${PORT}" "$@"
