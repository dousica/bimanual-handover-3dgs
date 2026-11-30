#!/usr/bin/env bash
set -euo pipefail
VRSER_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$VRSER_ROOT"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
exec "$VRSER_ROOT/.venv/bin/python" -m vrser
