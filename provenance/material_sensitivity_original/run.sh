#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export SCHUR_OUTPUT="${SCHUR_OUTPUT:-$PWD/replay_$(date +%Y%m%d_%H%M%S)}"
mkdir "$SCHUR_OUTPUT"
"${PYTHON_EXE:-/opt/homebrew/bin/python3}" -u -B parameter_check.py | tee "$SCHUR_OUTPUT/run.log"
