#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD/cache"
export NEW_OUT="${NEW_OUT:-$PWD/replay_$(date +%Y%m%d_%H%M%S)}"
mkdir "$NEW_OUT"
"${PYTHON_EXE:-/opt/anaconda3/bin/python}" -u -B twin.py | tee "$NEW_OUT/run.log"
