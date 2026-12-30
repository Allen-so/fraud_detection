#!/bin/zsh
cd "$(dirname "$0")" || exit 1
RUNTIME_LIB=$(find "$PWD/.venv" -path '*/sklearn/.dylibs/libomp.dylib' -print -quit 2>/dev/null)
[[ -n "$RUNTIME_LIB" ]] && export DYLD_LIBRARY_PATH="$(dirname "$RUNTIME_LIB"):${DYLD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
.venv/bin/python -m jupyterlab "Fraud Studio Research.ipynb" --ServerApp.ip=127.0.0.1 --ServerApp.port=8768
