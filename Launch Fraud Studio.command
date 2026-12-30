#!/bin/zsh
cd "$(dirname "$0")" || exit 1
if [[ ! -x .venv/bin/python ]]; then
  echo "Python environment is missing. Run Setup.command or follow README."
  read '?Press Enter to close.'; exit 1
fi
RUNTIME_LIB=$(find "$PWD/.venv" -path '*/sklearn/.dylibs/libomp.dylib' -print -quit 2>/dev/null)
[[ -n "$RUNTIME_LIB" ]] && export DYLD_LIBRARY_PATH="$(dirname "$RUNTIME_LIB"):${DYLD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
PORT=8766
if curl -fsS "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
  open "http://127.0.0.1:$PORT"; exit 0
fi
.venv/bin/python -c 'import subprocess,sys; f=open("artifacts/server.log","a");p=subprocess.Popen([sys.executable,"-m","uvicorn","server:api","--host","127.0.0.1","--port","8766"],stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True);print(p.pid)' > artifacts/server.pid
for i in {1..30}; do
  if curl -fsS "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
    open "http://127.0.0.1:$PORT"; exit 0
  fi
  sleep 1
done
echo "Server failed to start. Check artifacts/server.log."
read '?Press Enter to close.'
