#!/bin/zsh
set -eu
cd "$(dirname "$0")"
# Python 3.11 or 3.12 recommended; use existing Codex Python only if available.
PYTHON=${PYTHON:-python3}
[[ -x "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12" && "$PYTHON" = python3 ]] && PYTHON="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
echo "Setup complete. Use Launch Fraud Studio.command."
