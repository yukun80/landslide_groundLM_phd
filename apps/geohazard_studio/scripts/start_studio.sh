#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1
if [[ -x .venv/bin/python ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
if [[ ! -f frontend/dist/index.html ]] || [[ -n "$(find frontend/src frontend/index.html frontend/package.json -newer frontend/dist/index.html -print -quit)" ]]; then
  if ! command -v npm >/dev/null && [[ -s "$HOME/.nvm/nvm.sh" ]]; then
    set +u
    source "$HOME/.nvm/nvm.sh"
    set -u
  fi
  (cd frontend && if [[ ! -d node_modules ]]; then npm ci --no-fund --no-audit; fi && npm run build)
fi
port="$(python -c 'import os; from backend.settings import HOME; print(int(os.getenv("STUDIO_PORT","8765")))')"
echo "GeoHazard Studio  http://127.0.0.1:$port"
exec python -m uvicorn backend.main:app --host 127.0.0.1 --port "$port"
