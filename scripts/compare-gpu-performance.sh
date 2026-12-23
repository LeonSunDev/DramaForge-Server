#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv/bin/python ]]; then
  exec .venv/bin/python -m app.ops.gpu_compare "$@"
fi
exec python3 -m app.ops.gpu_compare "$@"
