#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' 'Run scripts/install.sh to prepare .venv.' >&2
    exit 1
fi
exec .venv/bin/python -m app.engines.tela.doctor "$@"
