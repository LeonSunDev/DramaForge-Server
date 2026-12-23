#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077

python="${DF_INSTALL_PYTHON:-python3}"
if [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
fi
if ! command -v "$python" >/dev/null; then
    printf '%s\n' 'FAIL Install Python 3.11+ or set DF_INSTALL_PYTHON to its executable.' >&2
    exit 1
fi
exec "$python" -B -m app.ops.install "$@"
