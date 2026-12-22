#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077

extras=
check_only=false
while (( $# )); do
    case "$1" in
        --dev) extras="${extras:+$extras,}dev" ;;
        --gpu) extras="${extras:+$extras,}gpu" ;;
        --check) check_only=true ;;
        --help) printf '%s\n' 'Usage: scripts/install.sh [--dev] [--gpu] [--check]'; exit 0 ;;
        *) printf 'Unknown option %s\n' "$1" >&2; exit 2 ;;
    esac
    shift
done

case "$(uname -s)" in
    Linux|Darwin) ;;
    *) printf '%s\n' 'This installer supports Linux and macOS.' >&2; exit 1 ;;
esac
if [[ -e .venv || -L .venv ]]; then
    if [[ ! -x .venv/bin/python ]]; then
        printf '%s\n' 'The existing .venv is unusable; repair it or move it aside explicitly.' >&2
        exit 1
    fi
    python=.venv/bin/python
else
    python="${DF_INSTALL_PYTHON:-python3}"
fi
if ! "$python" -c 'import sqlite3, sys, venv; sys.exit(0 if sys.version_info >= (3, 11) and sqlite3.sqlite_version_info >= (3, 35) else 1)'; then
    printf '%s\n' 'Python 3.11+, its venv module, and SQLite 3.35+ are required.' >&2
    exit 1
fi
if "$check_only"; then
    [[ -x .venv/bin/python ]] || { printf '%s\n' 'The project virtual environment has not been created.' >&2; exit 1; }
    .venv/bin/python -m pip --version
    exec .venv/bin/python -m app.ops doctor
fi
if [[ ! -e .venv ]]; then
    "$python" -m venv .venv || { printf '%s\n' 'Could not create .venv; check the system Python venv/ensurepip packages.' >&2; exit 1; }
fi
.venv/bin/python -m pip --version >/dev/null || { printf '%s\n' 'pip is missing in .venv. Restore pip before installing.' >&2; exit 1; }
package=.
if [[ -n "$extras" ]]; then
    package=".[${extras}]"
fi
if command -v uv >/dev/null; then
    uv pip install --python .venv/bin/python -e "$package" || { printf '%s\n' 'Dependency installation failed. Check network and package index availability.' >&2; exit 1; }
else
    .venv/bin/python -m pip install -e "$package" || { printf '%s\n' 'Dependency installation failed. Check network and package index availability.' >&2; exit 1; }
fi
.venv/bin/python -m app.ops init
printf '%s\n' 'If FFmpeg or ffprobe is missing, install FFmpeg through your Linux distribution or Homebrew on macOS.'
.venv/bin/python -m app.ops doctor
printf '%s\n' 'Next: scripts/migrate.sh upgrade, then scripts/start.sh --foreground (or --background).'
