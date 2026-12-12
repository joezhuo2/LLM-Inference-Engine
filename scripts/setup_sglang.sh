#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: scripts/setup_sglang.sh

Installs the pinned SGLang release into its own virtual environment, the comparison point for
scripts/compare.py. SGLang pins its own torch, so it stays out of the llmie and vLLM venvs.
Safe to rerun: an environment that already has the pinned version is reused.

Environment: SGLANG_VENV (default ~/.venvs/llmie-sglang), SGLANG_VERSION (default 1.0.0).
USAGE
    exit 2
}

[ $# -eq 0 ] || usage

venv=${SGLANG_VENV:-$HOME/.venvs/llmie-sglang}
version=${SGLANG_VERSION:-1.0.0}

echo "== SGLang $version in $venv"
if [ ! -x "$venv/bin/python" ]; then
    python3 -m venv "$venv"
fi
if [ "$("$venv/bin/python" -c 'from importlib.metadata import version; print(version("sglang"))' 2>/dev/null)" = "$version" ]; then
    echo "reusing sglang $version"
else
    "$venv/bin/pip" install --quiet --upgrade pip
    "$venv/bin/pip" install --quiet "sglang==$version"
fi

echo "done: $venv/bin/python -m sglang.launch_server"
