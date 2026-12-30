#!/bin/bash
# run_on_chips.sh <script.py> [args]: run one of the chip scripts inside a built tt-metal tree.
# Needs TT_METAL_HOME pointing at a built tt-metal checkout with its python_env.
set -e
: "${TT_METAL_HOME:?set TT_METAL_HOME to your built tt-metal tree}"
HERE=$(cd "$(dirname "$0")" && pwd)
source "$TT_METAL_HOME/python_env/bin/activate"
export ARCH_NAME=blackhole PYTHONPATH="$TT_METAL_HOME:$HERE"
cd "$HERE"
exec python "$@"
