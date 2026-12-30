#!/bin/bash
# run_on_chips.sh <script> [args]: run one of the chip/ scripts inside a built tt-metal tree.
#   ./run_on_chips.sh serve_tt.py --hierarchical photon_dual.pt --normal vanilla.pt
# Needs TT_METAL_HOME pointing at a built tt-metal checkout with its python_env.
# Run one chip script at a time: each opens the chips for itself.
set -e
: "${TT_METAL_HOME:?set TT_METAL_HOME to your built tt-metal tree}"
[ $# -ge 1 ] || { echo "usage: $0 <bench_tt.py|demo_tt.py|serve_tt.py|op_floor.py> [args]" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
script=$1; shift
[ -f "$HERE/chip/$script" ] && script="$HERE/chip/$script"
[ -f "$script" ] || { echo "no such script: $script (see chip/)" >&2; exit 2; }
source "$TT_METAL_HOME/python_env/bin/activate"
export ARCH_NAME=blackhole PYTHONPATH="$TT_METAL_HOME:$HERE"
exec python "$script" "$@"
