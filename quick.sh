#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=${SATFIRE_ROOT:-/home/$USER/data/SatFire}
py=${SATFIRE_PYTHON:-$root/envs/boundary-gpu-v1/bin/python}
export TS_SATFIRE_ROOT=${TS_SATFIRE_ROOT:-$root/ts-satfire}
export FIRMS_CSV=${FIRMS_CSV:-$root/TS-SatFire/experiments/boundary_gpu/assets/firms.csv.gz}
export MPLBACKEND=Agg
[[ -x "$py" ]] || { echo "Set SATFIRE_PYTHON to a Python executable ($py missing)" >&2; exit 1; }
[[ -d "$TS_SATFIRE_ROOT" && -f "$FIRMS_CSV" ]] || { echo "Check TS_SATFIRE_ROOT=$TS_SATFIRE_ROOT and FIRMS_CSV=$FIRMS_CSV" >&2; exit 1; }
out=${TS_OUTPUT:-$root/professor_quick_runs}
mkdir -p "$out"
TS_OUTPUT=$(mktemp -d "$out/ts4-XXXXXX")
export TS_OUTPUT
echo "Results: $TS_OUTPUT"
"$py" -u quick.py "$@" 2>&1 | tee "$TS_OUTPUT/run.log"
