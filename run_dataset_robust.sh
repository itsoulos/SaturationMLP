#!/bin/bash
set -euo pipefail
[[ $# -ge 2 ]] || { echo "Usage: $0 dataset pseudo_huber|logcosh|mse [options]"; exit 1; }
ds=$1; fitness=$2; shift 2
[[ "$ds" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ && "$fitness" =~ ^(pseudo_huber|logcosh|mse)$ ]] || exit 1
for arg in "$@"; do case "$arg" in --out*|--datasets*|--regression*|--fitness*|--exe*) exit 1;; esac; done
cd "$(dirname "$0")"
out="results_${fitness}_${ds}"
mkdir -p "$out"
exec 9>"$out/.run.lock"
flock -n 9 || exit 1
python3 -u run_experiments_robust.py --exe ./saturation_robust --datasets "$ds" --regression "$ds" --fitness "$fitness" --out "$out" "$@"
tar -czf "$out.tar.gz" -- "$out"
