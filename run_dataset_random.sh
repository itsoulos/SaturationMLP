#!/bin/bash
set -euo pipefail
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 dataset [classification|regression] [options...]" >&2
    exit 1
fi
DATASET="$1"; shift
[[ "$DATASET" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || exit 1
TASK_ARGS=(--regression)
case "${1:-}" in
    regression) TASK_ARGS=(--regression "$DATASET"); shift ;;
    classification) shift ;;
    ""|--*) ;;
    *) echo "Invalid task" >&2; exit 1 ;;
esac
for arg in "$@"; do
    case "$arg" in --out|--out=*|--datasets|--datasets=*|--regression|--regression=*) echo "Use positional dataset/task; output directory is fixed." >&2; exit 1;; esac
done
cd "$(dirname "$0")"
OUT="random_results_${DATASET}"
mkdir -p "$OUT"
exec 9>"$OUT/.run.lock"
flock -n 9 || { echo "Already running: $OUT" >&2; exit 1; }
python3 -u run_experiments_random.py --datasets "$DATASET" --out "$OUT" "${TASK_ARGS[@]}" "$@"
python3 analyze_results.py "$OUT"
tar -czf "${OUT}.tar.gz" -- "$OUT"
