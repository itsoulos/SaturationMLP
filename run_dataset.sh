#!/bin/bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 dataset [classification|regression] [options...]" >&2
    exit 1
fi

DATASET="$1"
shift
if [[ ! "$DATASET" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then
    echo "Invalid dataset name: $DATASET" >&2
    exit 1
fi

TASK_ARGS=()
case "${1:-}" in
    regression) TASK_ARGS=(--regression "$DATASET"); shift ;;
    classification) TASK_ARGS=(--regression); shift ;;
    ""|--*) ;;
    *) echo "Invalid task: $1 (use classification or regression)" >&2; exit 1 ;;
esac

cd "$(dirname "$0")"
OUT="${OUT:-results_${DATASET}}"

python3 -u run_experiments.py --datasets "$DATASET" --out "$OUT" "${TASK_ARGS[@]}" "$@"
python3 analyze_results.py "$OUT"
tar -czf "${OUT}.tar.gz" -- "$OUT"
