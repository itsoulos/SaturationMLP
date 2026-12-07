#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
DATA="${DATA:-$HOME/Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding}"
OUT="${OUT:-results_selective}"
RUNS="${RUNS:-30}"
BUDGET="${BUDGET:-3000}"
mkdir -p "$OUT"
for dataset in dermatology ionosphere wine texture housing; do
 task=classification
 [[ "$dataset" != housing ]] || task=regression
 for norm in no yes; do
  for ratio in 0 0.2 0.5 0.8 1; do
   echo "Dataset: $dataset | normalize=$norm | ratio=$ratio | $(date)"
   ./saturation "$DATA/${dataset}_1.train" "$DATA/${dataset}_1.test" "$task" "$RUNS" 10 "$BUDGET" 0.01 5 --normalize "$norm" --penalty selective --ratio "$ratio" 2>&1 | tee "$OUT/${dataset}_${norm}_r${ratio}.txt"
  done
 done
done
tar -czf "${OUT}.tar.gz" "$OUT"
echo "ALL EXPERIMENTS COMPLETED: $(date)"
