#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
DATA="${DATA:-$HOME/Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding}"
OUT="${OUT:-results_adaptive}"
mkdir -p "$OUT"
for dataset in dermatology ionosphere wine texture housing; do
 task=classification
 [[ "$dataset" != housing ]] || task=regression
 for fmax in 20 50; do
  echo "Dataset: $dataset | Fmax: $fmax | $(date)"
  ./saturation "$DATA/${dataset}_1.train" "$DATA/${dataset}_1.test" "$task" 30 10 10000 0.01 5 --normalize no --penalty adaptive_all --stages 5 --fmax "$fmax" --lambda-min 0.0001 --gamma 1 2>&1 | tee "$OUT/${dataset}_Fmax${fmax}.txt"
 done
 for F in 20 50; do
  ./saturation "$DATA/${dataset}_1.train" "$DATA/${dataset}_1.test" "$task" 30 10 10000 0.01 "$F" --normalize no --penalty additive 2>&1 | tee "$OUT/${dataset}_fixedF${F}.txt"
 done
 ./saturation "$DATA/${dataset}_1.train" "$DATA/${dataset}_1.test" "$task" 30 10 10000 0.0001 5 --normalize no --penalty additive 2>&1 | tee "$OUT/${dataset}_fixedLambda.txt"
done
tar -czf "${OUT}.tar.gz" "$OUT"
echo "ALL EXPERIMENTS COMPLETED: $(date)"
