#!/bin/bash
set -euo pipefail
DATA=${DATA:-$HOME/Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding}
OUT=${OUT:-results_l2}
RUNS=${RUNS:-30}; HIDDEN=${HIDDEN:-10}; BUDGET=${BUDGET:-3000}; FOLD=${FOLD:-1}; F=${F:-5}; LAMBDA=${LAMBDA:-0.01}; EXE=${EXE:-./saturation}
read -ra datasets <<< "${DATASETS:-dermatology ionosphere wine texture housing}"
read -ra alphas <<< "${ALPHAS:-0.000001 0.00001 0.0001 0.001 0.01 0.1}"
mkdir -p "$OUT"
for d in "${datasets[@]}"; do
  [[ -f "$DATA/${d}_${FOLD}.train" && -f "$DATA/${d}_${FOLD}.test" ]] || { echo "Missing dataset: $d"; exit 1; }
done
run_one(){
  local method=$1 alpha=$2 ratio=$3
  echo "Dataset: $d | Normalize: $norm | Method: $method | Alpha: $alpha | Ratio: $ratio"
  "$EXE" "$DATA/${d}_${FOLD}.train" "$DATA/${d}_${FOLD}.test" "$mode" "$RUNS" "$HIDDEN" "$BUDGET" "$LAMBDA" "$F" --normalize "$norm" --penalty "$method" --l2-alpha "$alpha" --ratio "$ratio" 2>&1 | tee "$OUT/${d}_fold${FOLD}_${norm}_${method}_a${alpha}_r${ratio}.txt"
}
for d in "${datasets[@]}"; do
  mode=classification; if [[ $d == housing ]]; then mode=regression; fi
  for norm in no yes; do
    run_one standard 0 0
    run_one additive 0 1
    run_one selective 0 0.2
    run_one selective 0 0.5
    run_one selective 0 0.8
    for alpha in "${alphas[@]}"; do
      for method in l2 l2_hidden dsp_l2; do run_one "$method" "$alpha" 1; done
    done
  done
done
tar -czf "${OUT}.tar.gz" "$OUT"
echo "ALL EXPERIMENTS COMPLETED: $(date)"
