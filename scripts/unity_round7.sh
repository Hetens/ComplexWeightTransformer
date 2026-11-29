#!/usr/bin/env bash
# Round seven on UMass Unity. Run from a scratch checkout: bash scripts/unity_round7.sh
#
# A  Re-run of round six's arm A (init-scale x learning-rate grid; see scripts/unity_round6.sh). Its
#    outputs were lost when the round-six scratch workspace expired before they were copied back.
#    Same commands and tags (pd_*), but one array task per (task, model, init scale, learning rate),
#    three seeds each, so no task runs longer than two hours.
#  D  The missing 30k-step block-diagonal control: block-diagonal d160 at lr 2e-3 for 30,000 steps,
#    seeds 0-4, with saved weights (tags long_reverse_complex_none_d160_diag_s*).
#  S  Clock steering (experiments.clock_steer) on the new 30k-step checkpoints, after D finishes.
#
# Results go to $OUT in the home directory (small JSON files, plus five 30k-step checkpoints), so they
# survive the scratch workspace expiring.
set -euo pipefail
OUT=${OUT:-$HOME/cwt-r7/results}
mkdir -p "$OUT" results/r7logs
T=results/r7tasks; mkdir -p $T; : > $T/dense; : > $T/diag; : > $T/cplx; : > $T/long
SW="uv run python -m experiments.sweep --no-save-model --out-dir $OUT --seeds 0 1 2 --tag-prefix pd"
for task in reverse copy skipcopy; do
  for LR in 2.5e-4 5e-4 1e-3 2e-3 4e-3; do
    ln=$(echo $LR | tr -d .-)
    for c in 1/9 1/3 1 3; do
      s=$(python3 -c "print(round(($c)**0.5, 6))"); cn=${c/\//o}
      echo "$SW --tasks $task --init-scale $s --core none --real-width-scan 224 --real-init unit --lr-real $LR --tag-note unit-c$cn-lr$ln" >> $T/dense
      if [ "$c" != 1/9 ]; then
        echo "$SW --tasks $task --init-scale $s --core none --algebras diag --lr-complex $LR --tag-note diag-c$cn-lr$ln" >> $T/diag
        echo "$SW --tasks $task --init-scale $s --core pair --matched-real-dim 0 --lr-complex $LR --tag-note cplx-c$cn-lr$ln" >> $T/cplx
      fi
    done
    echo "$SW --tasks $task --core none --real-width-scan 224 --lr-real $LR --tag-note torch-lr$ln" >> $T/dense
  done
done
for s in 0 1 2 3 4; do
  echo "uv run python -m experiments.sweep --save-model --out-dir $OUT --seeds $s --tag-prefix long --tasks reverse --core none --algebras diag --lr-complex 2e-3 --steps 30000" >> $T/long
done
wc -l $T/*

arr() {  # name, task file, time, concurrency, [extra sbatch args]
  sbatch --parsable --job-name="cplxw-r7-$1" --array=1-$(wc -l < "$2")%$4 --time="$3" \
    --output="results/r7logs/%x-%A_%a.out" ${5:-} scripts/unity_round7.sbatch "$2"
}
A1=$(arr A-dense $T/dense 0:45:00 12)
A2=$(arr A-diag  $T/diag  1:20:00 12)
A3=$(arr A-cplx  $T/cplx  1:50:00 12)
D=$(arr D-long $T/long 1:50:00 5)
S=$(sbatch --parsable --job-name=cplxw-r7-S-steer --partition=gpu-preempt --gres=gpu:1 --cpus-per-task=4 \
  --mem=8G --time=1:00:00 --requeue --constraint=sm_75 --dependency=afterok:$D --output=results/r7logs/%x-%j.out \
  --wrap "export PATH=\$HOME/.local/bin:\$PATH; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; uv run python -m experiments.clock_steer --results-dir $OUT --match 'long_reverse_complex_none_d160_diag_*' --out $OUT/clock_steer_long_diag.json")
echo "A dense=$A1 diag=$A2 cplx=$A3  D=$D  S=$S  -> $OUT"
