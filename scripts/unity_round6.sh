#!/usr/bin/env bash
# Round six on UMass Unity: the three directions the impact review asked for (run from the scratch checkout).
#
#   A  init-scale x learning-rate grid. Dense d224 (Gaussian init, variance c/fan_in, plus torch's
#      uniform default), block-diagonal d160 and complex d160 (their standard init times sqrt(c)), over
#      lr 2.5e-4..4e-3, on reverse, copy and skipcopy, seeds 0-2. Every run also records a held-out
#      in-distribution loss (result.json id_eval), so out-of-length accuracy can be compared at equal
#      training-length fit. Tags: pd_{task}_..._{note}-c{c}-lr{lr}_s{seed}.
#   B  CRoPE audit (experiments.lm_crope): 40M-parameter RoPE language models on 197M FineWeb-Edu tokens.
#      Attention dense / crope / diag / half x init torch / unit x lr 7.5e-4, 1.5e-3, 3e-3 x seeds 0-1.
#      A CPU job tokenizes the data first; the GPU jobs wait on it. Tags: lm_{attn}_{init}_lr*_s*.
#   C  Clock steering (experiments.clock_steer) on the 43 saved reverse checkpoints (clock_*, long_*).
#
# One job per (task, model, init scale) for A, per (attn, init) for B. gpu-preempt with --requeue;
# skip_done (A) and the result.json check (B) make a requeued job resume.
set -euo pipefail
ENV='export PATH=$HOME/.local/bin:$PATH; module load cuda/12.4 2>/dev/null || true; export WANDB_MODE=disabled PYTHONUNBUFFERED=1;'
sub() {  # name, time, extra sbatch args, command
  sbatch --parsable --job-name="cplxw-r6-$1" --partition=gpu-preempt --gres=gpu:1 --cpus-per-task=4 \
    --mem=16G --time="$2" --requeue --exclude=gpu058 --output=results/slurm-r6-%x-%j.out $3 --wrap "$ENV $4"
}
LRS="2.5e-4 5e-4 1e-3 2e-3 4e-3"
SW='uv run python -m experiments.sweep --no-save-model --out-dir results --seeds 0 1 2 --tag-prefix pd'

# ---- A
for task in reverse copy skipcopy; do
  for c in 1/9 1/3 1 3; do
    s=$(python3 -c "print(round(($c)**0.5, 6))"); cn=${c/\//o}
    loop() { echo "for LR in $LRS; do $SW --tasks $task --init-scale $s $1 --tag-note $2-c$cn-lr\$(echo \$LR | tr -d .-); done"; }
    sub "A-$task-dense-c$cn" 5:00:00 "" "$(loop '--core none --real-width-scan 224 --real-init unit --lr-real $LR' unit)"
    if [ "$c" != 1/9 ]; then
      sub "A-$task-diag-c$cn" 5:00:00 "" "$(loop '--core none --algebras diag --lr-complex $LR' diag)"
      sub "A-$task-cplx-c$cn" 5:00:00 "" "$(loop '--core pair --matched-real-dim 0 --lr-complex $LR' cplx)"
    fi
  done
  sub "A-$task-dense-torch" 5:00:00 "" \
    "for LR in $LRS; do $SW --tasks $task --core none --real-width-scan 224 --lr-real \$LR --tag-note torch-lr\$(echo \$LR | tr -d .-); done"
done

# ---- C
sub C-steer 4:00:00 "" "uv run python -m experiments.clock_steer --match 'clock_reverse_*' 'long_reverse_*' --out results/_figs/clock/clock_steer.json"

# ---- B
PREP=$(sbatch --parsable --job-name=cplxw-r6-B-prep --partition=cpu --cpus-per-task=8 --mem=32G --time=3:00:00 \
  --output=results/slurm-r6-%x-%j.out --wrap "$ENV uv run --with huggingface_hub --with pyarrow --with tiktoken python scripts/prep_fineweb.py --out data/fineweb_edu")
for attn in dense crope diag half; do
  for init in torch unit; do
    sub "B-$attn-$init" 10:00:00 "--dependency=afterok:$PREP --constraint=bf16" \
      "for LR in 7.5e-4 1.5e-3 3e-3; do for S in 0 1; do uv run python -m experiments.lm_crope --attn $attn --init $init --lr \$LR --seed \$S --tag-prefix lm; done; done"
  done
done
echo "submitted round six"
