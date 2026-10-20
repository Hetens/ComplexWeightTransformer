#!/usr/bin/env bash
# Round four on UMass Unity: the controls three independent reviews asked for.
# Submit one arm per job, from a scratch-workspace checkout (home quota is tight):
#   sbatch --export=ALL,ARM=clock scripts/unity_round4.sbatch
#   sbatch --export=ALL,ARM=lr    scripts/unity_round4.sbatch
#   sbatch --export=ALL,ARM=relu  scripts/unity_round4.sbatch
#   sbatch --export=ALL,ARM=lrlow scripts/unity_round4.sbatch
#   sbatch --export=ALL,ARM=lrhigh scripts/unity_round4.sbatch
#   sbatch --export=ALL,ARM=clocktuned scripts/unity_round4.sbatch
#   sbatch --export=ALL,ARM=long scripts/unity_round4.sbatch
#   sbatch --export=ALL,ARM=unit scripts/unity_round4.sbatch
#   sbatch --export=ALL,ARM=clockunit scripts/unity_round4.sbatch   (then ARM=clockunitprobe)
# Optional LRS="1e-3" runs one learning rate of a training arm, to spread an arm over several GPUs;
# skip_done makes overlapping jobs skip runs that are already finished. Optional SEEDS="0 1 2" likewise.
#
#   clock  Re-run the clock ablation on the 20 round-three checkpoints with (a) planes fitted on
#          sequences disjoint from the scored ones, (b) an energy-matched control (PCs 3..k with at
#          least the clock plane's positional variance), and (c) exact match at lengths 16/24/32.
#          The PCs 3-4 control carries less variance by construction, so on its own it cannot show
#          that the clock directions matter more than any directions of equal size.
#          AS RUN (job 65858207): the clock plane holds 80-98% of the positional variance in every
#          checkpoint, so (b) is always "every positional direction except the clock" (PCs 3-32).
#   lr     The headline baseline was only ever trained at lr=2e-3, while every wider real model did
#          better at a lower rate. Train real+NoPE d160 and d224 (GELU, as committed) at 1e-3 and 5e-4,
#          so the comparison picks every model's best rate from the same grid.
#   relu   The committed real models use a GELU MLP; every tied model uses CReLU, a ReLU per stream.
#          Train real+NoPE with a ReLU MLP at d224 (parameter-matched) and d320 (width-matched) over the
#          same three rates, so the real-vs-tied comparison changes only the weight structure.
#
# Tags: lr arm -> unity_reverse_real_none_d{160,224}_wide-lr{1e3,5e4}_s*;
#       relu arm -> unity_reverse_real_none_d{224,320}_wide-relu-lr*_s*.
#
# FOOTPRINT: one GPU per arm on gpu-preempt, --requeue + skip_done, save_model=False for the
# training arms, so the only new files are result.json and logs.

#SBATCH --job-name=cplxw-r4
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm-r4-%x-%j.out
#SBATCH --requeue
#SBATCH --exclude=gpu058          # Blackwell (sm_120): the pinned cu124 torch has no kernels for it

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH"
ARM="${ARM:?set ARM=clock|lr|relu}"

module purge 2>/dev/null || true
module load cuda/12.4 2>/dev/null || module load cuda 2>/dev/null || true

echo "host=$(hostname) job=$SLURM_JOB_ID arm=$ARM gpu=${CUDA_VISIBLE_DEVICES:-none}"
uv sync --quiet
uv run python scripts/check_env.py
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

COMMON=(--seeds ${SEEDS:-0 1 2 3 4} --no-save-model --out-dir results --tasks reverse)

case "$ARM" in
  clock)
    uv run python -m experiments.clock_causal --match "clock_reverse_*" \
        --out ${CLOCK_OUT:-results/_figs/clock/clock_metrics_v2.json}
    ;;
  lr)
    for LR in ${LRS:-1e-3 5e-4}; do
      uv run python -m experiments.sweep "${COMMON[@]}" --core none --real-width-scan ${WIDTHS:-160 224} \
          --lr-real "$LR" --tag-note "lr${LR//[.-]/}"
    done
    ;;
  relu)
    for LR in ${LRS:-2e-3 1e-3 5e-4}; do
      uv run python -m experiments.sweep "${COMMON[@]}" --core none --real-width-scan 224 320 \
          --real-act relu --lr-real "$LR" --tag-note "relu-lr${LR//[.-]/}"
    done
    ;;
  lrlow)
    # The lr arm's best rate for the dense baseline was the grid's lowest (5e-4), so extend the grid
    # down for both sides of the headline comparison: complex d160 and dense real d224 (GELU).
    for LR in ${LRS:-2.5e-4 1.25e-4}; do
      uv run python -m experiments.sweep "${COMMON[@]}" --core pair \
          --lr-complex "$LR" --lr-real "$LR" --tag-note "lr${LR//[.-]/}"
    done
    ;;
  lrhigh)
    # complex d160 was best at the grid's top rate (2e-3); check the next rate up. matched_real_dim 0
    # drops the real half of the pair.
    for LR in ${LRS:-4e-3}; do
      uv run python -m experiments.sweep "${COMMON[@]}" --core pair --matched-real-dim 0 \
          --lr-complex "$LR" --tag-note "lr${LR//[.-]/}"
    done
    ;;
  clocktuned)
    # The round-three clock checkpoints include the dense baselines only at lr 2e-3, where they are
    # badly undertuned (0.41 vs 0.75 at their best rate, 2.5e-4). Retrain the tuned d224 baseline with
    # checkpoints and probe it, so the clock comparison is against a properly trained dense model.
    uv run python -m experiments.sweep --seeds ${SEEDS:-0 1 2 3 4} --save-model --out-dir results \
        --tasks reverse --tag-prefix clock --core none --real-width-scan 224 \
        --lr-real 2.5e-4 --tag-note lr25e4
    uv run python -m experiments.clock_causal --match "clock_reverse_real_none_d224_wide-lr25e4_*" \
        --out results/_figs/clock/clock_metrics_tuned.json
    ;;
  long)
    # The 30k-step control (results/long_*) trained the dense baseline at lr 2e-3, its worst rate.
    # Repeat it at the dense model's best 10k-step rate, 2.5e-4.
    uv run python -m experiments.sweep "${COMMON[@]}" --tag-prefix long --core none \
        --real-width-scan 224 --lr-real 2.5e-4 --tag-note lr25e4 --steps 30000
    ;;
  unit)
    # Dense models use torch's default nn.Linear init (weight variance 1/(3 fan_in)); the complex and
    # two-stream layers use 1/fan_in. Initialization scale moves the best learning rate, and learning-rate
    # tolerance is what separates the families, so retrain dense d224 with the complex layers' variance.
    for LR in ${LRS:-4e-3 2e-3 1e-3 5e-4 2.5e-4}; do
      uv run python -m experiments.sweep "${COMMON[@]}" --core none --real-width-scan 224 \
          --real-init unit --lr-real "$LR" --tag-note "unit-lr${LR//[.-]/}"
    done
    ;;
  clockunit)
    # The unit arm showed that dense d224 with the complex layers' init variance tolerates lr 2e-3.
    # Retrain it there with checkpoints, so the clock comparison can separate structure from init.
    uv run python -m experiments.sweep --seeds ${SEEDS:-0 1 2 3 4} --save-model --out-dir results \
        --tasks reverse --tag-prefix clock --core none --real-width-scan 224 \
        --real-init unit --lr-real 2e-3 --tag-note unit-lr2e3
    ;;
  clockunitprobe)
    uv run python -m experiments.clock_causal --match "clock_reverse_real_none_d224_wide-unit-lr2e3_*" \
        --out results/_figs/clock/clock_metrics_unit.json
    ;;
  *) echo "unknown ARM=$ARM"; exit 2 ;;
esac
echo "=== round four arm $ARM complete ==="
