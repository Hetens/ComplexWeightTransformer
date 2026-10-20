#!/usr/bin/env bash
# Round five on UMass Unity: the confirmatory replication (run from the scratch-workspace checkout).
#
# Every learning rate in the paper's tuned comparisons was chosen on seeds 0-4 and the same metric that was
# then compared. This trains five NEW seeds (5-9) of the four key models at the learning rates already
# chosen, so nothing is selected on them (results/conf_*), plus block-diagonal at 4e-3, the one grid whose
# best rate sat at the top edge (results/unity_reverse_complex_none_d160_diag-lr4e3_*).
# scripts/paper_stats.py section 9 reads both. One GPU job per (model, seed); as run on 2026-10-20.
set -euo pipefail
W='export PATH=$HOME/.local/bin:$PATH; module load cuda/12.4 2>/dev/null || true; export WANDB_MODE=disabled PYTHONUNBUFFERED=1; uv run python -m experiments.sweep --no-save-model --out-dir results --tasks reverse'
sub() { sbatch --parsable --job-name="cplxw-r5-$1" --partition=gpu-preempt --gres=gpu:1 --cpus-per-task=4 \
          --mem=12G --time=3:00:00 --requeue --exclude=gpu058 --output=results/slurm-r5-%x-%j.out --wrap "$W $2"; }
for s in 5 6 7 8 9; do
  sub "cx$s" "--seeds $s --tag-prefix conf --core pair --matched-real-dim 0 --lr-complex 2e-3"
  sub "dd$s" "--seeds $s --tag-prefix conf --core none --real-width-scan 224 --lr-real 2.5e-4 --tag-note lr25e4"
  sub "du$s" "--seeds $s --tag-prefix conf --core none --real-width-scan 224 --real-init unit --lr-real 2e-3 --tag-note unit-lr2e3"
  sub "dg$s" "--seeds $s --tag-prefix conf --core none --algebras diag --lr-complex 2e-3"
done
sub dg4e3 "--seeds 0 1 2 3 4 --core none --algebras diag --lr-complex 4e-3 --tag-note lr4e3"
