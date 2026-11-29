#!/bin/bash
# Generic array worker for round seven (scripts/unity_round7.sh). Runs line $SLURM_ARRAY_TASK_ID of the
# task file given as $1. Each line is one self-contained shell command. The sweep's skip_done makes a
# requeued (preempted) task resume from the seeds it has not finished.
#
# Resource sizing, measured on round six (sacct, jobs 66153323-66153325): peak RSS 1.0-1.5 GB; wall time
# per 10k-step reverse run 6 min (dense d224), 13 min (block-diagonal d160), 18.5 min (complex d160).
# Models are 3M parameters, so GPU memory is well under 2 GB: gpu-preempt, any GPU (torch cu124 still
# ships kernels for Pascal and Volta, but unconstrained tasks landed on Maxwell TITAN X cards, which would
# be slow; sm_75 keeps Turing or newer). --time is set per array by the submit script at ~2x the estimate.
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --requeue
#SBATCH --exclude=gpu058
#SBATCH --constraint=sm_75
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH WANDB_MODE=disabled PYTHONUNBUFFERED=1
module load cuda/12.4 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
CMD=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
echo "task ${SLURM_ARRAY_TASK_ID}: $CMD"
eval "$CMD"
