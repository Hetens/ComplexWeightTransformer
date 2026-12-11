# Phase Without Position

**Can complex-valued transformer weights infer the `cos + i·sin` structure of RoPE, removing the need
for an explicit positional module?**

**Short answer: we found no sign of it, and the one large effect we saw came mostly from how the baseline
was trained.** With every model at one shared learning rate, complex+NoPE roughly doubled exact-match
length generalization on order reversal (0.86 vs 0.41 at 1.5x the training length, against a
parameter-matched real+NoPE model). Most of that gap was the baseline's learning rate and initialization,
not complex numbers.

## Results (reverse, exact match at length 24 = 1.5x the longest training input)

The numbers below come from the committed `results/`: `scripts/grid_stats.py` prints the grid statistics
and `scripts/paper_stats.py` the rest, except the p-values in the first and last table rows, which are
Welch tests on the same per-seed scores. Write-up: [`docs/lesswrong-draft.md`](docs/lesswrong-draft.md)
(the paper is kept outside the repo); the full running log is [`docs/results.md`](docs/results.md).

**The gap under five ways of training the dense baseline** (real+NoPE width 224, 3.02M params, vs
complex+NoPE 160 complex = 320 real coordinates, 3.09M params). Separate comparisons, not cumulative.
Mean ± standard deviation over 5 seeds, except the dense model in the last row (3 seeds). Gaps are computed
from unrounded means, so they can differ by 0.01 from the rounded columns:

| dense baseline trained with | steps | dense | complex | gap | Welch p |
|---|---|---|---|---|---|
| shared lr 2e-3, default torch init | 10k | 0.41 ± 0.08 | 0.86 ± 0.02 | 0.45 | 0.0002 |
| its best lr (2.5e-4), default init | 10k | 0.75 ± 0.07 | 0.86 ± 0.02 | 0.10 | 0.03 |
| shared lr 2e-3, matched init (Gaussian, variance 1/fan_in) | 10k | 0.80 ± 0.11 | 0.86 ± 0.02 | 0.05 | 0.34 |
| its best lr, default init | 30k | 0.88 ± 0.04 | 0.88 ± 0.04 | 0.01 | 0.81 |
| shared lr, default init | 30k | 0.44 ± 0.11 (3 seeds) | 0.88 ± 0.04 | 0.44 | 0.01 |

- **New seeds agree.** At the learning rates already chosen, seeds 5–9 again put complex ahead of the dense
  model at its best learning rate (gap 0.13, p = 0.004; all ten seeds 0.12, p = 0.0002) and not
  significantly ahead of the dense model with matched init (gap 0.03, p = 0.52; all ten seeds 0.04,
  p = 0.21).
- **Initialization explains the learning-rate sensitivity.** PyTorch's default `nn.Linear` init gives
  weight variance 1/(3 fan_in); the complex layers use 1/fan_in. With the larger init the dense model
  scores 0.78–0.80 from 5e-4 to 2e-3 instead of collapsing to 0.41 at 2e-3.
- **Complex arithmetic is not needed at 10k steps.** A block-diagonal layout `[[A,0],[0,B]]` with the
  same width, parameters and init scale scores 0.83 and is as insensitive to the learning rate;
  split-complex scores 0.85, dual 0.75. At 30k steps at the same lr (untuned) it drops to 0.70 ± 0.12
  while complex reaches 0.88 (p = 0.03); re-spacing its clock restores 0.92.
- **Relative update size explains only part of the learning-rate and init effects.** A grid of init-variance multipliers
  c ∈ {1/9, 1/3, 1, 3} × five learning rates × three tasks (495 runs, `scripts/grid_stats.py`): accuracy
  is not a function of lr/√c (nested F-test p ≤ 0.03 for every model on reverse); at equal fit to the
  training lengths, reverse@24 spans 0.16–0.84 for dense; PyTorch's uniform default behaves like a
  Gaussian of the same variance; which layer type is ahead depends on the cell and the task.
- **A positional "clock".** In every reverse checkpoint probed, the position-averaged hidden state traces
  a curve whose angle grows with position over the training range and then flattens; most errors fall on
  the flattened positions. How much a model depends on it differs by training setup, not by layer type.
- **Re-spacing the clock repairs every model.** At inference, moving the input clock of a longer input
  back into the trained range (two dimensions of the hidden state, one block, no retraining) lifts every
  model type to 0.92–0.94 at length 24, including the 0.40 shared-lr baseline; 29 of 30 checkpoints also
  improve at length 32. A same-size edit in other directions does nothing, and extrapolating the clock
  hurts (`experiments/clock_steer.py`). This is a small-scale version of the positional-vector
  interpolation of Dong et al. (NeurIPS 2024).
- **The same holds for a published layer in larger language models.** In 36.2M-parameter models (40.4M for
  the full dense one) trained on 197M FineWeb-Edu tokens, CRoPE's complex-tied attention beats its half-width baseline by 0.03–0.04 nats, but a
  block-diagonal layer with the same parameters and no complex arithmetic matches CRoPE within 0.005
  (`experiments/lm_crope.py`, 48 runs).
- **No phase structure in the weights.** Pooled query/key weight phases are as uniform as at
  initialization (1 of 72 tests at p < 0.05). RoPE models pass the test too, so it only rules out
  rotations stored directly in the weights.
- **Seven of eight pre-registered predictions failed** ([`docs/hypothesis.md`](docs/hypothesis.md)).

Earlier versions of this README reported the shared-learning-rate comparison as the main result; that
history is kept in [`docs/results.md`](docs/results.md).

## Play with it

An interactive companion runs the trained `reverse` checkpoints in the browser, with no server:
<https://web-one-theta-88.vercel.app/>. It covers the length-generalization result, the fractional
positional code of the mechanism section, and the randomization test behind it. Every number on the
page that is not labelled as coming from the paper is computed live by the checkpoints themselves.
Source and rebuild instructions in [`web/`](web/README.md).

## What this is

Capability-first study comparing **complex-NoPE** transformers against **real+RoPE**, **real+NoPE**,
and **real+learned-PE** baselines on positional benchmarks (synthetic algorithmic tasks, needle/passkey
retrieval, length generalization), with a mechanistic phase probe and a pre-registered hypothesis
(`docs/hypothesis.md`). Knowledge base: [`docs/`](docs/).

## Setup (uv)

```bash
uv sync                 # create venv + install (torch cu124, marimo, plotly, ...)
uv run pytest           # gradcheck + R^2-equivalence tests for complex layers
bash scripts/smoke_test.sh   # tiny GPU/CPU sanity run
```

## Run experiments

```bash
uv run python -m experiments.train --field complex --pe none --task reverse   # one condition
uv run python -m experiments.sweep --tasks reverse copy --seeds 0 1 2          # comparison matrix
uv run python -m experiments.stats                                              # stats behind the tables
uv run marimo edit notebooks/03_analysis.py                                     # interactive plotly dashboard
sbatch scripts/unity_sweep.sbatch                                              # full run on a Unity A100
```

Round two (all default off, so the commands above reproduce round one unchanged):

```bash
# weight-tying ablation: same width, same params, only the sharing pattern changes
uv run python -m experiments.sweep --tasks reverse --core none --algebras split dual diag
# real width scan, and the lower learning rates the widest baselines need to train at all
uv run python -m experiments.sweep --tasks reverse --core none --real-width-scan 320 448 640
uv run python -m experiments.sweep --tasks reverse --core none --real-width-scan 448 640 \
    --lr-real 5e-4 --tag-note lr5e4
# offset-law tasks; re-score committed checkpoints at longer haystacks; activation-level probe
uv run python -m experiments.sweep --tasks revskip skipcopy --core pair
uv run python -m experiments.reeval --match "unity_needle_*_none_*" --lengths 256 512 1024
uv run python -m experiments.activation_probe --lengths 16 24 32 48 64
```

## Layout

| Path | Purpose |
|---|---|
| `complexnn/` | reusable complex-valued layers, attention, models, init; real PE baselines |
| `experiments/` | configs (tyro), data generators, `train.py`, `sweep.py`, `stats.py`, `reeval.py` (re-score committed checkpoints at new lengths), `phase_probe.py` (weight-level), `activation_probe.py` (residual-stream level) |
| `notebooks/` | marimo + plotly analysis dashboards |
| `scripts/` | `smoke_test.sh` (local GTX 1050), Unity SLURM sbatch scripts: `unity_sweep` / `unity_ablation` (round one), `unity_followup` / `unity_width_lr` / `unity_complex_lr` (round two) |
| `docs/` | persistent knowledge base + results writeup |
| `results/` | sweep metric JSONs and probe metrics (committed); checkpoints/figures gitignored |

Round four (learning-rate grids, ReLU baselines, matched init, 30k-step controls, clock probes) is in
`scripts/unity_round4.sbatch`; `scripts/paper_stats.py` prints every statistic in the paper and
`scripts/make_paper_figs.py` draws its figures into a local, untracked `paper/figs/`.

## Compute

Local **GTX 1050 (4 GB)** for smoke tests; **UMass Unity A100 (32 GB)** via SLURM for real runs.
One config switches between them.
