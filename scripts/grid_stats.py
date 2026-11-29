"""Init-scale x learning-rate grid (results/pd_*, scripts/unity_round7.sh arm A): statistics and figure.

    PYTHONPATH=. uv run python scripts/grid_stats.py            # prints tables, writes paper/figs/fig_grid.*

Every cell is (task, model, init scale c, learning rate lr) with three seeds. c multiplies the variance of
every block linear weight (std by sqrt(c)); c = 1 is each family's standard rule (Gaussian 1/fan_in for
dense "unit", the complex and block-diagonal layers' own rules). The dense model at PyTorch's default
(uniform, variance 1/(3 fan_in)) is a separate row, comparable in variance to c = 1/3.

Questions, in order:
  1. Range: how much does out-of-length exact match move across the grid, among cells that fit the
     training lengths (held-out in-distribution exact match >= FIT)?
  2. One effect or two: Adam's update size is set by lr, the weight scale by sqrt(c), so if learning rate
     and initialization act only through the relative update size, accuracy depends on u = lr / sqrt(c)
     alone. Compare a quadratic fit in log u (1D) with a quadratic fit in (log lr, log c) (2D).
  3. Ranking: in how many shared (c, lr) cells does each layer type beat the dense one?
"""

from __future__ import annotations

import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

TEST_L = {"reverse": "24", "copy": "32", "skipcopy": "24"}
FIT = 0.99
MODELS = ("dense", "diag", "cplx")
LABEL = {"dense": "dense 224", "diag": "block-diagonal", "cplx": "complex", "torch": "dense 224, default init"}
C_OF = {"c1o9": 1 / 9, "c1o3": 1 / 3, "c1": 1.0, "c3": 3.0}
LR_OF = {"25e4": 2.5e-4, "5e4": 5e-4, "1e3": 1e-3, "2e3": 2e-3, "4e3": 4e-3}
TAG = re.compile(r"pd_(?P<task>[a-z]+)_.*-(?P<model>unit|diag|cplx|torch)-(?:(?P<c>c1o9|c1o3|c1|c3)-)?lr(?P<lr>\w+)_s(?P<seed>\d)$")


def load(results_dir: str = "results"):
    cells = defaultdict(lambda: {"acc": [], "fit": [], "idloss": []})
    for f in glob.glob(str(Path(results_dir) / "pd_*" / "result.json")):
        m = TAG.match(Path(f).parent.name)
        if not m:
            continue
        r = json.loads(Path(f).read_text())
        model = {"unit": "dense"}.get(m["model"], m["model"])
        c = C_OF[m["c"]] if m["c"] else 0.0  # 0.0 marks the default (torch) init
        key = (m["task"], model, c, LR_OF[m["lr"]])
        cells[key]["acc"].append(r["evals"][TEST_L[m["task"]]]["seq_acc"])
        cells[key]["fit"].append(r["id_eval"]["seq_acc"])
        cells[key]["idloss"].append(r["id_eval"]["loss"])
    return {k: {kk: np.array(v) for kk, v in d.items()} for k, d in cells.items()}


def r2(X: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return 1 - res.var() / y.var() if y.var() > 0 else float("nan")


def main(results_dir: str = "results", fig_out: str = "paper/figs/fig_grid") -> None:
    cells = load(results_dir)
    n = sum(len(v["acc"]) for v in cells.values())
    print(f"{len(cells)} cells, {n} runs")
    for task in TEST_L:
        print(f"\n== {task} @ {TEST_L[task]}  (mean over 3 seeds; '*' = some seed fits < {FIT})")
        for model in MODELS + ("torch",):
            row = {k: v for k, v in cells.items() if k[0] == task and k[1] == model}
            if not row:
                continue
            cs = sorted({k[2] for k in row})
            lrs = sorted({k[3] for k in row})
            print(f"  {LABEL[model]}")
            print("    c \\ lr   " + "  ".join(f"{lr:>7g}" for lr in lrs))
            for c in cs:
                vals = []
                for lr in lrs:
                    v = row.get((task, model, c, lr))
                    vals.append("    --  " if v is None else f"{v['acc'].mean():6.2f}{'*' if v['fit'].min() < FIT else ' '} ")
                print(f"    {('torch' if c == 0 else f'{c:.3g}'):8s} " + " ".join(vals))
            fit = [d["acc"].mean() for d in row.values() if d["fit"].min() >= FIT]
            if fit:
                print(f"    fitted cells: {len(fit)}/{len(row)}; exact match range {min(fit):.2f}-{max(fit):.2f}")

        print("  one effect or two (fitted cells, quadratic fits of cell means; n = cells)")
        for model in MODELS:
            pts = [(c, lr, d["acc"].mean()) for (t, mm, c, lr), d in cells.items()
                   if t == task and mm == model and d["fit"].min() >= FIT]
            if len(pts) < 8:
                continue
            c, lr, y = map(np.array, zip(*pts))
            u, a, b = np.log(lr / np.sqrt(c)), np.log(lr), np.log(c)
            one = np.c_[np.ones_like(u), u, u ** 2]
            two = np.c_[np.ones_like(a), a, b, a ** 2, b ** 2, a * b]
            lin = np.c_[np.ones_like(a), a, b]
            beta, *_ = np.linalg.lstsq(lin, y, rcond=None)
            # The 1D model is nested in the 2D one (u = log lr - log c / 2), so an F-test compares them.
            rss1 = len(y) * (1 - r2(one, y)) * y.var()
            rss2 = len(y) * (1 - r2(two, y)) * y.var()
            df1, df2 = two.shape[1] - one.shape[1], len(y) - two.shape[1]
            F = (rss1 - rss2) / df1 / (rss2 / df2)
            p = stats.f.sf(F, df1, df2)
            print(f"    {LABEL[model]:16s} n={len(y):2d}  R2 in lr/sqrt(c): {r2(one, y):.2f}   "
                  f"R2 in (lr, c): {r2(two, y):.2f}   F-test 2D vs 1D p={p:.3g}   linear slopes d/dlog lr {beta[1]:+.3f}, "
                  f"d/dlog c {beta[2]:+.3f} (one effect predicts c-slope = -lr-slope/2 = {-beta[1] / 2:+.3f})")

        print("  ranking in shared (c, lr) cells, both fitted: layer beats dense (mean over seeds)")
        for model in ("diag", "cplx"):
            shared = [(k, d, cells.get((task, "dense", k[2], k[3]))) for k, d in cells.items()
                      if k[0] == task and k[1] == model]
            shared = [(k, d, e) for k, d, e in shared if e is not None and d["fit"].min() >= FIT and e["fit"].min() >= FIT]
            if shared:
                wins = sum(d["acc"].mean() > e["acc"].mean() for _, d, e in shared)
                gaps = [d["acc"].mean() - e["acc"].mean() for _, d, e in shared]
                print(f"    {LABEL[model]:16s} wins {wins}/{len(shared)} cells; gap range {min(gaps):+.2f} to {max(gaps):+.2f}")
        best = {}
        for model in MODELS + ("torch",):
            row = [(d["acc"].mean(), k) for k, d in cells.items() if k[0] == task and k[1] == model]
            if row:
                best[model] = max(row)
                print(f"    best {LABEL[model]:24s} {best[model][0]:.2f} at c={best[model][1][2] or float('nan'):.3g}, lr={best[model][1][3]:g}")

    _figure(cells, fig_out)


def _figure(cells, out: str) -> None:
    import matplotlib.pyplot as plt

    from scripts.make_paper_figs import GRID, INK, INK2, _style_axis

    CLAB = {1 / 9: "c = 1/9", 1 / 3: "c = 1/3", 1.0: "c = 1", 3.0: "c = 3"}
    colors = {1 / 9: "#9ec5f0", 1 / 3: "#5a9be0", 1.0: "#2a78d6", 3.0: "#123f78"}
    fig, axes = plt.subplots(3, 3, figsize=(6.5, 5.4), sharex=True, sharey="row")
    for i, task in enumerate(TEST_L):
        for j, model in enumerate(MODELS):
            ax = axes[i, j]
            for c, col in colors.items():
                pts = sorted((lr / np.sqrt(c), d["acc"].mean(), d["fit"].min() >= FIT)
                             for (t, mm, cc, lr), d in cells.items() if t == task and mm == model and cc == c)
                if not pts:
                    continue
                x, y, ok = map(np.array, zip(*pts))
                ax.plot(x, y, color=col, linewidth=1.1, marker="o", markersize=3, label=CLAB[c])
                ax.scatter(x[~ok], y[~ok], s=26, facecolors="none", edgecolors="#d1495b", linewidths=0.9, zorder=4)
            if model == "dense":
                pts = sorted((lr / np.sqrt(1 / 3), d["acc"].mean()) for (t, mm, cc, lr), d in cells.items()
                             if t == task and mm == "torch")
                if pts:
                    x, y = map(np.array, zip(*pts))
                    ax.plot(x, y, color="#eda100", linewidth=1.1, linestyle=(0, (3, 1.5)), marker="D",
                            markersize=2.6, label="default init (as c = 1/3)")
            ax.set_xscale("log")
            if i == 0:
                ax.set_title(LABEL[model], color=INK, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{task} @ {TEST_L[task]}")
            _style_axis(ax)
            ax.grid(axis="x", color=GRID, linewidth=0.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], marker="o", markersize=5, markerfacecolor="none", markeredgecolor="#d1495b",
                          linewidth=0))
    labels.append("a seed misfits the training lengths")
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05),
               labelcolor=INK2, fontsize=6.6)
    fig.supxlabel(r"learning rate / $\sqrt{c}$  (relative update size)", fontsize=8, color=INK2, y=0.065)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out + ".pdf", metadata={"CreationDate": None})
    fig.savefig(out + ".png", metadata={"Software": None})
    print(f"wrote {out}.pdf/.png")


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
