"""Static paper figures (PDF + PNG preview) from the multi-seed sweep results.

    uv run python scripts/make_paper_figs.py            # -> paper/figs/*.pdf + *.png

Fig 1  seq-acc vs eval length, one panel per task, mean over seeds with +/- std band.
Fig 2  per-seed exact-match dots at the decision lengths (reverse @24, copy @32): the honest
       view of the reverse gap's tightness and the copy extrapolation bimodality.

Color follows the entity (condition); the d224 param-matched real baselines reuse their entity's
hue with a dashed line, and the learn_imag ablation reuses the complex hue with a dotted line, so
capacity/ablation variants never read as new conditions. Palette is the validated 5-slot
categorical set (dataviz reference palette, checked on a white surface).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.lines import Line2D

from experiments.analysis import load_results

# entity -> (label, hex, dash) ; fixed assignment, never cycled
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = {
    ("complex+none", 160): ("complex", "#2a78d6", "-"),
    ("complex+none-noimag", 160): ("complex, no learnable input phase", "#2a78d6", (0, (0.01, 3.0))),
    ("complex+rope", 160): ("complex, RoPE", "#1baf7a", "-"),
    ("real+none", 160): ("dense real, width 160", "#eda100", "-"),
    ("real+none", 224): ("dense real, width 224 (same params)", "#eda100", (0, (3.4, 1.5))),
    ("real+rope", 160): ("dense real, width 160, RoPE", "#008300", "-"),
    ("real+rope", 224): ("dense real, width 224, RoPE", "#008300", (0, (3.4, 1.5))),
    ("real+learned", 160): ("dense real, width 160, learned PE", "#4a3aa7", "-"),
}
TASK_ORDER = ("reverse", "copy", "sort", "needle")
TRAIN_MAX = 16
CANONICAL_LR = 2e-3

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": BASE, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.labelcolor": INK2, "figure.dpi": 200, "savefig.bbox": "tight",
})


def _line_only(handle):
    """A marker-free copy of a plot handle, for legends.

    The legend handle is ~2-3 dash cycles long. Matplotlib centres the marker inside it, which lands
    on the gap and makes a dashed entry read as solid: the very entry whose only job is to tell the
    reader that this series is dashed."""
    from matplotlib.lines import Line2D
    # get_linestyle() returns the *style string* ("--") for a custom dash tuple and drops the pattern,
    # which silently collapses every dashed series in the legend onto one generic dash. The pattern in
    # force lives in _dash_pattern as (offset, onoffseq); copy that so the legend shows what was drawn.
    out = Line2D([], [], color=handle.get_color(), linewidth=handle.get_linewidth(),
                 dash_capstyle=handle.get_dash_capstyle())
    offset, seq = handle._dash_pattern
    out.set_linestyle("-" if seq is None else (offset, tuple(seq)))
    return out


def _style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def fig_acc_vs_length(df, metric: str = "seq_acc"):
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.6), sharey=True)
    for ax, task in zip(axes.flat, TASK_ORDER):
        # the needle re-evaluations at 256-1024 belong to their own figure (fig_needle_long)
        d = df[(df.task == task) & (df.length <= 128)]
        for (cond, dim), (label, color, dash) in SERIES.items():
            g = (d[(d.cond == cond) & (d.dim == dim)]
                 .groupby("length")[metric].agg(["mean", "std"]).reset_index())
            if not len(g):
                continue
            ax.plot(g.length, g["mean"], color=color, linestyle=dash, linewidth=1.4,
                    marker="o", markersize=2.6, label=label, dash_capstyle="round")
            ax.fill_between(g.length, g["mean"] - g["std"].fillna(0),
                            g["mean"] + g["std"].fillna(0), color=color, alpha=0.12, linewidth=0)
        ax.axvline(TRAIN_MAX, color=BASE, linewidth=0.8, linestyle=(0, (2, 2)))
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 24, 32, 48, 64, 96, 128])
        ax.set_xticklabels(["16", "24", "32", "48", "64", "96", "128"])
        ax.minorticks_off()
        ax.set_ylim(-0.02, 1.05)
        ax.set_title(task, color=INK, fontweight="bold")
        _style_axis(ax)
    axes[0, 0].text(TRAIN_MAX * 1.04, 0.06, "train max", color=MUTED, fontsize=6.5, rotation=90)
    for ax in axes[1, :]:
        ax.set_xlabel("test length")
    for ax in axes[:, 0]:
        ax.set_ylabel("exact match")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles = [_line_only(h) for h in handles]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.06), labelcolor=INK2, handlelength=3.6)
    fig.tight_layout(h_pad=1.2)
    return fig


def fig_per_seed(df):
    """Per-seed dots at the decision lengths: reverse @24 (the surviving gap, tight seeds)
    and copy @32 (large seed variance in every NoPE condition)."""
    panels = [("reverse", 24), ("copy", 32)]
    order = list(SERIES.items())
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharex=True)
    rng = np.random.default_rng(0)
    for ax, (task, L) in zip(axes, panels):
        d = df[(df.task == task) & (df.length == L)]
        ylabels = []
        for i, ((cond, dim), (label, color, dash)) in enumerate(order):
            v = d[(d.cond == cond) & (d.dim == dim)].seq_acc.values
            y = len(order) - 1 - i
            jitter = rng.uniform(-0.14, 0.14, size=len(v))
            ax.scatter(v, np.full_like(v, float(y)) + jitter, s=14, color=color, zorder=3,
                       edgecolors="white", linewidths=0.5)
            ax.scatter([v.mean()], [y], marker="|", s=130, color=INK, zorder=4, linewidths=1.2)
            ylabels.append(label)
        ax.set_yticks(range(len(order) - 1, -1, -1))
        ax.set_yticklabels(ylabels, fontsize=7)
        ax.set_xlim(-0.04, 1.04)
        ax.set_title(f"{task} @ L={L}", color=INK, fontweight="bold")
        _style_axis(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    fig.supxlabel("exact-match accuracy (dots = seeds, bar = mean)", fontsize=8, color=INK2)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ follow-up round (2026-07-26)
ALG_LABEL = {
    "complex+none": ("complex  [[A,-B],[B,A]]", "#2a78d6"),
    "complex+none-split": ("split-complex  [[A,B],[B,A]]", "#7b5bd6"),
    "complex+none-diag": ("block-diagonal  [[A,0],[0,B]]", "#d1495b"),
    "complex+none-dual": ("dual  [[A,0],[B,A]]", "#c0499a"),
}


def fig_mechanism(df, L: int = 24):
    """The two arms that ask *why* reverse wins, side by side.

    Left: every two-channel tying at identical width (320) and identical parameters (3.09M), so any
    spread is attributable to the sharing pattern alone. Right: the real quality-vs-width curve, which
    asks whether an unconstrained real model can buy the same accuracy at any budget we swept.
    """
    d_all = df[(df.task == "reverse") & (df.length == L) & (df.real_act == "gelu")]
    # left panel and the complex reference: the canonical lr only, the same five seeds as the tables.
    # Only the real width scan (right) picks a best lr per width, and it reads d_all for that.
    d = d_all[d_all.lr == CANONICAL_LR]
    algs = [(k, v) for k, v in ALG_LABEL.items() if len(d[(d.cond == k) & (d.dim == 160)])]
    wide = sorted(x for x in d[d.cond == "real+none"].dim.unique())
    if len(algs) < 2 and len(wide) < 3:
        return None

    # Two panels that each need their own y-axis furniture: the left one has long tying labels, the
    # right one a y-axis title. At the default wspace they collide, so give the pair explicit room.
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), gridspec_kw={"wspace": 0.40})
    rng = np.random.default_rng(0)

    ax = axes[0]
    # the same-parameter dense baseline at ITS best learning rate, not the shared one (0.75 vs 0.41)
    b224 = d_all[(d_all.cond == "real+none") & (d_all.dim == 224) & d_all.converged]
    best_lr = b224.groupby("lr").seq_acc.mean().idxmax() if len(b224) else None
    base = b224[b224.lr == best_lr].seq_acc.values if best_lr is not None else np.array([])
    for i, (cond, (label, color)) in enumerate(algs):
        v = d[(d.cond == cond) & (d.dim == 160)].seq_acc.values
        y = len(algs) - 1 - i
        ax.scatter(v, np.full_like(v, float(y)) + rng.uniform(-0.13, 0.13, len(v)), s=16,
                   color=color, zorder=3, edgecolors="white", linewidths=0.5)
        ax.scatter([v.mean()], [y], marker="|", s=140, color=INK, zorder=4, linewidths=1.2)
    # The two dense baselines, both at their own best learning rate: default init (dashed) and the
    # two-stream layers' init variance (dotted). A legend in the empty left half; inline labels collided
    # with the dual layout's points.
    if len(base):
        ax.axvline(base.mean(), color="#eda100", linewidth=1.2, linestyle=(0, (4, 2)), zorder=2,
                   label="default init")
    u224 = d_all[(d_all.cond == "real+none-unitinit") & (d_all.dim == 224) & d_all.converged]
    if len(u224):
        ulr = u224.groupby("lr").seq_acc.mean().idxmax()
        ax.axvline(u224[u224.lr == ulr].seq_acc.mean(), color="#12876f", linewidth=1.3,
                   linestyle=(0, (1, 1.2)), zorder=2, label="matched init")
    if len(base) or len(u224):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=6.0,
                  labelcolor=INK2, handlelength=2.2, title="dense, width 224, each at its best lr",
                  title_fontsize=6.0)
    ax.set_ylim(-0.6, len(algs) - 0.4)
    ax.set_yticks(range(len(algs) - 1, -1, -1))
    ax.set_yticklabels([lab for _, (lab, _) in algs], fontsize=6.8)
    ax.set_xlim(0.55, 1.0)
    ax.set_xlabel(f"exact match at length {L}")
    ax.set_title("two-stream layouts (width and params fixed)", color=INK, fontweight="bold", fontsize=8)
    _style_axis(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    # Converged runs only, and the *best-tuned* learning rate per width, matching experiments/stats.py.
    # Two separate traps live here: lr=2e-3 was tuned at d160 and diverges at the widest baselines, so
    # plotting unconverged runs would draw an optimization failure as a capability curve; and pooling
    # across learning rates would average a tuned baseline with an untuned one. A baseline is compared
    # at its best, not at the rate that happens to flatter the method.
    rw = d_all[(d_all.cond == "real+none") & d_all.converged]
    rw_all = rw  # converged runs only; used below to detect widths that blew up at the base lr
    per_lr = (rw.groupby(["dim", "lr"])
              .agg(acc=("seq_acc", "mean"), sd=("seq_acc", "std"), n=("seq_acc", "size"),
                   params=("params", "mean")).reset_index())
    g = (per_lr.sort_values("acc").groupby("dim", as_index=False).last().sort_values("params"))
    ax.errorbar(g.params / 1e6, g.acc, yerr=g.sd.fillna(0), color="#eda100", marker="o",
                markersize=3.2, linewidth=1.4, capsize=2)
    # Log x: the swept widths are spaced almost exactly 2x apart in parameters (1.54, 3.02, 6.16,
    # 12.06, 24.61 M), so a linear axis crushes d160 and d224 together and their labels overlap. The
    # claims in the text are ratios ("~4x the parameters") and a log axis is what makes those legible.
    ax.set_xscale("log")
    # Name each width on the axis rather than beside its point. Floating labels collided with the
    # error bars at the low end and with the complex reference line at the high end.
    ax.set_xticks(list(g.params / 1e6), minor=False)
    ax.set_xticklabels([f"width {int(r.dim)}\n{r.params / 1e6:.1f}M" for r in g.itertuples()],
                       fontsize=5.8)
    ax.set_xticks([], minor=True)
    ax.tick_params(axis="x", length=0)

    # The convergence gate, drawn. Every width has *some* learning rate that converges, so plotting
    # best-lr-per-width alone hides the failure the gate exists to catch. Mark the widest baseline at
    # the rate tuned for d160, where all five seeds diverged: that point is a training failure, and
    # scoring it as a capability limit is what would have manufactured support for our hypothesis.
    # (The widest model diverged at the shared lr 2e-3; that is reported in the text, not drawn, so the
    # figure shows only each width's best-tuned result.)
    c = d[(d.cond == "complex+none") & (d.dim == 160)]
    if len(c):
        ax.axhline(c.seq_acc.mean(), color="#2a78d6", linewidth=1.3, zorder=2)
        # Anchor left, not right: the right end of this line is exactly where d640 lands, and the
        # label was printing over its marker and error bar.
        ax.text(g.params.min() / 1e6, c.seq_acc.mean() + 0.035, "complex, 3.09M",
                fontsize=6.2, color="#2a78d6", ha="left", va="bottom")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("dense model parameters (M)")
    ax.set_ylabel(f"exact match at length {L}")
    # Round-four control: the same scan with a ReLU MLP, which is what every two-stream model uses.
    # Hollow markers, same hue: a variant of the baseline, not a new condition.
    if len(u224):
        ub = u224[u224.lr == ulr]
        ax.errorbar([ub.params.mean() / 1e6 / 1.06], [ub.seq_acc.mean()], yerr=[ub.seq_acc.std()],
                    color="#12876f", marker="v", markersize=4.0, linewidth=0, elinewidth=1.0, capsize=2,
                    label="dense real, GELU, matched init")
    rl = df[(df.task == "reverse") & (df.length == L) & (df.cond == "real+none-relu") & df.converged]
    if len(rl):
        gr = (rl.groupby(["dim", "lr"]).agg(acc=("seq_acc", "mean"), sd=("seq_acc", "std"),
                                            params=("params", "mean")).reset_index()
              .sort_values("acc").groupby("dim", as_index=False).last().sort_values("params"))
        ax.errorbar(gr.params / 1e6 * 1.06, gr.acc, yerr=gr.sd.fillna(0), color="#eda100", marker="o",
                    markersize=3.6, markerfacecolor="white", linewidth=0, elinewidth=1.0, capsize=2,
                    label="dense real, ReLU, default init")
        ax.plot([], [], color="#eda100", marker="o", markersize=3.2, linewidth=1.4, label="dense real, GELU, default init")
        handles, labels = ax.get_legend_handles_labels()
        order = ["dense real, GELU, default init", "dense real, GELU, matched init", "dense real, ReLU, default init"]
        keep = [labels.index(l) for l in order if l in labels]
        ax.legend([handles[i] for i in keep], [labels[i] for i in keep], loc="lower right",
                  frameon=False, fontsize=6.2, labelcolor=INK2)
    ax.set_title("dense real models, by width", color=INK, fontweight="bold", fontsize=8)
    _style_axis(ax)
    fig.tight_layout()
    return fig


def fig_offset_law(df):
    """The offset law, as a matched pair.

    `revskip` and `skipcopy` share stride and answer length and differ only in anchor, hence only in
    whether the retrieval offset depends on input length. If length-independence is the operative
    property, the complex-vs-real gap should open on revskip (end-anchored) and close on skipcopy
    (start-anchored). `reverse` and `copy` are the already-measured members of the same family.
    """
    panels = [("reverse", "end-anchored\noffset $-(2j{+}1)$"), ("revskip", "end-anchored\noffset $-(3j{+}1)$"),
              ("copy", "start-anchored\noffset $-L$"), ("skipcopy", "start-anchored\noffset $j{-}L$")]
    panels = [(t, s) for t, s in panels if (df.task == t).any()]
    if not any(t in ("revskip", "skipcopy") for t, _ in panels):
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(1.7 * len(panels) + 0.6, 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    arms = [("complex+none", 160, "#2a78d6", "complex+NoPE"),
            ("real+none", 224, "#eda100", "real+NoPE d224")]
    for ax, (task, sub) in zip(axes, panels):
        d = df[(df.task == task) & (df.length == 24)]
        for i, (cond, dim, color, label) in enumerate(arms):
            v = d[(d.cond == cond) & (d.dim == dim)].seq_acc.values
            if not len(v):
                continue
            ax.scatter(np.full(len(v), float(i)) + rng.uniform(-0.12, 0.12, len(v)), v, s=16,
                       color=color, zorder=3, edgecolors="white", linewidths=0.5, label=label)
            ax.scatter([i], [v.mean()], marker="_", s=200, color=INK, zorder=4, linewidths=1.3)
        ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(["complex", "real d224"], fontsize=6.5)
        ax.set_title(f"{task}\n{sub}", color=INK, fontweight="bold", fontsize=7.5)
        ax.set_ylim(-0.02, 1.05)
        _style_axis(ax)
    axes[0].set_ylabel("exact-match accuracy @ L=24")
    fig.tight_layout()
    return fig


def fig_needle_long(df):
    """Needle retrieval out to 1024, from the committed checkpoints by inference alone."""
    d = df[df.task == "needle"]
    if not len(d[d.length > 128]):
        return None
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for (cond, dim), (label, color, dash) in SERIES.items():
        g = (d[(d.cond == cond) & (d.dim == dim)]
             .groupby("length")["seq_acc"].agg(["mean", "std"]).reset_index())
        if not len(g) or g.length.max() <= 128:
            continue
        ax.plot(g.length, g["mean"], color=color, linestyle=dash, linewidth=1.4, marker="o",
                markersize=2.6, label=label, dash_capstyle="round")
        ax.fill_between(g.length, g["mean"] - g["std"].fillna(0), g["mean"] + g["std"].fillna(0),
                        color=color, alpha=0.12, linewidth=0)
    ax.axvline(TRAIN_MAX, color=BASE, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 64, 128, 256, 512, 1024])
    ax.set_xticklabels(["16", "64", "128", "256", "512", "1024"])
    ax.minorticks_off()
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("haystack length")
    ax.set_ylabel("retrieval accuracy")
    ax.set_title("needle, re-evaluated to 1024", color=INK, fontweight="bold", fontsize=8)
    _style_axis(ax)
    h, l = ax.get_legend_handles_labels()
    ax.legend([_line_only(x) for x in h], l, frameon=False, fontsize=6.2, loc="lower left",
              labelcolor=INK2, handlelength=3.6)
    fig.tight_layout()
    return fig


def fig_probe_depth(metrics_path: Path, L: int = 24):
    """Where the positional rotation survives: angle-fit R^2 against block depth, per run.

    Every NoPE model builds the rotation in its early blocks; only the complex ones still have it at
    the readout. The per-seed lines are kept rather than averaged because the real conditions split.
    """
    if not metrics_path.exists():
        return None
    import json
    m = json.loads(metrics_path.read_text())
    if not any(str(L) in per_len for per_len in m.values()):
        return None
    n_blocks = 0
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for label, per_len in m.items():
        # The RoPE runs in the metrics file are the positive control for the *frequency* statistic
        # (they are handed a fixed-frequency code, so they show omega does not fall like 1/T there).
        # This panel is about NoPE models bootstrapping position with no positional module, so
        # plotting a model that was given one would answer a different question.
        if "positive control" in label:
            continue
        if str(L) not in per_len:
            continue
        rp = per_len[str(L)]["rotating_plane"]
        r2 = [rp[f"L{i}"]["r2"] for i in range(len(rp))]
        n_blocks = max(n_blocks, len(r2))
        # block-diagonal gets its own colour: it is in the complex *field* only as a container, and
        # contains no complex arithmetic, so colouring it as complex would assert the thing the
        # ablation disproved.
        if "diag" in label:
            color, style = "#d1495b", (0, (1, 1.5))
        elif label.startswith("C-"):
            color, style = "#2a78d6", "-"
        else:
            color, style = ("#eda100" if "d160" in label else "#b06a00"), (0, (3.4, 1.5))
        ax.plot(range(len(r2)), r2, color=color, linewidth=1.3, marker="o", markersize=2.6,
                alpha=0.85, linestyle=style)
    ax.plot([], [], color="#2a78d6", linewidth=1.3, label="complex")
    ax.plot([], [], color="#d1495b", linewidth=1.3, linestyle=(0, (1, 1.5)), label="block-diagonal")
    ax.plot([], [], color="#eda100", linewidth=1.3, linestyle=(0, (3.4, 1.5)), label="dense real, width 160")
    ax.plot([], [], color="#b06a00", linewidth=1.3, linestyle=(0, (3.4, 1.5)), label="dense real, width 224")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks(range(n_blocks))
    ax.set_xlabel("residual stream at block input")
    ax.set_ylabel("angle-fit $R^2$ vs position")
    ax.set_title(f"positional rotation by depth (reverse, L={L})", color=INK, fontweight="bold",
                 fontsize=8)
    _style_axis(ax)
    ax.legend(frameon=False, fontsize=6.2, loc="lower left", labelcolor=INK2, handlelength=3.6)
    fig.tight_layout()
    return fig


def fig_clock_segments(metrics_path: Path, min_r2: float = 0.75):
    """The positional clock split at SEP, from experiments.clock_causal (one line per run).

    Left: input-segment angle vs position at the longest evaluation length, in the clock plane fitted
    at the training length. Under a causal mask these states cannot depend on L, and the angle rises
    fast inside the training range and flattens outside it: a saturating absolute code.
    Right: answer-segment sweep vs evaluation length. After SEP the length is knowable, and the sweep
    stays constant: a fractional code. Answer points whose angle fit is below min_r2 are dropped.
    """
    if not metrics_path.exists():
        return None
    import json
    m = json.loads(metrics_path.read_text())
    # the tuned dense baseline (lr 2.5e-4) was probed separately; draw it with the rest
    for extra in ("clock_metrics_tuned.json", "clock_metrics_unit.json"):
        if (metrics_path.parent / extra).exists():
            m.update(json.loads((metrics_path.parent / extra).read_text()))
    style = {"complex": ("#2a78d6", "-", "complex"),
             "diag": ("#d1495b", (0, (1, 1.5)), "block-diagonal"),
             "unit": ("#12876f", (0, (5, 1.2, 1, 1.2)), "dense 224, matched init"),
             "tuned": ("#b06a00", (0, (3.4, 1.5)), "dense 224, default init, best lr"),
             "shared": ("#f2c66d", (0, (1.2, 1.2)), "dense 160/224, shared lr")}

    def kind(name, cfg):
        if cfg["field"] == "complex":
            return "diag" if cfg.get("algebra") == "diag" else "complex"
        return "unit" if "unit" in name else "tuned" if "lr25e4" in name else "shared"

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for name, rec in m.items():
        if rec["config"].get("steps", 10000) != 10000:
            continue
        color, ls, _ = style[kind(name, rec["config"])]
        seg = rec["segments"]
        # Each model has its own plane, so absolute angles are not comparable across models; plot
        # the fraction of the angle reached by the last position, which is what the text quotes.
        ang = np.asarray(seg["input_angle_at_max_len"])
        axl.plot(range(len(ang)), ang / ang[-1], color=color, linestyle=ls, linewidth=1.0, alpha=0.75)
        pts = sorted(seg["per_length"].items(), key=lambda kv: int(kv[0]))
        xs = [int(L) for L, _ in pts]
        ys = [row["answer_fixed"]["sweep_rad"] for _, row in pts]
        ok = [row["answer_fixed"]["r2"] >= min_r2 for _, row in pts]
        # connect only the points where the angle is a straight line; a line through a nominal angle
        # would draw a trend that is not there
        gx = [x for x, k in zip(xs, ok) if k]
        if len(gx) >= 2:
            axr.plot(gx, [y for y, k in zip(ys, ok) if k], color=color, linestyle=ls, linewidth=0.9,
                     alpha=0.65)
        # filled: the answer-side angle is a straight line (R^2 >= min_r2); hollow: it is not, so its
        # "total angle" is only nominal. Drawn rather than dropped, so a gap is never missing data.
        axr.scatter([x for x, k in zip(xs, ok) if k], [y for y, k in zip(ys, ok) if k], s=7,
                    color=color, zorder=3, alpha=0.85)
        axr.scatter([x for x, k in zip(xs, ok) if not k], [y for y, k in zip(ys, ok) if not k], s=9,
                    facecolors="white", edgecolors=color, linewidths=0.8, zorder=3, alpha=0.85)
    # The counterfactual the right panel's title refers to: a clock that turns a fixed angle per answer
    # token covers a total angle proportional to the length. Anchored at the complex models' mean at 16.
    c16 = [r["segments"]["per_length"]["16"]["answer_fixed"]["sweep_rad"] for n, r in m.items()
           if kind(n, r["config"]) == "complex"]
    if c16:
        Ls = np.array([16, 24, 32, 48, 64])
        axr.plot(Ls, np.mean(c16) * Ls / 16, color=BASE, linestyle=(0, (4, 2)), linewidth=1.0, zorder=1)
    train_max = 16
    axl.axvspan(0, train_max - 1, color=GRID, alpha=0.6, linewidth=0)
    axl.text(train_max / 2, 0.06, "trained\npositions", ha="center", va="bottom", fontsize=6.5,
             color=INK2, transform=axl.get_xaxis_transform())
    axl.set_xlabel("input position $m$ (test length 64)")
    axl.set_ylabel("angle / angle at position 63")
    axl.set_title("input: the clock flattens past training length", color=INK, fontweight="bold", fontsize=8)
    axr.set_xscale("log", base=2)
    axr.set_xticks([16, 24, 32, 48, 64]); axr.set_xticklabels(["16", "24", "32", "48", "64"])
    axr.minorticks_off()
    axr.set_ylim(0, 7)
    axr.set_xlabel("test length")
    axr.set_ylabel("total angle over the answer (rad)")
    axr.set_title("answer: no fixed angle per token", color=INK, fontweight="bold", fontsize=8)
    for ax in (axl, axr):
        _style_axis(ax)
    for key in ("complex", "diag", "unit", "tuned", "shared"):
        color, ls, label = style[key]
        axr.plot([], [], color=color, linestyle=ls, linewidth=1.2, label=label)
    axr.plot([], [], color=BASE, linestyle=(0, (4, 2)), linewidth=1.0, label="fixed angle per token")
    handles, labels = axr.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=6.4, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.14), labelcolor=INK2, handlelength=3.4)
    fig.tight_layout()
    return fig


# Sequential blue ramp (dataviz reference palette, steps 100->700). Position is an *ordered magnitude*
# here, not an identity, so it gets a one-hue sequential ramp rather than categorical slots.
POS_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def fig_fraction_code(results_dir: str = "results", lengths=(16, 24)):
    """The rotating-plane probe drawn out: what it measures (top row), and what it finds (bottom).

    Top: each dot is one token position's mean residual stream at the deepest block, projected on
    that stream's own top-two principal plane. The probe fits the unwrapped in-plane angle against
    position; that is the whole method.
    Bottom: the same angle, unwrapped, against position. complex+NoPE sweeps the same total angle at
    both evaluation lengths and simply turns more slowly in the longer one, which is a
    fraction-of-sequence code. The real+RoPE control, handed a fixed-frequency code by construction,
    holds its rate and sweeps proportionally further. Nothing is fitted for the figure: these are the
    projections that activation_probe.py scores.
    """
    import matplotlib.colors as mcolors
    import torch
    from experiments.activation_probe import residual_by_position
    from experiments.data.tasks import TaskConfig, make_batch
    from experiments.phase_probe import load_run

    runs = (("complex+NoPE", "unity_reverse_complex_none_d160_s0", "#2a78d6"),
            ("real+RoPE (positive control)", "unity_reverse_real_rope_d160_s0", "#008300"))
    traj = {}
    for label, tag, _ in runs:
        run = load_run(Path(results_dir) / tag, label)
        if run is None:
            return None
        for L in lengths:
            task = TaskConfig(run.task.name, run.task.n_symbols, run.task.train_min,
                              run.task.train_max, run.task.eval_lengths)
            gen = torch.Generator().manual_seed(0)
            X, _, _ = make_batch(task, 512, L, L, device="cpu", generator=gen)
            H = residual_by_position(run.model.eval(), X)[-1]      # deepest block input
            Hc = H - H.mean(axis=0, keepdims=True)
            U, S, _ = np.linalg.svd(Hc, full_matrices=False)
            pts = U[:, :2] * S[:2]
            ang = np.unwrap(np.arctan2(pts[:, 1], pts[:, 0]))
            m = np.arange(len(ang), dtype=float)
            # the least-squares line the probe actually scores; its rise over the sequence is the
            # `total_sweep_rad` quoted in the text, so the figure and the table cannot drift apart
            A = np.stack([m, np.ones_like(m)], axis=1)
            coef, *_ = np.linalg.lstsq(A, ang, rcond=None)
            traj[(label, L)] = (pts, np.abs(ang - ang[0]), np.abs((A @ coef) - coef[1]))

    cmap = mcolors.LinearSegmentedColormap.from_list("pos", POS_RAMP)
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.0))

    for ax, L, tag in zip(axes[0], lengths, "ab"):
        pts = traj[("complex+NoPE", L)][0]
        T = len(pts)
        ax.plot(pts[:, 0], pts[:, 1], color=BASE, linewidth=0.7, zorder=1)
        ax.scatter(pts[:, 0], pts[:, 1], c=np.arange(T), cmap=cmap, s=14, zorder=2,
                   edgecolor="white", linewidth=0.35)
        ax.set_title(f"({tag}) complex+NoPE, length {L}", color=INK, fontweight="bold",
                     fontsize=7.5)
        ax.set_xlabel("PC 1", labelpad=1.5)
        ax.set_xticks([]); ax.set_yticks([])
        # Equal aspect, so a rotation reads as a rotation; explicit padded limits, so the two end
        # labels have room and cannot land on the title or the axis label.
        pad = 0.24 * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
        ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
        ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
        ax.set_aspect("equal", adjustable="box")
        for sp in ax.spines.values():
            sp.set_visible(False)
        # Direct labels on the two ends: only the ends of the ramp carry meaning, so a colorbar
        # would spend a legend's worth of space saying less.
        c = pts[:, :2].mean(axis=0)
        for idx in (0, T - 1):
            # push each end label radially outward, so neither lands on the trajectory or the title
            v = pts[idx] - c
            v = v / max(np.hypot(*v), 1e-9) * 13
            ax.annotate(f"pos {idx}", pts[idx], textcoords="offset points", xytext=tuple(v),
                        ha="center", va="center", fontsize=6, color=INK2)
    axes[0, 0].set_ylabel("PC 2", labelpad=1.5)

    for ax, (label, _, color), tag in zip(axes[1], runs, "cd"):
        for L, dash in zip(lengths, ["-", (0, (3.4, 1.5))]):
            _, a, fit = traj[(label, L)]
            m = np.arange(len(a))
            ax.plot(m, a, color=color, linestyle=dash, linewidth=1.4)
            ax.plot(m, fit, color=MUTED, linewidth=0.7, zorder=0)
            ax.annotate(f"{fit[-1]:.1f} rad", (m[-1], fit[-1]), textcoords="offset points",
                        xytext=(-2, 3), ha="right", fontsize=6, color=INK2)
        ax.set_xlabel("token position $m$", labelpad=1.5)
        ax.set_title(f"({tag}) {label.split(' (')[0]}", color=INK, fontweight="bold", fontsize=7.5)
        top = max(traj[(label, L)][1].max() for L in lengths)
        ax.set_ylim(0, top * 1.34)
        _style_axis(ax)
        h = [Line2D([], [], color=color, linewidth=1.4),
             Line2D([], [], color=color, linewidth=1.4, linestyle=(0, (3.4, 1.5))),
             Line2D([], [], color=MUTED, linewidth=0.7)]
        ax.legend(h, [f"eval length {lengths[0]}", f"eval length {lengths[1]}", "fitted line"],
                  frameon=False, fontsize=6, loc="upper left", labelcolor=INK2, handlelength=3.0,
                  borderpad=0.1, labelspacing=0.3)
    axes[1, 0].set_ylabel("angle swept from $m{=}0$ (rad)", labelpad=1.5)
    fig.tight_layout(h_pad=1.0, w_pad=1.4)
    return fig


def fig_clock_reliance(results_dir, L: int = 24):
    """Clock reliance against length generalization, one point per checkpoint.

    Reliance = per-token accuracy at the training length after removing every positional direction
    except the clock, minus the accuracy after removing the clock (experiments.clock_causal). High means
    the model's positional information lives in the clock plane. y is the checkpoint's own exact match
    at length L.
    """
    import json
    root = Path(results_dir)
    paths = [root / "_figs/clock/clock_metrics_v2.json", root / "_figs/clock/clock_metrics_tuned.json"]
    if not all(p.exists() for p in paths):
        return None
    if (root / "_figs/clock/clock_metrics_unit.json").exists():
        paths.append(root / "_figs/clock/clock_metrics_unit.json")
    groups = {
        "complex": ("complex", "#2a78d6", "o"),
        "diag": ("block-diagonal", "#d1495b", "s"),
        "unit": ("dense 224, matched init", "#12876f", "v"),
        "tuned": ("dense 224, default init, best lr", "#b06a00", "D"),
        "shared": ("dense 160/224, shared lr", "#eda100", "^"),
    }
    pts = {k: ([], []) for k in groups}
    for path in paths:
        for name, rec in json.loads(path.read_text()).items():
            a = rec["ablation"]["16"]
            x = a["remove_control_energy"]["token_acc"] - a["remove_clock"]["token_acc"]
            y = json.loads((root / name / "result.json").read_text())["evals"][str(L)]["seq_acc"]
            k = ("diag" if "diag" in name else "complex" if "complex" in name
                 else "unit" if "unit" in name else "tuned" if "lr25e4" in name else "shared")
            pts[k][0].append(x); pts[k][1].append(y)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for k, (label, color, marker) in groups.items():
        xs, ys = pts[k]
        hollow = k == "shared"
        ax.scatter(xs, ys, s=26, marker=marker, color=color if not hollow else "white",
                   edgecolors=color, linewidths=1.0, label=label, zorder=3)
    ax.axvline(0, color=BASE, linewidth=0.8, zorder=1)
    ax.set_xlabel("clock reliance: accuracy after subtracting all other\npositional directions $-$ accuracy after subtracting the clock plane")
    ax.set_ylabel(f"exact match at length {L}")
    ax.set_xlim(-0.3, 0.9); ax.set_ylim(0.1, 1.0)
    ax.legend(frameon=False, fontsize=6.4, loc="lower right", labelcolor=INK2)
    _style_axis(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    fig.tight_layout()
    return fig


def fig_lr(df, L: int = 24):
    """Exact match on reverse against learning rate: the confound in one picture.

    The default-initialized dense baseline collapses at the rates the complex model prefers; the same
    dense model initialized at the two-stream layers' variance (real_init=unit) does not.
    """
    d = df[(df.task == "reverse") & (df.length == L) & (df.real_act == "gelu")]
    series = [("complex+none", 160, "complex", "#2a78d6", "o", "-"),
              ("complex+none-diag", 160, "block-diagonal", "#d1495b", "s", (0, (1, 1.5))),
              ("real+none-unitinit", 224, "dense 224, matched init", "#12876f", "v", (0, (5, 1.2, 1, 1.2))),
              ("real+none", 224, "dense 224, default init", "#eda100", "D", (0, (3.4, 1.5)))]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for cond, dim, label, color, marker, ls in series:
        g = (d[(d.cond == cond) & (d.dim == dim)].groupby("lr").seq_acc
             .agg(["mean", "std"]).reset_index().sort_values("lr"))
        if not len(g):
            continue
        ax.errorbar(g["lr"], g["mean"], yerr=g["std"].fillna(0), color=color, marker=marker,
                    markersize=3.6, linewidth=1.3, linestyle=ls, capsize=2, label=label)
    ax.set_xscale("log", base=2)
    ticks = [1.25e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["1.25e-4", "2.5e-4", "5e-4", "1e-3", "2e-3", "4e-3"], fontsize=6.4)
    ax.minorticks_off()
    ax.set_ylim(0.2, 1.0)
    ax.set_xlabel("learning rate")
    ax.set_ylabel(f"exact match at length {L}")
    ax.legend(frameon=False, fontsize=6.4, loc="lower left", labelcolor=INK2)
    _style_axis(ax)
    fig.tight_layout()
    return fig


STEER_GROUPS = [  # run-name stem -> label, color (same entity colors as fig_clock_reliance)
    ("clock_reverse_complex_none_d160", "complex", "#2a78d6"),
    ("clock_reverse_complex_none_d160_diag", "block-diagonal", "#d1495b"),
    ("clock_reverse_real_none_d224_wide-unit-lr2e3", "dense 224, matched init", "#12876f"),
    ("clock_reverse_real_none_d224_wide-lr25e4", "dense 224, default init, best lr", "#b06a00"),
    ("clock_reverse_real_none_d224_matched", "dense 224, shared lr", "#eda100"),
    ("clock_reverse_real_none_d160_wide", "dense 160, shared lr", "#eda100"),
]


def fig_clock_steer(path: Path):
    """Exact match on reverse with the input clock re-spaced into the trained range (experiments.clock_steer).

    One row per model type, one panel per test length. Hollow circle: unedited; filled circle: clock
    interpolated at the input of the second block; cross: an edit of the same size in PCs 3-4.
    """
    if not path.exists():
        return None
    rec = json.loads(path.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
    for ax, L in zip(axes, ("24", "32")):
        for y, (stem, label, color) in enumerate(STEER_GROUPS):
            runs = [v for k, v in rec.items() if k.rsplit("_s", 1)[0] == stem]
            get = lambda key: np.array([r["repair"][L][key]["seq_acc"] for r in runs])
            base, interp, ctrl = (get("baseline"), get("interpolate_first_clock"),
                                  get("interpolate_first_control"))
            yy = len(STEER_GROUPS) - 1 - y
            ax.plot([base.mean(), interp.mean()], [yy, yy], color=color, linewidth=1.2, zorder=2)
            ax.scatter([base.mean()], [yy], s=30, color="white", edgecolors=color, linewidths=1.2, zorder=3)
            ax.scatter([interp.mean()], [yy], s=30, color=color, zorder=4)
            ax.scatter([ctrl.mean()], [yy], s=22, marker="x", color=MUTED, linewidths=1.0, zorder=3)
        ax.set_title(f"reverse, length {L}", color=INK, fontweight="bold")
        ax.set_xlim(-0.02, 1.0)
        ax.set_yticks(range(len(STEER_GROUPS)))
        ax.set_yticklabels([g[1] for g in STEER_GROUPS][::-1])
        _style_axis(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], marker="o", color=INK2, markerfacecolor="white", linewidth=0, label="unedited"),
               Line2D([], [], marker="o", color=INK2, linewidth=0, label="clock re-spaced"),
               Line2D([], [], marker="x", color=MUTED, linewidth=0, label="same-size edit, PCs 3–4")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.07),
               labelcolor=INK2)
    fig.supxlabel("exact match (mean over five seeds)", fontsize=8, color=INK2, y=0.06)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def main(results_dir: str = "results", out_dir: str = "paper/figs") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_results(results_dir)
    df = df[df.tag.str.startswith("unity_")]
    # Every figure except the width scan uses the canonical cohort: lr 2e-3, GELU real models, which
    # is what the tables report. Pooling the lr grid in silently moved complex+NoPE from 0.86 to 0.84.
    canon = df[(df.lr == CANONICAL_LR) & (df.real_act == "gelu") & (df.real_init == "torch")]
    figs = [
        ("fig_acc_vs_length", fig_acc_vs_length(canon)),
        ("fig_per_seed", fig_per_seed(canon)),
        ("fig_mechanism", fig_mechanism(df)),
        ("fig_lr", fig_lr(df)),
        ("fig_offset_law", fig_offset_law(canon)),
        ("fig_needle_long", fig_needle_long(canon)),
        ("fig_probe_depth", fig_probe_depth(Path(results_dir) / "_figs/act/activation_metrics.json")),
        ("fig_fraction_code", fig_fraction_code(results_dir)),
        ("fig_clock_reliance", fig_clock_reliance(results_dir)),
        ("fig_clock_segments",
         fig_clock_segments(Path(results_dir) / "_figs/clock/clock_metrics_v2.json")),
        ("fig_clock_steer", fig_clock_steer(Path(results_dir) / "_figs/clock/clock_steer.json")),
    ]
    for name, fig in figs:
        if fig is None:
            print(f"skip {name}: results not present yet")
            continue
        # Pin the embedded creation timestamp. Without this, matplotlib stamps "now" into every
        # PDF/PNG, so a rerun on identical inputs produces a different file and the "figures are
        # byte-reproducible from the committed results" claim in paper/README.md is not checkable.
        fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
        fig.savefig(out / f"{name}.png", metadata={"Software": None})
        print(f"wrote {out / name}.pdf/.png")


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
