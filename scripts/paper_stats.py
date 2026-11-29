"""Every statistic quoted in the paper's tuning, structure and clock sections, from committed results.

    PYTHONPATH=. uv run python scripts/paper_stats.py

Read-only. Prints:
  1. the learning-rate table for reverse @24 (complex d160 and the dense baselines), with each row's best
  2. complex vs each dense width at its best learning rate (Welch t and one-sided exact permutation p)
  3. the two-stream layouts against the tuned d224 baseline
  4. the 30k-step controls
  5. the clock ablation table and the clock-reliance correlations (experiments.clock_causal outputs)
  6. the weight-phase uniformity tests and the eigenvalue share near the unit circle (§3)
  7. the clock geometry: input saturation, full-space squeeze, answer-side fits, error profile (§7)
  8. the clock fit by block and attention to the source token (experiments.activation_probe outputs)
  9. the confirmatory replication: five new seeds (5-9, results/conf_*) of the four key configurations at
     the learning rates already selected from seeds 0-4, so these comparisons involve no selection
 10. clock steering: the input clock re-spaced into the trained range at inference (experiments.clock_steer)
 11. the CRoPE language-model audit (experiments.lm_crope)

"Best learning rate" maximizes the five-seed mean exact match at length 24, the same metric that is then
compared. The significance tests do not correct for that selection.
"""

from __future__ import annotations

import glob
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

from experiments.analysis import load_results

L = 24


def perm_p(a: np.ndarray, b: np.ndarray) -> float:
    """One-sided exact permutation p for mean(a) > mean(b)."""
    x = np.concatenate([a, b])
    obs = a.mean() - b.mean()
    hits = total = 0
    for idx in itertools.combinations(range(len(x)), len(a)):
        m = np.zeros(len(x), bool)
        m[list(idx)] = True
        hits += x[m].mean() - x[~m].mean() >= obs - 1e-12
        total += 1
    return hits / total


def ms(v) -> str:
    v = np.asarray(v, float)
    return f"{v.mean():.3f}±{v.std(ddof=1):.3f} (n={len(v)})" if len(v) > 1 else f"{v.mean():.3f} (n={len(v)})"


def main(results_dir: str = "results") -> None:
    df = load_results(results_dir)
    df = df[df.tag.str.startswith("unity_") & (df.task == "reverse") & (df.length == L)]

    def runs(cond, dim, lr=None):
        d = df[(df.cond == cond) & (df.dim == dim)]
        return d if lr is None else d[np.isclose(d.lr, lr)]

    def best(cond, dim):
        d = runs(cond, dim)
        g = d.groupby("lr").seq_acc.mean()
        lr = g.idxmax()
        return lr, d[np.isclose(d.lr, lr)].seq_acc.values

    print(f"== 1. learning-rate table, reverse exact match @{L}")
    for cond, dim in [("complex+none", 160), ("real+none", 224), ("real+none", 160), ("real+none", 320),
                      ("real+none", 448), ("real+none", 640), ("real+none-relu", 224),
                      ("real+none-relu", 320), ("real+none-unitinit", 224), ("complex+none-diag", 160),
                      ("complex+none-split", 160), ("complex+none-dual", 160)]:
        d = runs(cond, dim)
        if not len(d):
            continue
        cells = [f"{lr:.2e}: {ms(d[np.isclose(d.lr, lr)].seq_acc.values)}" for lr in sorted(d.lr.unique())]
        lr, _ = best(cond, dim)
        print(f"  {cond:18s} d{dim:<4d} best {lr:.2e} | " + " | ".join(cells))

    _, C = best("complex+none", 160)
    print(f"\n== 2. complex d160 at its best lr ({ms(C)}) vs dense at each width's best lr")
    for cond, dim in [("real+none", 160), ("real+none", 224), ("real+none", 320), ("real+none", 448),
                      ("real+none", 640), ("real+none-relu", 224), ("real+none-relu", 320),
                      ("real+none-unitinit", 224), ("complex+none-diag", 160)]:
        lr, b = best(cond, dim)
        print(f"  {cond:15s} d{dim:<4d} lr {lr:.2e} {ms(b)}  gap {C.mean() - b.mean():+.3f}  "
              f"Welch p {stats.ttest_ind(C, b, equal_var=False).pvalue:.4f}  perm p {perm_p(C, b):.4f}")
    shared = runs("real+none", 224, 2e-3).seq_acc.values
    print(f"  shared lr 2e-3: dense d224 {ms(shared)}  gap {C.mean() - shared.mean():+.3f}")

    print("\n== 2b. initialization: Welch difference, p and 95% CI (unadjusted for lr selection)")
    U = runs("real+none-unitinit", 224, 2e-3).seq_acc.values
    _, Dbest = best("real+none", 224)
    for label, a, b in [("complex vs matched-init dense, both 2e-3", C, U),
                        ("matched-init vs default-init dense, each at best lr", U, Dbest),
                        ("matched-init vs default-init dense, both 2e-3", U, shared),
                        ("complex vs default-init dense, each at best lr", C, Dbest)]:
        r = stats.ttest_ind(a, b, equal_var=False)
        c = r.confidence_interval(0.95)
        print(f"  {label:52s} diff {a.mean() - b.mean():+.3f}  p {r.pvalue:.4f}  CI [{c.low:+.3f}, {c.high:+.3f}]")

    _, D = best("real+none", 224)
    print(f"\n== 3. two-stream layouts at lr 2e-3 vs tuned dense d224 ({ms(D)})")
    for alg in ("split", "diag", "dual"):
        a = runs(f"complex+none-{alg}", 160, 2e-3).seq_acc.values
        print(f"  {alg:6s} {ms(a)}  Welch p {stats.ttest_ind(a, D, equal_var=False).pvalue:.4f}  "
              f"perm p {perm_p(a, D):.4f}")

    print("\n== 4. 30k-step controls (results/long_*)")
    long = {}
    for label, pat in [("complex d160, lr 2e-3", "long_reverse_complex_none_d160_s*"),
                       ("dense d224, lr 2.5e-4", "long_reverse_real_none_d224_wide-lr25e4_s*"),
                       ("dense d224, lr 2e-3", "long_reverse_real_none_d224_matched_s*"),
                       ("block-diagonal, lr 2e-3", "long_reverse_complex_none_d160_diag_s*")]:
        v = [json.loads(Path(f).read_text())["evals"][str(L)]["seq_acc"]
             for f in sorted(glob.glob(str(Path(results_dir) / pat / "result.json")))]
        long[label] = np.array(v)
        print(f"  {label:22s} {ms(v)}  seeds {[round(x, 2) for x in v]}")
    a, b = long["complex d160, lr 2e-3"], long["dense d224, lr 2.5e-4"]
    r = stats.ttest_ind(a, b, equal_var=False)
    print(f"  complex vs dense at 2.5e-4: gap {a.mean() - b.mean():+.3f}  Welch p {r.pvalue:.3f}  "
          f"perm p {perm_p(a, b):.3f}  CI [{r.confidence_interval().low:+.3f}, {r.confidence_interval().high:+.3f}]")
    d = long["block-diagonal, lr 2e-3"]
    r = stats.ttest_ind(a, d, equal_var=False)
    d10 = runs("complex+none-diag", 160, 2e-3).seq_acc.values
    print(f"  complex vs block-diagonal at 30k: gap {a.mean() - d.mean():+.3f}  Welch p {r.pvalue:.3f}  "
          f"perm p {perm_p(a, d):.3f}  CI [{r.confidence_interval().low:+.3f}, {r.confidence_interval().high:+.3f}]")
    r = stats.ttest_ind(d10, d, equal_var=False)
    print(f"  block-diagonal 10k {ms(d10)} -> 30k {ms(d)}: change {d.mean() - d10.mean():+.3f}  Welch p {r.pvalue:.3f}")
    sp = Path(results_dir) / "_figs/clock/clock_steer_long_diag.json"
    if sp.exists():
        st = json.loads(sp.read_text())
        for Ls in ("24", "32"):
            g = lambda k: ms([v["repair"][Ls][k]["seq_acc"] for v in st.values()]).split(" (")[0]
            print(f"  block-diagonal 30k, clock edit @{Ls}: unedited {g('baseline')}  re-spaced "
                  f"{g('interpolate_first_clock')}  control {g('interpolate_first_control')}  "
                  f"extrapolated {g('extrapolate_first_clock')}")

    print("\n== 5. clock ablation (token acc @16) and clock reliance")
    recs = {}
    for name in ("clock_metrics_v2.json", "clock_metrics_tuned.json", "clock_metrics_unit.json"):
        p = Path(results_dir) / "_figs/clock" / name
        if p.exists():
            recs.update(json.loads(p.read_text()))
    groups: dict[str, list] = {}
    for name, r in recs.items():
        g = ("block-diagonal" if "diag" in name else "complex" if "complex" in name
             else "dense d224 matched init" if "unit" in name
             else "dense d224 best lr" if "lr25e4" in name
             else "dense d224 shared lr" if "d224" in name else "dense d160 shared lr")
        a = r["ablation"]["16"]
        y = json.loads((Path(results_dir) / name / "result.json").read_text())["evals"][str(L)]["seq_acc"]
        share = [a["energy"][b]["clock"] for b in a["energy"]]
        groups.setdefault(g, []).append((a["remove_clock"]["token_acc"], a["remove_control"]["token_acc"],
                                         a["remove_control_energy"]["token_acc"], y, min(share), max(share)))
    xs, ys, fam = [], [], []
    for g, rows in groups.items():
        r = np.array(rows)
        print(f"  {g:22s} exact@24 {ms(r[:, 3])}  remove clock {ms(r[:, 0])}  PCs3-4 {ms(r[:, 1])}  "
              f"all other {ms(r[:, 2])}  clock variance share {r[:, 4].min():.2f}-{r[:, 5].max():.2f}")
        rel = r[:, 2] - r[:, 0]
        print(f"  {'':22s} reliance per seed {sorted(np.round(rel, 2))}")
        xs += list(rel); ys += list(r[:, 3]); fam += ["dense" if g.startswith("dense") else "two"] * len(r)
    xs, ys, fam = np.array(xs), np.array(ys), np.array(fam)
    rho = stats.spearmanr(xs, ys)
    print(f"  reliance vs exact@24, all {len(xs)}: Spearman {rho.statistic:.3f} p {rho.pvalue:.2g}")
    for f in ("dense", "two"):
        m = fam == f
        r = stats.spearmanr(xs[m], ys[m])
        print(f"    {f:5s} only (n={m.sum()}): Spearman {r.statistic:.3f} p {r.pvalue:.3f}")

    print("\n== 6. weight-phase tests (results/_figs/d*/phase_metrics.json; complex models only)")
    tests = ("rayleigh_p", "ks_p", "kuiper_p")
    for f in sorted(glob.glob(str(Path(results_dir) / "_figs/d*/phase_metrics.json"))):
        d = json.loads(Path(f).read_text())
        for name, r in d.items():
            if "all_entries" not in r:
                continue
            ps = [r[k][t] for k in ("all_entries", "top25pct_magnitude", "eigen_angles") for t in tests]
            print(f"  {Path(f).parent.name:5s} {name:26s} tests {len(ps)}  p<0.05: {sum(p < 0.05 for p in ps)}  "
                  f"min p {min(ps):.3f}  KS(all entries) {r['all_entries']['ks_stat']:.4f} "
                  f"(n={r['all_entries']['n']})  eig near |1|: {r.get('eigen_frac_near_unit')}")

    print("\n== 7. clock geometry, last block input (clock_metrics_v3, which re-probes all 25, + unit)")
    geo = {}
    for name in ("clock_metrics_tuned.json", "clock_metrics_v3.json", "clock_metrics_unit.json"):
        p = Path(results_dir) / "_figs/clock" / name
        if p.exists():
            geo.update(json.loads(p.read_text()))

    def group(name):
        return ("block-diagonal" if "diag" in name else "complex" if "complex" in name
                else "dense d224 matched init" if "unit" in name
                else "dense d224 best lr" if "lr25e4" in name
                else "dense d224 shared lr" if "d224" in name else "dense d160 shared lr")
    by: dict[str, list] = {}
    for name, r in geo.items():
        by.setdefault(group(name), []).append(r)
    for g, rs in sorted(by.items()):
        sat = [r["segments"]["input_angle_at_max_len"][15] / r["segments"]["input_angle_at_max_len"][63] for r in rs]
        sq = [r["segments"]["step_norm_beyond"] / r["segments"]["step_norm_trained"] for r in rs
              if "step_norm_beyond" in r["segments"]]
        ans = {L: [r["segments"]["per_length"][L]["answer_fixed"]["r2"] for r in rs] for L in ("16", "32", "64")}
        sw = {L: np.mean([r["segments"]["per_length"][L]["answer_fixed"]["sweep_rad"] for r in rs])
              for L in ("16", "64")}
        first = [r["error_profile"]["32"][0] for r in rs]
        last = [r["error_profile"]["32"][-1] for r in rs]
        print(f"  {g:24s} angle@15/angle@63 mean {np.mean(sat):.3f} range {min(sat):.2f}-{max(sat):.2f}"
              + (f" | squeeze {min(sq):.2f}-{max(sq):.2f}" if sq else ""))
        print(f"  {'':24s} answer R2 mean@16/32/64 {np.mean(ans['16']):.2f}/{np.mean(ans['32']):.2f}/"
              f"{np.mean(ans['64']):.2f} min {min(min(v) for v in ans.values()):.2f} | answer sweep "
              f"{sw['16']:.2f}->{sw['64']:.2f} rad | L=32 first sixth {np.mean(first):.2f}, "
              f"last sixth {[round(x, 2) for x in last]}")

    print("\n== 8. clock fit by block and attention to the source token (activation_probe, length 24)")
    act = {}
    for sub in ("act_clock", "act_unit"):
        p = Path(results_dir) / "_figs" / sub / "activation_metrics.json"
        if p.exists():
            act.update(json.loads(p.read_text()))
    by = {}
    for name, v in act.items():
        by.setdefault(group(name), []).append(v["24"])
    for g, rs in sorted(by.items()):
        r2 = np.array([[r["rotating_plane"][f"L{i}"]["r2"] for i in range(5)] for r in rs])
        tot = [r["offset_staircase"]["total_mass_at_required"] for r in rs]
        hit = [r["offset_staircase"]["n_heads_hit_rate_above_0.9"] for r in rs]
        print(f"  {g:24s} R2 at block inputs 1-5 (min over seeds) {np.round(r2.min(0), 2)} | summed mass on "
              f"source {min(tot):.2f}-{max(tot):.2f} | models with a >90%-hit head {sum(h > 0 for h in hit)}/{len(rs)}")

    print("\n== 9. confirmatory replication, seeds 5-9 at the pre-selected learning rates (results/conf_*)")
    full = load_results(results_dir)
    full = full[(full.task == "reverse") & (full.length == L)]
    conf = full[full.tag.str.startswith("conf_")]
    sets = {"complex (2e-3)": ("complex+none", 160, 2e-3), "block-diagonal (2e-3)": ("complex+none-diag", 160, 2e-3),
            "dense, default init (2.5e-4)": ("real+none", 224, 2.5e-4),
            "dense, matched init (2e-3)": ("real+none-unitinit", 224, 2e-3)}
    new, old = {}, {}
    for k, (c, d, lr) in sets.items():
        new[k] = conf[(conf.cond == c) & (conf.dim == d) & np.isclose(conf.lr, lr)].seq_acc.values
        old[k] = runs(c, d, lr).seq_acc.values
        print(f"  {k:30s} seeds 5-9 {ms(new[k])}   seeds 0-4 {ms(old[k])}   all ten {ms(np.r_[new[k], old[k]])}")
    C = new["complex (2e-3)"]
    for k in list(sets)[1:]:
        r = stats.ttest_ind(C, new[k], equal_var=False)
        ci = r.confidence_interval(0.95)
        both = stats.ttest_ind(np.r_[C, old["complex (2e-3)"]], np.r_[new[k], old[k]], equal_var=False)
        bci = both.confidence_interval(0.95)
        print(f"  complex vs {k:30s} seeds 5-9: gap {C.mean() - new[k].mean():+.3f} Welch p {r.pvalue:.4f} "
              f"perm p {perm_p(C, new[k]):.4f} CI [{ci.low:+.3f}, {ci.high:+.3f}] | ten seeds: gap "
              f"{np.r_[C, old['complex (2e-3)']].mean() - np.r_[new[k], old[k]].mean():+.3f} p {both.pvalue:.4f} "
              f"CI [{bci.low:+.3f}, {bci.high:+.3f}]")
    a, b = new["dense, matched init (2e-3)"], new["dense, default init (2.5e-4)"]
    r = stats.ttest_ind(a, b, equal_var=False)
    a10 = np.r_[a, old["dense, matched init (2e-3)"]]
    b10 = np.r_[b, old["dense, default init (2.5e-4)"]]
    r10 = stats.ttest_ind(a10, b10, equal_var=False)
    print(f"  matched vs default init dense, seeds 5-9: gap {a.mean() - b.mean():+.3f} Welch p {r.pvalue:.4f} | "
          f"ten seeds: gap {a10.mean() - b10.mean():+.3f} p {r10.pvalue:.4f} CI [{r10.confidence_interval().low:+.3f}, "
          f"{r10.confidence_interval().high:+.3f}]")
    d4 = runs("complex+none-diag", 160, 4e-3).seq_acc.values
    print(f"  block-diagonal at 4e-3 (seeds 0-4): {ms(d4)}")

    print("\n== 10. clock steering (results/_figs/clock/clock_steer.json, experiments.clock_steer)")
    steer = json.loads((Path(results_dir) / "_figs/clock/clock_steer.json").read_text())
    groups: dict[str, list] = {}
    for name, rec in steer.items():
        groups.setdefault(name.rsplit("_s", 1)[0], []).append(rec)
    keys = ("baseline", "interpolate_first_clock", "interpolate_first_control", "interpolate_all_clock",
            "extrapolate_first_clock", "extrapolate_first_control")
    for Ls in ("24", "32"):
        print(f"  exact match @{Ls}: " + " | ".join(keys))
        for g, recs in groups.items():
            print(f"    {g:46s} " + "  ".join(ms([r['repair'][Ls][k]['seq_acc'] for r in recs]).split(' (')[0]
                                                for k in keys))
        up = sum(r["repair"][Ls]["interpolate_first_clock"]["seq_acc"] > r["repair"][Ls]["baseline"]["seq_acc"]
                 for r in steer.values())
        print(f"    interpolation (second block) beats unedited in {up}/{len(steer)} checkpoints")
        b = np.array([r["repair"][Ls]["baseline"]["seq_acc"] for r in steer.values()])
        i = np.array([r["repair"][Ls]["interpolate_first_clock"]["seq_acc"] for r in steer.values()])
        print(f"    across all checkpoints: unedited range {b.min():.2f}-{b.max():.2f}, "
              f"interpolated range {i.min():.2f}-{i.max():.2f}; paired Wilcoxon p {stats.wilcoxon(i, b).pvalue:.2g}")
    print("  shift test @16, edit at the second block (correct = still copies the right token; "
          "shift_hit = copies the token k away instead)")
    for k in ("1", "3"):
        for g, recs in groups.items():
            f = lambda kind, m: np.mean([r["shift"][k][kind][m] for r in recs])
            print(f"    k={k} {g:46s} correct {f('first_clock', 'correct'):.2f}  shift_hit clock "
                  f"{f('first_clock', 'shift_hit'):.2f} vs control {f('first_control', 'shift_hit'):.2f}")

    print("\n== 11. CRoPE language-model audit (results/lm_*, experiments.lm_crope): final val loss")
    lm: dict[tuple, list] = {}
    params = {}
    for f in sorted(glob.glob(str(Path(results_dir) / "lm_*" / "result.json"))):
        r = json.loads(Path(f).read_text())
        c = r["config"]
        lm.setdefault((c["attn"], c["init"], c["lr"]), []).append(r["final_val_loss"])
        params[c["attn"]] = (r["params_total"], r["params_attention"])
    for init in ("torch", "unit"):
        for attn in ("dense", "crope", "diag", "half"):
            cells = {lr: v for (a, i, lr), v in lm.items() if a == attn and i == init}
            best = min(cells, key=lambda lr: np.mean(cells[lr]))
            grid = "  ".join(f"{lr:g}: {np.mean(v):.4f}" for lr, v in sorted(cells.items()))
            print(f"  {init:5s} {attn:5s} params {params[attn][0] / 1e6:.2f}M (attn {params[attn][1] / 1e6:.2f}M)  "
                  f"{grid}  | best {best:g} {np.mean(cells[best]):.4f} (seeds {[round(x, 4) for x in cells[best]]})")


if __name__ == "__main__":
    main()
