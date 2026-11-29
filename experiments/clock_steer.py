"""Round-six causal test of the positional clock: can editing it steer retrieval or extend length?

`experiments.clock_causal` showed the clock plane is *needed* (removing it breaks the model at the
training length). Needed is not the same as *used as a position code*. This module edits the clock
instead of deleting it, and asks for a predicted change in behaviour, on the reverse checkpoints.

All edits act on the residual stream at block inputs, inside the clock plane (PCs 1-2 of the
position-conditional means at that block, fitted on input positions 0..15 of held-out sequences).
Under the causal mask the input-side means do not depend on the sequence length (checked in
clock_causal.segments), so means fitted at the longest length serve every shorter one.
`where` = first  edits block 1's input only and lets the later blocks recompute from it;
`where` = all    edits every block input after the first, each with its own plane and means. A clock
                 edit sets the coordinates of the batch's position means to the target from what the
                 stream holds there, so edits at successive blocks do not stack.
Every edit has a control of the same per-position norm in the PCs 3-4 plane.

  1. `shift`  At the training length, give input position m the clock coordinates of position m+k.
     reverse answer j reads input L-1-j. If retrieval keys on the clock, answer j should now return
     x[L-1-j-k] (or x[L-1-j+k], depending on which side reads the code): `shift_hit` is the larger
     of the two rates. A passenger clock leaves the answer correct (`correct` stays high) or breaks it
     without a shift.

  2. `repair` Past the training length the input-side clock flattens: positions beyond 15 get angles
     close to position 15's. Two edits re-space it, on input positions only, at lengths 24 and 32:
       extrapolate  positions >= 16 get the angle of a line fitted to positions 4..15 (radius = the
                    mean radius over 4..15). This is what a RoPE-like code would do.
       interpolate  every input position m gets the clock coordinates of fractional position
                    m * 15 / (L-1), linearly interpolated between trained means (position
                    interpolation, Chen et al. 2023, applied to a learned code).
     If the flattening causes the failure, exact match should rise above the unedited model and the
     control.

Usage:
    uv run python -m experiments.clock_steer --match "clock_reverse_*" "long_reverse_*"
"""

from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

from experiments.clock_causal import _from_r, _to_r, block_means, load_model
from experiments.data.tasks import make_batch

TRAIN_MAX = 16


@dataclass
class SteerConfig:
    results_dir: str = "results"
    match: tuple[str, ...] = ("clock_reverse_*", "long_reverse_*")
    out: str = "results/_figs/clock/clock_steer.json"
    shifts: tuple[int, ...] = (1, 2, 3)
    repair_lengths: tuple[int, ...] = (24, 32)
    n_fit: int = 1024
    n_score: int = 512
    device: str = "auto"


@torch.no_grad()
def _run(model, X, edits: dict) -> torch.Tensor:
    """edits: block -> (mu, plane, target coords (L, 2) or None, control delta (T, W) or None).

    A clock edit *sets* the batch's position-mean coordinates in the plane to the target, from whatever
    the stream holds at that block (so edits at several blocks do not stack). A control edit adds a
    fixed delta.
    """
    cplx = model.cfg.field == "complex"

    def hook(_m, a, e):
        mu, B, tgt, ctrl = e
        x = _to_r(a[0])
        if ctrl is not None:
            x = x + ctrl[None]
        else:
            L = tgt.shape[0]
            cur = (x[:, :L].mean(0) - mu) @ B
            x = x.clone()
            x[:, :L] = x[:, :L] + ((tgt - cur) @ B.T)[None]
        return (_from_r(x, cplx),)

    hooks = [model.blocks[b].register_forward_pre_hook(lambda m, a, e=e: hook(m, a, e))
             for b, e in edits.items()]
    try:
        return model(X).argmax(-1)
    finally:
        for h in hooks:
            h.remove()


def _planes(H: torch.Tensor):
    """mu, clock plane (PCs 1-2), control plane (PCs 3-4), fitted on trained input positions only."""
    Ht = H[:TRAIN_MAX]
    mu = Ht.mean(0)
    _, _, Vt = torch.linalg.svd(Ht - mu, full_matrices=False)
    return mu, Vt[:2].T, Vt[2:4].T


def _control(delta: torch.Tensor, C: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Same per-position norm as `delta`, in a random direction of the control plane."""
    n = delta.norm(dim=1, keepdim=True)
    u = torch.randn(delta.shape[0], 2, generator=gen).to(delta.device)
    return (u / u.norm(dim=1, keepdim=True)) @ C.T * n


def _answers(pred, M, L):
    return pred[M].view(pred.shape[0], -1)[:, :L]


class Clock:
    """Per-block means and planes, fitted once per model on sequences of length `fit_len`."""

    def __init__(self, model, task, fit_len: int, n: int, device):
        X, _, _ = make_batch(task, n, fit_len, fit_len, device=device,
                             generator=torch.Generator().manual_seed(21))
        self.H = block_means(model, X)
        self.blocks = list(range(1, len(model.blocks)))
        self.fit = {b: _planes(self.H[b]) for b in self.blocks}

    def coords(self, b):
        mu, B, _ = self.fit[b]
        return (self.H[b] - mu) @ B          # (T, 2) clock coordinates of every position mean


def shift_test(model, task, clock: Clock, k: int, n: int, device) -> dict:
    L = TRAIN_MAX
    X, Y, M = make_batch(task, n, L, L, device=device, generator=torch.Generator().manual_seed(22))
    src = torch.arange(L - 1, -1, -1, device=device)            # answer j reads input L-1-j
    gen = torch.Generator().manual_seed(23)
    out = {}
    for where in ("first", "all"):
        bl = clock.blocks[:1] if where == "first" else clock.blocks
        for kind in ("clock", "control"):
            edits = {}
            for b in bl:
                mu, B, C = clock.fit[b]
                P = clock.coords(b)
                tgt = P[k:L + k]                                  # position m takes m+k's coordinates
                if kind == "control":
                    d = torch.zeros(X.shape[1], B.shape[0], device=device)
                    d[:L] = _control((tgt - P[:L]) @ B.T, C, gen)
                    edits[b] = (mu, B, None, d)
                else:
                    edits[b] = (mu, B, tgt, None)
            ans = _answers(_run(model, X, edits), M, L)
            minus = torch.clamp(src - k, 0, L - 1)
            plus = torch.clamp(src + k, 0, L - 1)
            valid = (src - k >= 0) & (src + k < L)                # both alternatives exist
            hit_m = (ans == X[:, minus])[:, valid].float().mean().item()
            hit_p = (ans == X[:, plus])[:, valid].float().mean().item()
            out[f"{where}_{kind}"] = {"correct": round((ans == X[:, src]).float().mean().item(), 4),
                                      "hit_minus": round(hit_m, 4), "hit_plus": round(hit_p, 4),
                                      "shift_hit": round(max(hit_m, hit_p), 4)}
    return out


def _score(pred, X, Y, M, L) -> dict:
    ans = _answers(pred, M, L)
    tgt = torch.flip(X[:, :L], dims=[1])
    return {"seq_acc": round((ans == tgt).all(1).float().mean().item(), 4),
            "token_acc": round((ans == tgt).float().mean().item(), 4),
            "first6": round((ans[:, :6] == tgt[:, :6]).float().mean().item(), 4)}


def repair_test(model, task, clock: Clock, L: int, n: int, device) -> dict:
    X, Y, M = make_batch(task, n, L, L, device=device, generator=torch.Generator().manual_seed(24))
    gen = torch.Generator().manual_seed(25)
    out = {"baseline": _score(_run(model, X, {}), X, Y, M, L)}
    for method in ("extrapolate", "interpolate"):
        for where in ("first", "all"):
            bl = clock.blocks[:1] if where == "first" else clock.blocks
            for kind in ("clock", "control"):
                edits = {}
                for b in bl:
                    mu, B, C = clock.fit[b]
                    P = clock.coords(b).cpu().numpy()
                    tgt = P[:L].copy()
                    if method == "extrapolate":
                        m = np.arange(4, TRAIN_MAX)
                        ang = np.unwrap(np.arctan2(P[m, 1], P[m, 0]))
                        w, a0 = np.polyfit(m, ang, 1)
                        r = np.linalg.norm(P[m], axis=1).mean()
                        mm = np.arange(TRAIN_MAX, L)
                        tgt[TRAIN_MAX:] = r * np.stack([np.cos(a0 + w * mm), np.sin(a0 + w * mm)], 1)
                    else:
                        f = np.arange(L) * (TRAIN_MAX - 1) / (L - 1)
                        lo = np.floor(f).astype(int)
                        hi = np.minimum(lo + 1, TRAIN_MAX - 1)
                        t = (f - lo)[:, None]
                        tgt = (1 - t) * P[lo] + t * P[hi]
                    tgt = torch.as_tensor(tgt, dtype=torch.float32, device=device)
                    if kind == "control":
                        d = torch.zeros(X.shape[1], B.shape[0], device=device)
                        d[:L] = _control((tgt - clock.coords(b)[:L]) @ B.T, C, gen)
                        edits[b] = (mu, B, None, d)
                    else:
                        edits[b] = (mu, B, tgt, None)
                out[f"{method}_{where}_{kind}"] = _score(_run(model, X, edits), X, Y, M, L)
    return out


def main(cfg: SteerConfig) -> None:
    device = cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    dirs = sorted({p for pat in cfg.match for p in glob.glob(str(Path(cfg.results_dir) / pat))})
    fit_len = max(max(cfg.repair_lengths), TRAIN_MAX + max(cfg.shifts))
    out: dict[str, dict] = {}
    for d in dirs:
        loaded = load_model(Path(d), device)
        if loaded is None:
            print(f"  skip {Path(d).name}: no model.pt")
            continue
        model, task, res = loaded
        torch.manual_seed(0)
        clock = Clock(model, task, fit_len, cfg.n_fit, device)
        rec = {"config": {k: res["config"].get(k) for k in ("field", "dim", "algebra", "steps", "seed", "lr",
                                                              "real_init")},
               "shift": {str(k): shift_test(model, task, clock, k, cfg.n_score, device) for k in cfg.shifts},
               "repair": {str(L): repair_test(model, task, clock, L, cfg.n_score, device)
                          for L in cfg.repair_lengths}}
        out[Path(d).name] = rec
        s, r = rec["shift"][str(cfg.shifts[0])], rec["repair"][str(cfg.repair_lengths[0])]
        print(f"  {Path(d).name:48s} shift{cfg.shifts[0]} hit clock/ctrl "
              f"{s['first_clock']['shift_hit']:.2f}/{s['first_control']['shift_hit']:.2f}  "
              f"L{cfg.repair_lengths[0]} seq base {r['baseline']['seq_acc']:.2f} "
              f"extrap {r['extrapolate_first_clock']['seq_acc']:.2f} "
              f"interp {r['interpolate_first_clock']['seq_acc']:.2f}")
        del model
    Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.out).write_text(json.dumps(out, indent=1))
    print(f"-> {cfg.out} ({len(out)} runs)")


if __name__ == "__main__":
    main(tyro.cli(SteerConfig))
