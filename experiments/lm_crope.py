"""Round-six audit of a published structured-layer claim: CRoPE (Lou, Xu & Wong 2026, arXiv 2601.02728).

CRoPE ties every attention projection to a complex-linear map: for even i, j the 2x2 block of W at
(i, j) is [[a, -b], [b, a]], which commutes with RoPE's rotation of the pair (i, i+1). This halves
the attention parameters. The paper reports that on FineWeb-Edu the tied model (crope_all) converges
below a parameter-matched dense model whose Q, K, V and output projections are halved in width
(half_rope_all), at one learning rate for every model, with no initialization stated and no control
that keeps the same tying-induced width but drops the complex arithmetic.

This module reruns that comparison at small scale and adds what the controls in the main paper
showed can move such a comparison:

  attn  dense  full-width Q, K, V, O (the RoPE baseline; twice the attention parameters)
        crope  complex-tied 2x2 blocks [[a, -b], [b, a]]           (attention parameters / 2)
        diag   2x2 blocks [[a, 0], [0, d]]: even and odd channels form two independent streams,
               the same parameter count and width as crope, with no complex arithmetic. Scaled by
               sqrt(2) so its output variance matches the others (each row has half the nonzeros).
        half   dense with Q, K, V, O inner width d/2                (attention parameters / 2)
  init  torch  nn.Linear's default U(+-1/sqrt(fan_in)) per weight entry, for every projection
        unit   N(0, 1/fan_in) per weight entry
  lr    each model is trained over the same grid, so each can be compared at its own best rate.

The paper used Muon; this uses AdamW, the optimizer of the main study, and says so in the result.
Data: GPT-2 BPE tokens of FineWeb-Edu (scripts/prep_fineweb.py) as uint16 train.bin / val.bin.

Usage:
    uv run python -m experiments.lm_crope --attn crope --init torch --lr 1.5e-3 --seed 0
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro


@dataclass
class LMConfig:
    attn: str = "dense"             # dense | crope | diag | half
    init: str = "torch"             # torch | unit
    lr: float = 1.5e-3
    seed: int = 0
    data_dir: str = "data/fineweb_edu"
    out_dir: str = "results"
    tag_prefix: str = "lm"
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 512                 # CRoPE's setting is d_ff = d_model (SwiGLU)
    seq_len: int = 512
    batch_size: int = 64
    steps: int = 6000               # 64 x 512 x 6000 = 197M tokens
    warmup: int = 200
    min_lr_frac: float = 0.2        # cosine to 0.2 x peak, as in CRoPE (2e-3 -> 4e-4)
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    rope_base: float = 5000.0
    eval_every: int = 500
    eval_batches: int = 40          # 40 x 64 x 512 = 1.3M validation tokens
    vocab_size: int = 50257
    device: str = "auto"
    skip_done: bool = True


# --------------------------------------------------------------------------- layers
def _init_(w: torch.Tensor, fan_in: int, kind: str, gain: float = 1.0) -> None:
    with torch.no_grad():
        if kind == "torch":
            b = gain / math.sqrt(fan_in)
            w.uniform_(-b, b)
        else:
            w.normal_(0.0, gain / math.sqrt(fan_in))


class Dense(nn.Module):
    def __init__(self, i: int, o: int, init: str):
        super().__init__()
        self.w = nn.Parameter(torch.empty(o, i))
        _init_(self.w, i, init)

    def forward(self, x):
        return F.linear(x, self.w)


class Tied2x2(nn.Module):
    """W built from 2x2 blocks: crope [[a, -b], [b, a]] or diag [[a, 0], [0, d]]. Parameters: i*o/2."""

    def __init__(self, i: int, o: int, init: str, kind: str):
        super().__init__()
        assert i % 2 == 0 and o % 2 == 0 and kind in {"crope", "diag"}
        self.kind = kind
        self.a = nn.Parameter(torch.empty(o // 2, i // 2))
        self.b = nn.Parameter(torch.empty(o // 2, i // 2))
        # Per-entry scale as a dense layer of fan-in i; diag has half the nonzeros per row, so sqrt(2).
        gain = math.sqrt(2.0) if kind == "diag" else 1.0
        _init_(self.a, i, init, gain)
        _init_(self.b, i, init, gain)

    def weight(self) -> torch.Tensor:
        a, b = self.a, self.b
        z = torch.zeros_like(a)
        if self.kind == "crope":
            rows = [torch.stack([a, -b], -1), torch.stack([b, a], -1)]
        else:
            rows = [torch.stack([a, z], -1), torch.stack([z, b], -1)]
        W = torch.stack(rows, 1)                      # (o/2, 2, i/2, 2) -> W[2p+r, 2q+c]
        return W.reshape(2 * a.shape[0], 2 * a.shape[1])

    def forward(self, x):
        return F.linear(x, self.weight())


def _proj(i: int, o: int, cfg: LMConfig) -> nn.Module:
    if cfg.attn in {"crope", "diag"}:
        return Tied2x2(i, o, cfg.init, cfg.attn)
    return Dense(i, o, cfg.init)


def _rope(x: torch.Tensor, base: float) -> torch.Tensor:
    """Interleaved RoPE on the last dim: pair (2j, 2j+1) rotated by t * base^(-2j/D)."""
    B, H, T, D = x.shape
    inv = base ** (-torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D)
    ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * inv[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    xe, xo = x[..., 0::2], x[..., 1::2]
    return torch.stack([xe * cos - xo * sin, xe * sin + xo * cos], -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        d = cfg.d_model
        inner = d // 2 if cfg.attn == "half" else d
        self.h, self.hd = cfg.n_heads, inner // cfg.n_heads
        self.q, self.k, self.v = (_proj(d, inner, cfg) for _ in range(3))
        self.o = _proj(inner, d, cfg)
        self.qn, self.kn = nn.RMSNorm(self.hd, eps=1e-6), nn.RMSNorm(self.hd, eps=1e-6)
        self.base = cfg.rope_base

    def forward(self, x):
        B, T, _ = x.shape
        sh = lambda t: t.view(B, T, self.h, self.hd).transpose(1, 2)
        q, k, v = sh(self.q(x)), sh(self.k(x)), sh(self.v(x))
        q, k = _rope(self.qn(q), self.base), _rope(self.kn(k), self.base)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        d = cfg.d_model
        self.n1, self.n2 = nn.RMSNorm(d, eps=1e-6), nn.RMSNorm(d, eps=1e-6)
        self.attn = Attention(cfg)
        self.gate, self.up = Dense(d, cfg.d_ff, cfg.init), Dense(d, cfg.d_ff, cfg.init)
        self.down = Dense(cfg.d_ff, d, cfg.init)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class LM(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(cfg.d_model, eps=1e-6)

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return F.linear(self.norm(x), self.emb.weight)    # tied output projection, as in CRoPE


# --------------------------------------------------------------------------- data / train
class Tokens:
    def __init__(self, path: Path, seq_len: int):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.T = seq_len

    def batch(self, n: int, gen: np.random.Generator, device):
        ix = gen.integers(0, len(self.data) - self.T - 1, n)
        x = np.stack([self.data[i:i + self.T + 1].astype(np.int64) for i in ix])
        x = torch.from_numpy(x).to(device, non_blocking=True)
        return x[:, :-1], x[:, 1:]


def attn_params(model: LM) -> int:
    return sum(p.numel() for b in model.blocks for p in b.attn.parameters())


@torch.no_grad()
def val_loss(model, val: Tokens, cfg: LMConfig, device) -> float:
    model.eval()
    gen = np.random.default_rng(12345)
    tot = 0.0
    for _ in range(cfg.eval_batches):
        x, y = val.batch(cfg.batch_size, gen, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            tot += F.cross_entropy(model(x).float().view(-1, cfg.vocab_size), y.reshape(-1)).item()
    model.train()
    return tot / cfg.eval_batches


def main(cfg: LMConfig) -> dict | None:
    device = cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    lr_tag = f"{cfg.lr:g}".replace(".", "").replace("-", "")
    tag = f"{cfg.tag_prefix}_{cfg.attn}_{cfg.init}_lr{lr_tag}_s{cfg.seed}"
    out = Path(cfg.out_dir) / tag
    if cfg.skip_done and (out / "result.json").exists():
        print(f"skip {tag}")
        return None
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = LM(cfg).to(device)
    n_total = sum(p.numel() for p in model.parameters())
    n_attn = attn_params(model)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.95),
                            fused=device == "cuda")

    def lr_at(s):
        if s < cfg.warmup:
            return (s + 1) / cfg.warmup
        p = (s - cfg.warmup) / max(cfg.steps - cfg.warmup, 1)
        return cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    train = Tokens(Path(cfg.data_dir) / "train.bin", cfg.seq_len)
    val = Tokens(Path(cfg.data_dir) / "val.bin", cfg.seq_len)
    gen = np.random.default_rng(1000 + cfg.seed)
    curve, t0 = [], time.time()
    for step in range(cfg.steps):
        x, y = train.batch(cfg.batch_size, gen, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = F.cross_entropy(model(x).float().view(-1, cfg.vocab_size), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        if (step + 1) % cfg.eval_every == 0 or step == cfg.steps - 1:
            vl = val_loss(model, val, cfg, device)
            curve.append({"step": step + 1, "train_loss": float(loss.item()), "val_loss": vl})
            print(f"[{tag}] step {step + 1} train {loss.item():.3f} val {vl:.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
            if not math.isfinite(vl):
                break
    res = {"config": asdict(cfg), "optimizer": "AdamW (CRoPE used Muon)", "params_total": n_total,
           "params_attention": n_attn, "final_val_loss": curve[-1]["val_loss"], "curve": curve,
           "wall_sec": round(time.time() - t0, 1)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=2))
    print(f"[{tag}] params {n_total} (attention {n_attn}) final val {res['final_val_loss']:.4f}")
    return res


if __name__ == "__main__":
    main(tyro.cli(LMConfig))
