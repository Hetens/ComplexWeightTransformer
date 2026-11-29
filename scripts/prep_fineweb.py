"""Tokenize a slice of FineWeb-Edu (sample-10BT) with GPT-2 BPE into uint16 train.bin / val.bin.

For experiments.lm_crope. One parquet shard of the 10BT sample holds several hundred million tokens,
more than the 197M a run reads, so a single shard is downloaded. The last `val_tokens` tokens go to
val.bin (documents are not split between the two files).

    uv run --with huggingface_hub --with pyarrow --with tiktoken python scripts/prep_fineweb.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/fineweb_edu")
ap.add_argument("--shard", default="sample/10BT/000_00000.parquet")
ap.add_argument("--max-tokens", type=int, default=400_000_000)
ap.add_argument("--val-tokens", type=int, default=5_000_000)
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
path = hf_hub_download("HuggingFaceFW/fineweb-edu", args.shard, repo_type="dataset", cache_dir=str(out / "hf"))
enc = tiktoken.get_encoding("gpt2")
eot = enc.eot_token
buf, n = [], 0
pf = pq.ParquetFile(path)
for rg in range(pf.num_row_groups):
    texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
    for ids in enc.encode_ordinary_batch(texts, num_threads=8):
        buf.append(np.asarray(ids + [eot], dtype=np.uint16))
        n += len(ids) + 1
    print(f"row group {rg}: {n / 1e6:.0f}M tokens", flush=True)
    if n >= args.max_tokens + args.val_tokens:
        break
allt = np.concatenate(buf)
val, train = allt[-args.val_tokens:], allt[:-args.val_tokens]
train.tofile(out / "train.bin")
val.tofile(out / "val.bin")
print(f"train {len(train) / 1e6:.0f}M tokens, val {len(val) / 1e6:.1f}M -> {out}")
