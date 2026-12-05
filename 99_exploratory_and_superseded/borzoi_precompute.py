"""
borzoi_precompute.py -- cache a frozen Borzoi embedding for every allele of every variant.

    python code/borzoi_precompute.py --shard 0 --n_shards 4

WHY PRECOMPUTE
Borzoi runs at ~25 sequences/s on an H100 and its weights are frozen, so running it inside
the training loop would multiply every CV fold by hours for no benefit. One pass over
45,263 variants x 2 alleles is ~59 GPU-minutes; after that, training cost is unchanged.

WHAT IT WRITES, per shard
    results/external/borzoi_emb_<mode>_shard<i>of<n>.npz
        study    (N,)        'T' / 'B'
        variant  (N,)        variant id, the join key to variants_scoring.tsv
        ref      (N, 1920)   float16, mean-pooled over the bins covering the oligo
        alt      (N, 1920)   float16
Merge with --merge. The merged file is ~348 MB in float16.

THE FIXED BACKGROUND (oligo mode)
Each oligo is placed at the centre of a random background of the model's full 524,288 bp
input. The background is derived from --seed and the STUDY NAME only, never from the shard
index, so every shard builds a byte-identical background and the shards are poolable. The
background is also identical across variants within a study, so it cancels out of any
ref-vs-alt or variant-vs-variant comparison. Record the seed in RUN_NOTES.md: the
embeddings are reproducible only with it.

NO LABELS ARE READ. The lockbox (fold -1) IS embedded -- the embedding is a deterministic
function of sequence alone, so computing it leaks nothing, and the lockbox must be
scorable later without re-running Borzoi.

CAVEAT measured by code/borzoi_delta_check.py before this was written: cos(ref, alt) is
0.999, i.e. the allelic signal is a ~0.1% residual on a vector dominated by "which
sequence is this". Use the difference, and project before feeding the raw vector to the
activity head.
"""
from __future__ import annotations
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from borzoi_delta_check import (SEQ_LEN, EMB_DIM, BASES, onehot, insert,  # noqa: E402
                                centre_slice)


def study_background(study: str, seed: int, gc: float = 0.41) -> str:
    """Deterministic from (study, seed) alone -- NOT from the shard index.

    Note sum(ord(...)) rather than hash(): Python salts string hashing per process, so
    hash() would give a different background in every shard and silently make the shards
    unpoolable.
    """
    rng = np.random.default_rng([seed, sum(ord(c) for c in study)])
    p = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
    return "".join(rng.choice(list(BASES), size=SEQ_LEN, p=p))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="data/variants_scoring.tsv")
    ap.add_argument("--mode", default="oligo", choices=["oligo"],
                    help="genomic mode needs hg38 and is not implemented here")
    ap.add_argument("--checkpoint", default="johahi/borzoi-replicate-0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0, help="background seed; RECORD THIS")
    ap.add_argument("--outdir", default="results/external")
    ap.add_argument("--merge", action="store_true", help="merge shards and exit")
    ap.add_argument("--no-amp", action="store_true")
    a = ap.parse_args(argv)

    os.makedirs(a.outdir, exist_ok=True)
    merged = os.path.join(a.outdir, f"borzoi_emb_{a.mode}.npz")

    if a.merge:
        parts = sorted(glob.glob(os.path.join(
            a.outdir, f"borzoi_emb_{a.mode}_shard*of{a.n_shards}.npz")))
        if len(parts) != a.n_shards:
            sys.exit(f"[stop] found {len(parts)} of {a.n_shards} shards; refusing to "
                     f"merge a partial set:\n  " + "\n  ".join(parts))
        d = [np.load(p, allow_pickle=False) for p in parts]
        out = {k: np.concatenate([x[k] for x in d]) for k in ("study", "variant", "ref", "alt")}
        n_exp = len(pd.read_csv(a.variants, sep="\t", usecols=["variant"]))
        assert len(out["variant"]) == n_exp, \
            f"merged {len(out['variant'])} rows, expected {n_exp}"
        assert len(set(zip(out["study"], out["variant"]))) == n_exp, "duplicate keys"
        np.savez(merged, **out)
        print(f"[ok] {merged}: {n_exp:,} variants x 2 alleles x {EMB_DIM} dims "
              f"({os.path.getsize(merged)/1e6:.0f} MB)")
        return 0

    outp = os.path.join(a.outdir,
                        f"borzoi_emb_{a.mode}_shard{a.shard}of{a.n_shards}.npz")
    if os.path.exists(outp):
        print(f"[skip] {outp} exists (resumable; delete to recompute)")
        return 0

    import torch
    from borzoi_pytorch import Borzoi

    v = pd.read_csv(a.variants, sep="\t", dtype={"chrom": str})
    v = v.sort_values(["study", "variant"]).reset_index(drop=True)   # stable shard order
    v = v.iloc[a.shard::a.n_shards].reset_index(drop=True)
    print(f"[shard] {a.shard+1}/{a.n_shards}: {len(v):,} variants "
          f"({(v.fold < 0).sum():,} lockbox, embedded on purpose -- sequence only)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not a.no_amp
    model = Borzoi.from_pretrained(a.checkpoint).to(device).eval()
    print(f"[model] {a.checkpoint} on {device}, fp16 autocast {amp}")

    bg = {s: study_background(s, a.seed) for s in v.study.unique()}
    for s, b in bg.items():
        print(f"[bg] {s}: len {len(b):,} GC {sum(c in 'GC' for c in b[:50000])/50000:.3f}")

    ref = np.zeros((len(v), EMB_DIM), dtype=np.float16)
    alt = np.zeros_like(ref)
    t0 = time.time()
    for i, r in enumerate(v.itertuples()):
        sl = centre_slice(int(r.oligo_len))
        for arr, oligo in ((ref, r.ref_seq), (alt, r.alt_seq)):
            x = torch.from_numpy(onehot(insert(bg[r.study], oligo)))[None].to(device)
            with torch.no_grad():
                if amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        _, e = model(x, return_embeddings=True)
                else:
                    _, e = model(x, return_embeddings=True)
            arr[i] = e[0, :, sl].float().mean(dim=1).cpu().numpy().astype(np.float16)
            del e
        if (i + 1) % 250 == 0 or i + 1 == len(v):
            el = time.time() - t0
            print(f"  [{i+1:>6,}/{len(v):,}] {2*(i+1)/el:5.1f} seq/s  "
                  f"elapsed {el/60:5.1f} min  eta {(len(v)-i-1)*el/(i+1)/60:5.1f} min",
                  flush=True)

    np.savez(outp, study=v.study.to_numpy().astype("U2"),
             variant=v.variant.to_numpy().astype("U64"), ref=ref, alt=alt)
    print(f"[ok] wrote {outp} ({os.path.getsize(outp)/1e6:.0f} MB) "
          f"in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
