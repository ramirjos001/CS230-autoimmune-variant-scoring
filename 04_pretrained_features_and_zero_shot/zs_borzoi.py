"""Item 9: Borzoi zero-shot variant scoring, genomic mode (docs/cluster_bundle_README.md, Item 9).

  python code/zs_borzoi.py VARIANTS TARGETS HG38_2BIT OUT_DIR [--limit N] [--chunk 500]
  python code/zs_borzoi.py VARIANTS TARGETS HG38_2BIT OUT_DIR --merge

VARIANTS: TSV study, variant, chrom, pos_hg38 (1-based), ref, alt (the 45,212 variants whose
hg38 base matches ref; see results/zs_mpralegnet/zs_mpralegnet_failed.tsv for the rest).
Model: borzoi-pytorch johahi/borzoi-replicate-0 (one replicate, forward strand only, fp16
autocast). Input: 524,288 bp of hg38 centred on the variant (variant at input index 262,144;
off-chromosome positions padded with N = all-zero, as Borzoi expects). Output bins: 6,144 x 32 bp
covering the central 196,608 bp, so the variant is the first base of bin 3072.
Score per track: log2(1 + sum of bins 3071..3073) (96 bp around the variant); delta = alt - ref.
Tracks: DNASE / ATAC / CAGE / RNA whose description matches an immune or control cell type
(TRACK_RX), not ChIP. Chunks of --chunk variants are written as OUT_DIR/chunk_<i>.npz and skipped
if present, so the run resumes after an interruption. --merge writes zs_borzoi_genomic.tsv.gz,
zs_borzoi_tracks.tsv and zs_borzoi_failed.tsv.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twobit import TwoBit  # noqa: E402

SEQ_LEN, HALF, BIN0 = 524_288, 262_144, 3072
BINS = slice(BIN0 - 1, BIN0 + 2)
# embeddings (added 2026-11-30, same forward pass): 1,920-d final_joined_convs output, mean over
# the 3 bins of BINS (EMB3, 96 bp) and over 11 bins 3067..3077 (EMB11, 352 bp); emb_<i>.npz, fp16
EMB3, EMB11 = BINS, slice(BIN0 - 5, BIN0 + 6)
AGG = "log2(1+sum bins 3071-3073, 96bp), fwd only, replicate-0, fp16"
ASSAYS = {"DNASE", "ATAC", "CAGE", "RNA"}
TRACK_RX = (r"T.cell|T-cell|CD4|CD8|B.cell|B-cell|GM12878|lymphocyte|PBMC|Jurkat|natural killer|"
            r"NK cell|monocyte|K562|HepG2|thymus|Treg|helper")


def tracks(path):
    t = pd.read_csv(path, sep="\t", index_col=0)
    t["assay"] = t.description.str.split(":").str[0]
    keep = t.assay.isin(ASSAYS) & t.description.str.contains(TRACK_RX, case=False, regex=True)
    return t[keep]


def onehot(seq):
    idx = np.frombuffer(seq.encode(), dtype=np.uint8)
    return np.stack([idx == ord(b) for b in "ACGT"]).astype(np.float32)


def window(g, chrom, pos0):
    size = g._header(chrom)[0]
    s, e = pos0 - HALF, pos0 + HALF
    seq = g.fetch(chrom, max(s, 0), min(e, size))
    return "N" * max(0, -s) + seq + "N" * max(0, e - size)


def run(a):
    import torch
    from borzoi_pytorch import Borzoi
    v = pd.read_csv(a.variants, sep="\t")
    if a.limit:
        v = v.iloc[:a.limit]
    T = tracks(a.targets)
    ti = torch.tensor(T.index.to_numpy())
    print(f"{len(v)} variants, {len(T)} tracks", flush=True)
    g = TwoBit(a.genome)
    model = Borzoi.from_pretrained("johahi/borzoi-replicate-0").cuda().eval()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time(); done = 0
    starts = list(enumerate(range(0, len(v), a.chunk)))
    path = lambda kind, c: os.path.join(a.out, f"{kind}_{c:04d}.npz")
    # pass 1: chunks still missing track scores (save tracks + embeddings);
    # pass 2: chunks that have tracks but no embeddings (backfill; tracks not rewritten)
    todo = [(c, lo) for c, lo in starts if not os.path.exists(path("chunk", c))] + \
           [(c, lo) for c, lo in starts if os.path.exists(path("chunk", c)) and not os.path.exists(path("emb", c))]
    for c, lo in todo:
        need_tr = not os.path.exists(path("chunk", c))
        sub = v.iloc[lo:lo + a.chunk]
        R = np.zeros((len(sub), len(T)), np.float32); A = np.zeros_like(R)
        E = {k: np.zeros((len(sub), 1920), np.float16) for k in ("ref3", "alt3", "ref11", "alt11")}
        for i, r in enumerate(sub.itertuples()):
            pos0 = int(r.pos_hg38) - 1
            ref = window(g, r.chrom, pos0)
            assert len(ref) == SEQ_LEN and ref[HALF] == r.ref.upper(), (r.variant, ref[HALF])
            alt = ref[:HALF] + r.alt.upper() + ref[HALF + 1:]
            x = torch.from_numpy(np.stack([onehot(ref), onehot(alt)])).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                y, e = model(x, return_embeddings=True)         # (2, 7611, 6144), (2, 1920, 6144)
            if need_tr:
                s = torch.log2(1 + y[:, ti.cuda(), BINS].float().sum(-1)).cpu().numpy()
                R[i], A[i] = s[0], s[1]
            e3 = e[:, :, EMB3].float().mean(-1).cpu().numpy(); e11 = e[:, :, EMB11].float().mean(-1).cpu().numpy()
            E["ref3"][i], E["alt3"][i], E["ref11"][i], E["alt11"][i] = e3[0], e3[1], e11[0], e11[1]
            done += 1
            if done % 50 == 0:
                el = time.time() - t0
                print(f"  {done} variants  {el:.0f}s  {done / el:.2f} var/s  (chunk {c}, tracks {need_tr})", flush=True)
        if need_tr:
            np.savez(path("chunk", c), study=sub.study.to_numpy(), variant=sub.variant.to_numpy(), ref=R, alt=A)
        np.savez(path("emb", c), study=sub.study.to_numpy(), variant=sub.variant.to_numpy(), **E)
    print(f"done {done} variant passes in {time.time() - t0:.0f}s", flush=True)


def merge(a):
    T = tracks(a.targets)
    ids = [f"borzoi_{i}" for i in T.index]
    parts = []
    for f in sorted(glob.glob(os.path.join(a.out, "chunk_*.npz"))):
        z = np.load(f, allow_pickle=True)
        n, k = z["ref"].shape
        parts.append(pd.DataFrame(dict(study=np.repeat(z["study"], k), variant=np.repeat(z["variant"], k),
                                       track_id=np.tile(ids, n), ref_score=z["ref"].ravel(),
                                       alt_score=z["alt"].ravel(),
                                       delta=(z["alt"] - z["ref"]).ravel(), aggregation=AGG)))
    d = pd.concat(parts)
    d.to_csv(os.path.join(a.out, "zs_borzoi_genomic.tsv.gz"), sep="\t", index=False)
    pd.DataFrame(dict(track_id=ids, assay=T.assay.to_numpy(),
                      cell_type=T.description.str.split(":", n=1).str[1].to_numpy(), condition="",
                      strand=T.identifier.str[-1].map({"+": "+", "-": "-"}).fillna(".").to_numpy(),
                      description=T.description.to_numpy())
                 ).to_csv(os.path.join(a.out, "zs_borzoi_tracks.tsv"), sep="\t", index=False)
    v = pd.read_csv(a.variants, sep="\t")
    got = set(zip(d.study, d.variant))
    miss = v[[(s, x) not in got for s, x in zip(v.study, v.variant)]]
    miss[["study", "variant"]].assign(reason="not scored (run incomplete)").to_csv(
        os.path.join(a.out, "zs_borzoi_failed.tsv"), sep="\t", index=False)
    print(f"merged {d.variant.nunique()} variants x {len(ids)} tracks; {len(miss)} not scored")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("variants", "targets", "genome", "out"):
        ap.add_argument(x)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    merge(a) if a.merge else run(a)
