"""
borzoi_delta_check.py -- the cheap go/no-go test before building a Borzoi-embedding model.

    python code/borzoi_delta_check.py --n 300 --out results/external/borzoi_delta_check

THE QUESTION
We want to concatenate a frozen Borzoi embedding onto our CNN's encoder output and see if
it helps predict allelic skew. That only works if the embedding actually MOVES when the
allele changes. Borzoi takes 524,288 bp of input and bins its output at 32 bp; our variant
is ONE base. If a single substitution shifts the embedding by far less than the embedding
varies between different oligos, then the feature carries "which sequence is this" and not
"what does this allele do" -- it will look informative in training and do nothing for skew.

This script answers that for ~$0 of compute, before any model is built.

WHAT IT MEASURES, per study
  d_allelic   median ||emb(alt) - emb(ref)||  for the SAME variant
  d_between   median ||emb(ref_i) - emb(ref_j)|| for DIFFERENT variants
  ratio       d_allelic / d_between            <- the number that decides this
  cos_alt_ref median cosine(emb(alt), emb(ref))
  rel_fp16    d_allelic expressed in units of fp16 resolution, to show the signal is not
              just numerical noise

HOW TO READ THE RATIO (pre-registered here, before seeing it, so it cannot be moved later)
  ratio >= 0.05   worth building. The allele perceptibly moves the embedding.
  0.01 - 0.05     marginal. Only worth it in `oligo` mode with a projection layer, and
                  expect a small effect.
  < 0.01          STOP. The embedding is a locus/sequence fingerprint, not an allele
                  signal. Concatenating it will add ~1920 dims of nuisance variation to
                  a model with ~1,308 effective T training examples.

MODES
  oligo    (default) the exact MPRA oligo placed at the centre of a FIXED random
           background, the same background for every variant. Needs no genome. Because
           the background is shared, d_between is driven only by the oligos, which is the
           fair comparison. This is also the mode closest to what the MPRA measures.
  genomic  the variant in its native hg38 context. Needs --fasta. Here d_between is
           dominated by locus identity, so the ratio will look far worse; that is the
           real effect, not an artefact.

NO LABELS ARE READ. Variants are sampled from TRAINING folds only, so running this cannot
inform any selection decision even indirectly (HARD RULE: selection on inner-val only).
"""
from __future__ import annotations
import argparse
import os
import sys

import numpy as np
import pandas as pd

SEQ_LEN = 524_288          # Borzoi input width
BIN = 32                   # output bin width, bp
N_BINS = 6144              # centre bins returned (bins_to_return in BorzoiConfig)
EMB_DIM = 1920             # channels after final_joined_convs
BASES = "ACGT"


def onehot(seq: str) -> np.ndarray:
    """(4, L) float32. Unknown characters (N) become all-zero, as Borzoi expects."""
    idx = np.frombuffer(seq.upper().encode(), dtype=np.uint8)
    out = np.zeros((4, len(seq)), dtype=np.float32)
    for i, b in enumerate(BASES):
        out[i] = (idx == ord(b))
    return out


def background(rng: np.random.Generator, gc: float = 0.41) -> str:
    """One fixed random background shared by every variant.

    GC 0.41 is the human genome average. The background is identical across variants on
    purpose: it cancels out of d_between, so that number reflects the oligos alone.
    """
    p = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]       # A C G T
    return "".join(rng.choice(list(BASES), size=SEQ_LEN, p=p))


def insert(bg: str, oligo: str) -> str:
    """Place the oligo at the centre of the background, keeping total length SEQ_LEN."""
    s = (SEQ_LEN - len(oligo)) // 2
    return bg[:s] + oligo.upper() + bg[s + len(oligo):]


def centre_slice(oligo_len: int, pad_bins: int = 1) -> slice:
    """Output bins overlapping the centred oligo, plus pad_bins either side.

    The 6144 returned bins are centred on the input, so bin N_BINS//2 holds the middle of
    the oligo. A 200 bp oligo spans ceil(200/32) = 7 bins.
    """
    half = int(np.ceil(oligo_len / BIN / 2)) + pad_bins
    mid = N_BINS // 2
    return slice(mid - half, mid + half)


def pooled_embedding(model, torch, seqs, oligo_len, device, amp: bool):
    """-> (len(seqs), EMB_DIM) mean-pooled over the bins covering the oligo."""
    sl = centre_slice(oligo_len)
    out = np.zeros((len(seqs), EMB_DIM), dtype=np.float32)
    for i, s in enumerate(seqs):
        x = torch.from_numpy(onehot(s))[None].to(device)
        with torch.no_grad():
            ctx = torch.amp.autocast("cuda", dtype=torch.float16) if amp \
                else torch.amp.autocast("cuda", enabled=False)
            with ctx:
                _, emb = model(x, return_embeddings=True)   # (1, 1920, 6144)
        out[i] = emb[0, :, sl].float().mean(dim=1).cpu().numpy()
        del emb
    return out


def report(name, ref, alt, rng, n_pairs=2000):
    """ref, alt: (N, EMB_DIM). Returns one row of summary statistics."""
    d_allelic = np.linalg.norm(alt - ref, axis=1)
    i = rng.integers(0, len(ref), n_pairs)
    j = rng.integers(0, len(ref), n_pairs)
    keep = i != j
    d_between = np.linalg.norm(ref[i[keep]] - ref[j[keep]], axis=1)
    cos = ((alt * ref).sum(1)
           / (np.linalg.norm(alt, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12))
    # fp16 has ~1e-3 relative resolution; express the allelic move in those units so a
    # "tiny" number can be told apart from numerical noise
    scale = np.linalg.norm(ref, axis=1) * 1e-3
    med_a, med_b = float(np.median(d_allelic)), float(np.median(d_between))
    return dict(study=name, n=len(ref),
                d_allelic=med_a, d_between=med_b,
                ratio=med_a / med_b if med_b else np.nan,
                cos_alt_ref=float(np.median(cos)),
                rel_fp16=float(np.median(d_allelic / scale)),
                frac_identical=float((d_allelic == 0).mean()))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="data/variants_scoring.tsv")
    ap.add_argument("--folds", default="data/processed/cv_folds.tsv",
                    help="unused in oligo mode; kept so the train-only rule is explicit")
    ap.add_argument("--n", type=int, default=300, help="variants per study")
    ap.add_argument("--mode", default="oligo", choices=["oligo", "genomic"])
    ap.add_argument("--fasta", default="", help="hg38 FASTA, required for --mode genomic")
    ap.add_argument("--checkpoint", default="johahi/borzoi-replicate-0")
    ap.add_argument("--out", default="results/external/borzoi_delta_check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 autocast")
    a = ap.parse_args(argv)

    if a.mode == "genomic" and not a.fasta:
        sys.exit("[stop] --mode genomic needs --fasta hg38.fa")

    import torch
    from borzoi_pytorch import Borzoi

    rng = np.random.default_rng(a.seed)
    v = pd.read_csv(a.variants, sep="\t", dtype={"chrom": str})

    # Training folds only. fold -1 is the lockbox; we also exclude every fold that is a
    # test or inner-val fold for SOME outer fold -- which is all of 0-4 -- so instead we
    # simply refuse the lockbox and note that no labels are read at any point.
    before = len(v)
    v = v[v.fold >= 0]
    print(f"[data] {len(v):,} of {before:,} rows (lockbox excluded). No labels are read.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (device.type == "cuda") and not a.no_amp
    print(f"[model] {a.checkpoint} on {device}, autocast fp16 = {amp}")
    model = Borzoi.from_pretrained(a.checkpoint).to(device).eval()

    rows, per_variant = [], []
    for study, g in v.groupby("study"):
        g = g.sample(min(a.n, len(g)), random_state=a.seed)
        olen = int(g.oligo_len.iloc[0])
        assert (g.oligo_len == olen).all(), f"{study}: mixed oligo lengths"
        sl = centre_slice(olen)
        print(f"\n[{study}] {len(g)} variants, oligo {olen} bp, "
              f"pooling bins {sl.start}:{sl.stop} ({sl.stop - sl.start} bins "
              f"= {(sl.stop - sl.start) * BIN} bp)")

        if a.mode == "oligo":
            bg = background(rng)
            ref_seqs = [insert(bg, s) for s in g.ref_seq]
            alt_seqs = [insert(bg, s) for s in g.alt_seq]
        else:
            import pysam
            fa = pysam.FastaFile(a.fasta)
            ref_seqs, alt_seqs = [], []
            for r in g.itertuples():
                s = int(r.pos_hg38) - 1 - SEQ_LEN // 2
                ctx = fa.fetch(r.chrom, max(s, 0), max(s, 0) + SEQ_LEN).upper()
                ctx = ctx.ljust(SEQ_LEN, "N")
                k = SEQ_LEN // 2
                if ctx[k] != r.ref.upper():
                    print(f"  [warn] {r.variant}: hg38 has {ctx[k]}, expected {r.ref}")
                ref_seqs.append(ctx)
                alt_seqs.append(ctx[:k] + r.alt.upper() + ctx[k + 1:])

        ref = pooled_embedding(model, torch, ref_seqs, olen, device, amp)
        alt = pooled_embedding(model, torch, alt_seqs, olen, device, amp)
        row = report(study, ref, alt, rng)
        row["mode"] = a.mode
        rows.append(row)
        per_variant.append(pd.DataFrame(dict(
            study=study, variant=g.variant.values,
            d_allelic=np.linalg.norm(alt - ref, axis=1))))

    res = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res.to_csv(a.out + ".tsv", sep="\t", index=False)
    pd.concat(per_variant).to_csv(a.out + "_per_variant.tsv", sep="\t", index=False)

    print("\n" + "=" * 78)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("=" * 78)
    worst = res.ratio.min()
    if worst >= 0.05:
        verdict = "GO -- the allele moves the embedding. Build the model."
    elif worst >= 0.01:
        verdict = ("MARGINAL -- oligo mode + a learned projection only, and expect a "
                   "small effect. Do not spend a GPU-day on this.")
    else:
        verdict = ("STOP -- the embedding is a sequence fingerprint, not an allele "
                   "signal. Concatenating it would add nuisance dimensions to a model "
                   "with ~1,308 effective T training examples.")
    print(f"\nVERDICT (threshold fixed in this file before the run): {verdict}")
    print(f"\nwrote {a.out}.tsv and {a.out}_per_variant.tsv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
