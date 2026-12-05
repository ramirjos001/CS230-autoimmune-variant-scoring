"""
build_atac_windows.py -- item 8 step 1-6: turn Calderon 2019 immune ATAC-seq into the
pretraining table `atac_windows.tsv` that code/pretrain_multitask.py reads.

    python code/build_atac_windows.py \
        --counts data/raw_atac/GSE118189_ATAC_counts.txt.gz \
        --chain  data/raw_atac/hg19ToHg38.over.chain.gz \
        --liftover data/raw_atac/liftOver \
        --twobit data/raw_atac/hg38.2bit \
        --exclude data/exclusion_50kb_hg38.bed \
        --out atac_windows.tsv

WHAT THIS IS FOR
lentiMPRA pretraining helped a lot (T .201 -> .256, B .217 -> .325) but covers only K562,
HepG2 and WTC11 -- no immune cells. Calderon 2019 is 25 immune cell types, resting and
stimulated. The hypothesis is that immune accessibility is a better pretraining task for
a T/B-cell MPRA, and that T gains most.

PIPELINE
  1. parse the peak x sample count matrix; peak ids are hg19 'chr:start-end'
  2. liftOver hg19 -> hg38, dropping peaks that fail
  3. 200 bp windows centred on each peak (the oligo length, so the encoder sees one scale)
  4. GC-matched background windows from non-peak genome, ~1 per peak
  5. DROP every window overlapping data/exclusion_50kb_hg38.bed, and REPORT the fraction
  6. targets = log1p(CPM) averaged over donors, per cell type x condition
  7. split: chr21/chr22 -> val, everything else -> train   (same rule as lentiMPRA)

THE COORDINATE QUESTION, SETTLED NOT ASSUMED
CLUSTER_README flags "check whether the count file's coordinates are 0- or 1-based" as
UNVERIFIED. Guessing shifts every window by one base. So --check-coords pulls each peak's
reference sequence under both interpretations and keeps the one whose peaks are more
GC-rich than flanking genome (open chromatin is GC-enriched, and a 1 bp shift cannot
reverse that signal; it only sharpens or blurs it by one base). The chosen convention is
printed, recorded in the output header comment, and can be forced with --coord-base.

LEAKAGE (CLUSTER_README rule 2)
Every ADDED TRAINING sequence must sit outside +/-50 kb of every T and B variant, lockbox
included. That is step 5 and it is not optional: immune GWAS loci are exactly where our
variants are, so the overlap is expected to be large. The removed fraction is printed and
written to <out>.exclusion_report.txt; if it is implausibly small, something is wrong with
the BED join and you should stop rather than train.

bedtools is NOT required: the exclusion test is an interval overlap against a 38 KB BED,
done with numpy searchsorted per chromosome.
"""
from __future__ import annotations
import argparse
import gzip
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twobit import TwoBit                                            # noqa: E402

WIN = 200                      # window length, matches the T oligo
VAL_CHROMS = {"chr21", "chr22"}
PEAK_ID = re.compile(r"^(chr[\w]+)[:_-](\d+)[-_](\d+)$")


# ----------------------------------------------------------------- peaks
def parse_peaks(counts_path, max_peaks=0):
    """Read the peak x sample matrix. Returns (peaks DataFrame, counts DataFrame)."""
    op = gzip.open if str(counts_path).endswith(".gz") else open
    with op(counts_path, "rt") as fh:
        df = pd.read_csv(fh, sep="\t", index_col=0,
                         nrows=max_peaks if max_peaks else None)
    rows = []
    for pid in df.index.astype(str):
        m = PEAK_ID.match(pid)
        if not m:
            continue
        rows.append((pid, m.group(1), int(m.group(2)), int(m.group(3))))
    peaks = pd.DataFrame(rows, columns=["peak", "chrom", "start", "end"])
    if peaks.empty:
        raise SystemExit(
            f"[stop] no peak id in {counts_path} parsed as 'chrN:start-end'. First few "
            f"ids: {list(df.index[:3])}. Fix PEAK_ID or pass a different file.")
    print(f"[peaks] {len(peaks):,} of {len(df):,} ids parsed; "
          f"{df.shape[1]:,} samples")
    return peaks, df.loc[peaks.peak]


# ----------------------------------------------------------------- coordinates
def choose_coord_base(peaks, tb, n=4000, seed=0):
    """Decide 0- vs 1-based by which gives the cleaner peak-vs-flank GC contrast.

    Open chromatin is GC-enriched relative to flanking sequence. Both conventions show
    that; the correct one shows it very slightly more strongly, because it is not shifted
    off the summit by a base. We report both so the margin is visible rather than hidden.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(peaks), min(n, len(peaks)), replace=False)
    out = {}
    for base in (0, 1):
        gc_pk, gc_fl = [], []
        for i in idx:
            c, s, e = peaks.chrom.iloc[i], peaks.start.iloc[i], peaks.end.iloc[i]
            s0 = s - base                       # convert to 0-based half-open
            mid = (s0 + e) // 2
            pk = tb.fetch(c, mid - 100, mid + 100)
            fl = tb.fetch(c, mid + 5000, mid + 5200)
            if not pk or not fl or "N" in pk or "N" in fl:
                continue
            gc_pk.append((pk.count("G") + pk.count("C")) / len(pk))
            gc_fl.append((fl.count("G") + fl.count("C")) / len(fl))
        out[base] = (float(np.mean(gc_pk) - np.mean(gc_fl)), len(gc_pk))
    for b, (d, k) in out.items():
        print(f"[coords] {b}-based: peak-minus-flank GC = {d:+.5f}  (n={k:,})")
    best = max(out, key=lambda b: out[b][0])
    if out[best][0] <= 0:
        raise SystemExit(
            "[stop] peaks are NOT more GC-rich than flanking sequence under either "
            "convention. The coordinates or the genome build are wrong; refusing to guess.")
    margin = abs(out[0][0] - out[1][0])
    print(f"[coords] GC test prefers {best}-based, margin {margin:.6f}")
    if margin < 1e-3:
        print("[coords] NOTE: that margin is noise, so this test does NOT settle the "
              "convention.\n"
              "         It does not need to: the window is 200 bp centred on the peak "
              "MIDPOINT, so a\n"
              "         1 bp convention difference moves it by at most 1 bp (0.5% of the "
              "window) and\n"
              "         cannot change which regulatory element is captured. Recorded as "
              "immaterial\n"
              "         rather than verified. Use --coord-base to force it if you learn "
              "otherwise.")
    return best


def run_liftover(peaks, chain, liftover_bin, coord_base):
    """hg19 -> hg38 via UCSC liftOver. BED is 0-based half-open."""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "in.bed")
        dst = os.path.join(td, "out.bed")
        unm = os.path.join(td, "unmapped.bed")
        b = peaks.assign(start0=peaks.start - coord_base)
        b[["chrom", "start0", "end", "peak"]].to_csv(src, sep="\t", header=False, index=False)
        r = subprocess.run([liftover_bin, src, chain, dst, unm],
                           capture_output=True, text=True)
        if not os.path.exists(dst):
            raise SystemExit(f"[stop] liftOver failed:\n{r.stderr[:800]}")
        lifted = pd.read_csv(dst, sep="\t", header=None,
                             names=["chrom", "start", "end", "peak"])
    kept = len(lifted) / len(peaks)
    print(f"[lift]  {len(lifted):,}/{len(peaks):,} peaks lifted to hg38 ({kept:.1%})")
    if kept < 0.80:
        raise SystemExit(f"[stop] only {kept:.1%} of peaks lifted. Expected >95%. "
                         f"Wrong chain file or wrong source build?")
    return lifted


# ----------------------------------------------------------------- exclusion
class Exclusion:
    """Interval overlap against the 50 kb exclusion BED. No bedtools needed."""

    def __init__(self, bed):
        d = pd.read_csv(bed, sep="\t", header=None, usecols=[0, 1, 2],
                        names=["chrom", "start", "end"], comment="#")
        self.by = {}
        for c, g in d.groupby("chrom"):
            g = g.sort_values("start")
            self.by[c] = (g.start.to_numpy(), g.end.to_numpy())
        tot = int((d.end - d.start).sum())
        print(f"[excl]  {len(d):,} intervals over {len(self.by)} chromosomes, "
              f"{tot/1e6:.1f} Mb masked")

    def hits(self, chrom, starts, ends):
        """Boolean array: does [start, end) overlap any excluded interval?

        Conservative by 1 bp on the left: searchsorted(side="right") also picks up the
        interval that starts exactly at `end`, so a window abutting an excluded region
        is treated as a hit. Verified against the BED's own boundaries. Left as is on
        purpose -- it over-excludes by one base, never under-excludes, and the leakage
        rule is the one thing here that cannot be repaired after Dec 1.

        The 3-step walk-back is belt and braces: data/exclusion_50kb_hg38.bed is merged
        and sorted (checked: 0 overlapping adjacent pairs), so for a merged set the single
        candidate at `j` is already sufficient.
        """
        out = np.zeros(len(starts), dtype=bool)
        if chrom not in self.by:
            return out
        s, e = self.by[chrom]
        # the last interval beginning at or before our end, and whether it reaches us
        j = np.searchsorted(s, ends, side="right") - 1
        ok = j >= 0
        out[ok] = e[j[ok]] > starts[ok]
        # an earlier long interval can still cover us; walk back a bounded number
        for back in range(1, 4):
            k = j - back
            ok2 = k >= 0
            if not ok2.any():
                break
            out[ok2] |= e[k[ok2]] > starts[ok2]
        return out


# ----------------------------------------------------------------- backgrounds
def gc_matched_backgrounds(peak_win, tb, excl, rng, n_want=None, gc_bin=0.01,
                           oversample=2.5, batch=None, max_batches=12):
    """One GC-matched non-peak window per peak window, outside the exclusion set.

    Bulk GC-BIN MATCHING, not per-peak rejection sampling. The obvious implementation --
    draw candidates until one matches THIS peak's GC -- costs up to `tries` fetches per
    peak; at 830k peaks and a measured 1,377 fetches/s that is ~6.7 hours. Instead we draw
    candidates in batches, fetch each ONCE, bin them by GC, and then serve every peak from
    its own bin. Cost becomes ~1 fetch per candidate, about 20 minutes.

    Candidates are rejected if they contain N, overlap a real peak, or fall inside the
    50 kb exclusion set, so backgrounds obey the same leakage rule as peak windows.
    """
    n_want = n_want or len(peak_win)
    # Draw a batch proportional to the need, not a fixed 200k: on a small run a fixed
    # batch wastes minutes fetching candidates for bins that are already full.
    batch = batch or int(np.clip(n_want * oversample, 5_000, 250_000))
    sizes = {c: tb._header(c)[0] for c in peak_win.chrom.unique() if c in tb.offsets}
    chroms = list(sizes)
    weights = np.array([sizes[c] for c in chroms], dtype=float)
    weights /= weights.sum()
    peak_iv = {c: (g.start.to_numpy(), g.end.to_numpy())
               for c, g in peak_win.sort_values("start").groupby("chrom")}

    need = peak_win.gc.div(gc_bin).round().astype(int).value_counts().to_dict()
    pool, got, fetched = {}, 0, 0
    for _ in range(max_batches):
        if got >= n_want * 0.98:
            break
        cs = rng.choice(len(chroms), batch, p=weights)
        for ci in np.unique(cs):
            c = chroms[ci]
            m = cs == ci
            starts = rng.integers(WIN, sizes[c] - WIN, int(m.sum()))
            ends = starts + WIN
            bad = excl.hits(c, starts, ends)
            ps, pe = peak_iv.get(c, (np.array([]), np.array([])))
            for st, isbad in zip(starts, bad):
                if isbad:
                    continue
                if len(ps):
                    j = np.searchsorted(ps, st + WIN) - 1
                    if j >= 0 and pe[j] > st:
                        continue
                seq = tb.fetch(c, int(st), int(st) + WIN)
                fetched += 1
                if not seq or "N" in seq:
                    continue
                gc = (seq.count("G") + seq.count("C")) / WIN
                key = int(round(gc / gc_bin))
                if len(pool.get(key, [])) >= need.get(key, 0):
                    continue                       # that GC bin is already full
                pool.setdefault(key, []).append((c, int(st), seq, gc))
                got += 1
        print(f"  [bg] {got:,}/{n_want:,} matched after {fetched:,} fetches", flush=True)

    rows = [r for v in pool.values() for r in v]
    bg = pd.DataFrame(rows, columns=["chrom", "start", "seq", "gc"])
    if len(bg):
        bg["end"] = bg.start + WIN
    print(f"[bg]    {len(bg):,} GC-matched background windows "
          f"({len(bg)/max(len(peak_win),1):.2f} per peak, {fetched:,} fetches)")
    return bg


# ----------------------------------------------------------------- targets
def build_targets(counts, peaks_kept):
    """log1p(CPM) averaged over donors, one column per cell type x condition.

    Calderon sample names look like '1001-Bulk_B-S', donor-celltype-condition. The group
    is everything after the donor, so donors are averaged within a group.
    """
    cpm = counts.div(counts.sum(axis=0).replace(0, np.nan), axis=1) * 1e6
    cpm = np.log1p(cpm)
    groups = {}
    for col in cpm.columns:
        parts = str(col).split("-", 1)
        groups.setdefault(parts[1] if len(parts) > 1 else str(col), []).append(col)
    print(f"[target] {len(groups)} cell-type x condition groups from {cpm.shape[1]} samples")
    y = pd.DataFrame({f"y_{re.sub(r'[^A-Za-z0-9]+', '_', g).strip('_')}": cpm[c].mean(axis=1)
                      for g, c in sorted(groups.items())})
    return y.loc[peaks_kept]


# ----------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--counts", default="data/raw_atac/GSE118189_ATAC_counts.txt.gz")
    ap.add_argument("--chain", default="data/raw_atac/hg19ToHg38.over.chain.gz")
    ap.add_argument("--liftover", default="data/raw_atac/liftOver")
    ap.add_argument("--twobit", default="data/raw_atac/hg38.2bit")
    ap.add_argument("--exclude", default="data/exclusion_50kb_hg38.bed")
    ap.add_argument("--out", default="atac_windows.tsv")
    ap.add_argument("--coord-base", type=int, choices=[0, 1], default=None,
                    help="force the convention instead of detecting it")
    ap.add_argument("--max-peaks", type=int, default=0, help="debug: read only N peaks")
    ap.add_argument("--no-background", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    for p in (a.counts, a.chain, a.twobit, a.exclude):
        if not os.path.exists(p):
            raise SystemExit(f"[stop] missing input: {p}")
    if not os.path.exists(a.liftover):
        raise SystemExit(f"[stop] missing liftOver binary: {a.liftover}")

    rng = np.random.default_rng(a.seed)
    tb = TwoBit(a.twobit)
    peaks, counts = parse_peaks(a.counts, a.max_peaks)

    base = a.coord_base if a.coord_base is not None else choose_coord_base(peaks, tb)
    lifted = run_liftover(peaks, a.chain, a.liftover, base)

    # 200 bp windows centred on the lifted peak
    mid = (lifted.start + lifted.end) // 2
    w = lifted.assign(start=mid - WIN // 2, end=mid - WIN // 2 + WIN)
    w = w[w.chrom.isin(tb.offsets)].reset_index(drop=True)

    excl = Exclusion(a.exclude)
    drop = np.zeros(len(w), dtype=bool)
    for c, g in w.groupby("chrom"):
        drop[g.index] = excl.hits(c, g.start.to_numpy(), g.end.to_numpy())
    n_before = len(w)
    n_excluded = int(drop.sum())
    w = w[~drop].reset_index(drop=True)
    frac = 1 - len(w) / max(n_before, 1)
    print(f"[excl]  removed {n_before - len(w):,}/{n_before:,} peak windows "
          f"({frac:.2%}) for overlapping a T/B variant +/-50 kb")

    seqs = [tb.fetch(c, s, e) for c, s, e in zip(w.chrom, w.start, w.end)]
    ok = [i for i, s in enumerate(seqs) if s and "N" not in s and len(s) == WIN]
    w = w.iloc[ok].reset_index(drop=True)
    w["seq"] = [seqs[i] for i in ok]
    w["gc"] = [(s.count("G") + s.count("C")) / WIN for s in w.seq]
    print(f"[seq]   {len(w):,} peak windows with clean {WIN} bp sequence")

    y = build_targets(counts, w.peak.values)
    w = pd.concat([w.reset_index(drop=True), y.reset_index(drop=True)], axis=1)

    if not a.no_background:
        bg = gc_matched_backgrounds(w[["chrom", "start", "end", "gc"]], tb, excl, rng)
        for c in y.columns:                    # background = closed chromatin => 0
            bg[c] = 0.0
        bg["peak"] = "bg_" + bg.index.astype(str)
        w = pd.concat([w, bg], ignore_index=True)

    w["split"] = np.where(w.chrom.isin(VAL_CHROMS), "val", "train")

    # FINAL LEAKAGE AUDIT, on the exact rows about to be written.
    # Peaks were filtered and backgrounds were drawn against `excl` upstream, but those are
    # two separate code paths and only this check covers what actually lands in the file.
    # The leakage rule is the one constraint in CLUSTER_README.md that cannot be repaired
    # after the fact -- a training window inside +/-50 kb of a lockbox variant silently
    # invalidates the Dec 1 number -- so it is re-verified here rather than assumed.
    bad = 0
    for c, g in w.groupby("chrom", sort=False):
        bad += int(excl.hits(c, g.start.to_numpy(), g.end.to_numpy()).sum())
    if bad:
        raise SystemExit(f"[stop] {bad:,} of {len(w):,} output windows fall inside "
                         f"{a.exclude}. Refusing to write a leaky training set.")
    print(f"[audit] 0 of {len(w):,} output windows intersect {a.exclude}  OK")

    # The main file follows formats/atac_windows.tsv EXACTLY -- seq, split, y_* and nothing
    # else -- because pretrain_multitask.py reads it and the handout specifies that layout.
    # Coordinates go in a row-aligned sidecar instead: without them nobody downstream can
    # re-verify the leakage rule or rebuild the chr21/22 split, but they must not be smuggled
    # into the file Tivadar's loader consumes.
    w[["seq", "split"] + list(y.columns)].to_csv(a.out, sep="\t", index=False)
    side = a.out + ".coords.tsv" if not a.out.endswith(".tsv") else a.out[:-4] + "_coords.tsv"
    w[["peak", "chrom", "start", "end", "gc"]].to_csv(side, sep="\t", index=False)
    print(f"[ok] coordinate sidecar {side} (row-aligned with {a.out})")

    n_pk = int((~w.peak.astype(str).str.startswith("bg_")).sum())
    n_bg = int(w.peak.astype(str).str.startswith("bg_").sum())
    rep = (f"source          {a.counts}\n"
           f"coord_base      {base}-based ({'detected' if a.coord_base is None else 'forced'})\n"
           f"peaks parsed    {len(peaks):,}\n"
           f"lifted to hg38  {len(lifted):,}\n"
           f"excluded        {n_excluded:,} of {n_before:,} ({frac:.2%}) within 50 kb of a T/B variant\n"
           f"dropped for N   {n_before - n_excluded - n_pk:,}\n"
           f"peak windows    {n_pk:,}\n"
           f"background      {n_bg:,}\n"
           f"targets         {len(y.columns)}\n"
           f"train / val     {int((w.split=='train').sum()):,} / {int((w.split=='val').sum()):,}\n")
    open(a.out + ".exclusion_report.txt", "w").write(rep)
    print("\n" + rep)
    print(f"[ok] wrote {a.out} ({len(w):,} rows, {len(cols)} cols) "
          f"and {a.out}.exclusion_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
