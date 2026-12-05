"""Pretraining data: ENCODE lentiMPRA element activity (Agarwal et al. 2025, Nature).

Inputs: data/raw/lentimpra/{K562,HepG2,WTC11}.bed.gz, the ENCODE "element quantifications"
BED files (GRCh38) of the large-scale libraries ENCSR382BVV (K562), ENCSR022GQD (HepG2) and
ENCSR244FWB (WTC11). Column 7 is the element's log2(RNA/DNA) activity. Each 200-bp element
was tested in both orientations, listed as separate rows with strand +/-.

Sequences are cut from hg38 (BED is 0-based) and reverse-complemented for '-' rows.
Leakage control (--exclude): drop every element whose midpoint is within GAP_BP + 100 bp of a T/B
milestone val/test variant (devtest, default -> lentimpra.tsv; NOT CV-safe) or of any T/B variant
(all -> lentimpra_cvsafe.tsv, waterfall_lentimpra_cvsafe.tsv; required before cnn.py --cv --init).
Elements on contigs with no T/B variant (e.g. alt contigs) are not distance-filtered.
chr21 and chr22 are held out as the pretraining validation set.

Writes data/processed/lentimpra.tsv and data/processed/waterfall_lentimpra.tsv.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
from twobit import TwoBit  # noqa: E402

GAP_BP = 50_000
CELLS = ["K562", "HepG2", "WTC11"]
VAL_CHROMS = {"chr21", "chr22"}
COLS = ["chrom", "start", "end", "name", "score", "strand", "act", "c8", "c9", "c10", "c11"]
COMP = str.maketrans("ACGT", "TGCA")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", default="devtest", choices=["devtest", "all"],
                    help="devtest: drop elements near T/B val/test variants (milestone); "
                         "all: near any T/B variant, required before CV fine-tuning")
    args = ap.parse_args()
    suffix = "" if args.exclude == "devtest" else "_cvsafe"
    core = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str})
    held = core if args.exclude == "all" else core[core.split.isin(["val", "test"])]
    held_pos = {"chr" + c: np.sort(g.pos.to_numpy()) for c, g in held.groupby("chrom")}
    genome = TwoBit("data/raw/genome/hg38.2bit")
    log, out = [], []
    for cell in CELLS:
        x = pd.read_csv(f"data/raw/lentimpra/{cell}.bed.gz", sep="\t", header=None, names=COLS)
        log.append((cell, "Elements x orientations in ENCODE file", len(x)))
        x = x[(x.end - x.start == 200) & x.act.notna() & x.chrom.isin(genome.offsets)]
        log.append((cell, "200 bp, with activity", len(x)))

        mid = ((x.start + x.end) // 2).to_numpy()
        near = np.zeros(len(x), dtype=bool)
        for c in x.chrom.unique():
            hp = held_pos.get(c)
            if hp is None or not len(hp):
                continue
            m = (x.chrom == c).to_numpy()
            k = np.clip(np.searchsorted(hp, mid[m]), 1, len(hp) - 1)
            d = np.minimum(np.abs(hp[k] - mid[m]), np.abs(hp[k - 1] - mid[m]))
            if len(hp) == 1:
                d = np.abs(hp[0] - mid[m])
            near[m] = d <= GAP_BP + 100
        x = x[~near]
        which = "any T/B" if args.exclude == "all" else "a T/B dev/test"
        log.append((cell, f"Not within {GAP_BP // 1000} kb of {which} variant", len(x)))

        seqs = [genome.fetch(c, s, e) for c, s, e in zip(x.chrom, x.start, x.end)]
        seqs = [s[::-1].translate(COMP) if st == "-" else s for s, st in zip(seqs, x.strand)]
        x = x.assign(seq=seqs)
        x = x[~x.seq.str.contains("N")]
        log.append((cell, "No N bases", len(x)))
        out.append(pd.DataFrame({
            "cell": cell, "name": x.name.values, "chrom": x.chrom.values, "start": x.start.values,
            "strand": x.strand.values, "seq": x.seq.values, "act": x.act.values,
            "split": np.where(x.chrom.isin(VAL_CHROMS), "val", "train"),
        }))
    df = pd.concat(out, ignore_index=True)
    df.to_csv(f"data/processed/lentimpra{suffix}.tsv", sep="\t", index=False)
    w = pd.DataFrame(log, columns=["cell", "step", "rows"])
    w.to_csv(f"data/processed/waterfall_lentimpra{suffix}.tsv", sep="\t", index=False)
    print(w.to_string(index=False))
    print(df.groupby(["cell", "split"]).size().unstack())


if __name__ == "__main__":
    main()
