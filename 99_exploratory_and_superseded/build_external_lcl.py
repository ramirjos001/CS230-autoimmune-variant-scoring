"""Outside test set for use case B: lymphoblastoid (GM12878) MPRAs never used to train the
main models. Sources: Tewhey et al. 2016 and Abell et al. 2022, as reprocessed by MPRAVarDB.

Kept: SNVs more than GAP_BP from every T- or B-cell *training* variant, so the regions are
unseen by any model trained on variants.tsv. Sequences: 150-nt hg38 windows, variant at index
75 (the Tewhey design Fu et al. reuse). Labels: allelic effect at the study's FDR < 0.05
(an approximation of each study's emVar calls); skew = MPRAVarDB log2FC (alt vs ref).
Locus groups (single linkage, GAP_BP) are used for bootstrap CIs.

Models trained with --extra 1 saw some of these variants, so they must not be scored here.
CV models (cnn.py --cv) must not be scored here either: the set is filtered only against milestone
training variants, and under CV the milestone val/test loci are training folds.
Writes data/processed/external_lcl_test.tsv.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
from twobit import TwoBit  # noqa: E402

GAP_BP = 50_000
FLANK_5, LEN = 75, 150
STUDIES = {"Tewhey": "LCL_Tewhey2016", "Abell": "LCL_Abell2022"}


def nearest(sorted_pos, p):
    k = np.searchsorted(sorted_pos, p)
    return min(abs(sorted_pos[min(k, len(sorted_pos) - 1)] - p), abs(sorted_pos[max(k - 1, 0)] - p))


def main():
    db = pd.read_csv("data/interim/mpravardb.tsv", sep="\t")
    db["chrom"] = db.chrom.str.replace("chr", "")
    db["pos"] = db.chromStart + 1
    core = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str})
    train_pos = {c: np.sort(g.pos.to_numpy()) for c, g in core[core.split == "train"].groupby("chrom")}
    genome = TwoBit("data/raw/genome/hg38.2bit")

    out, log = [], []
    for key, name in STUDIES.items():
        x = db[db.mpraStudy.str.contains(key) & (db.cellLine == "GM12878")
               & db.log2FC.notna() & db.pvalue.notna() & db.fdr.notna()]
        x = x[x.ref.str.fullmatch("[ACGT]") & x.alt.str.fullmatch("[ACGT]")]
        x = x.drop_duplicates(["chrom", "pos", "alt"])
        log.append((name, "SNVs with allelic statistics", len(x)))
        far = np.array([c not in train_pos or nearest(train_pos[c], p) > GAP_BP
                        for c, p in zip(x.chrom, x.pos)])
        x = x[far].copy()
        log.append((name, f"> {GAP_BP // 1000} kb from every T/B training variant", len(x)))
        seqs = [genome.fetch("chr" + c, p - 1 - FLANK_5, p - 1 - FLANK_5 + LEN)
                for c, p in zip(x.chrom, x.pos)]
        x["ref_seq"] = seqs
        ok = x.ref_seq.notna() & ~x.ref_seq.fillna("N").str.contains("N")
        ok &= x.ref_seq.str[FLANK_5] == x.ref
        x = x[ok].copy()
        x["alt_seq"] = x.ref_seq.str[:FLANK_5] + x.alt + x.ref_seq.str[FLANK_5 + 1:]
        log.append((name, "Reference base matches hg38", len(x)))

        # locus groups within this study: single linkage on position, GAP_BP gap
        x = x.sort_values(["chrom", "pos"])
        new = (x.chrom != x.chrom.shift()) | (x.pos.diff() > GAP_BP)
        x["group"] = np.cumsum(new.to_numpy())
        out.append(pd.DataFrame({
            "study": name, "variant": x.rsid.values, "chrom": x.chrom.values, "pos": x.pos.values,
            "ref": x.ref.values, "alt": x.alt.values, "ref_seq": x.ref_seq.values,
            "alt_seq": x.alt_seq.values, "label": (x.fdr < 0.05).astype(int).values, "active": 1,
            "skew": x.log2FC.values, "fdr": x.fdr.values, "group": x.group.values,
        }))
        log.append((name, "Positives (FDR < 0.05)", int((x.fdr < 0.05).sum())))
        log.append((name, "Locus groups", int(x.group.nunique())))
    df = pd.concat(out, ignore_index=True)
    df.to_csv("data/processed/external_lcl_test.tsv", sep="\t", index=False)
    print(pd.DataFrame(log, columns=["study", "step", "n"]).to_string(index=False))


if __name__ == "__main__":
    main()
