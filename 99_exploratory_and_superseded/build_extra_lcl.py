"""Extra B-cell-lineage training data: lymphoblastoid (GM12878) MPRAs from MPRAVarDB.

Sources: Tewhey et al. 2016 and Abell et al. 2022, as reprocessed by MPRAVarDB (hg38).
MPRAVarDB has no oligo sequences, so we cut 150-nt hg38 windows with the variant at
index 75 (the design Fu et al. reuse from Tewhey et al.; rebuilding Fu's oligos this way
matches 298/300 exactly). Only continuous allelic effects are used (skew loss); the
studies' hit calls are not reproducible from MPRAVarDB, so emVar labels are left missing.

Leakage control: drop every extra variant within GAP_BP of any T- or B-cell dev/test
variant, so held-out regions stay unseen. Everything kept goes to training.

Writes data/processed/extra_lcl.tsv and data/processed/waterfall_extra.tsv (overwritten). The filter covers only milestone val/test variants, so these rows are not CV-safe (cnn.py --cv refuses --extra).
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, "code")
from twobit import TwoBit  # noqa: E402

GAP_BP = 50_000
FLANK_5, LEN = 75, 150
STUDIES = {"Tewhey": "LCL_Tewhey2016", "Abell": "LCL_Abell2022"}

log = []


def main():
    db = pd.read_csv("data/interim/mpravardb.tsv", sep="\t")
    db["chrom"] = db.chrom.str.replace("chr", "")
    db["pos"] = db.chromStart + 1
    core = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str})
    held = core[core.split.isin(["val", "test"])]
    held_pos = {c: np.sort(g.pos.to_numpy()) for c, g in held.groupby("chrom")}
    genome = TwoBit("data/raw/genome/hg38.2bit")

    out = []
    for key, name in STUDIES.items():
        x = db[db.mpraStudy.str.contains(key) & (db.cellLine == "GM12878")].copy()
        log.append((name, "MPRAVarDB rows (GM12878)", len(x)))
        x = x[x.log2FC.notna() & x.pvalue.notna()]
        log.append((name, "With allelic statistics", len(x)))
        x = x[x.ref.str.fullmatch("[ACGT]") & x.alt.str.fullmatch("[ACGT]")]
        log.append((name, "SNVs", len(x)))

        near = np.zeros(len(x), dtype=bool)
        for i, (c, p) in enumerate(zip(x.chrom, x.pos)):
            hp = held_pos.get(c)
            if hp is not None and len(hp):
                k = np.searchsorted(hp, p)
                d = min(abs(hp[min(k, len(hp) - 1)] - p), abs(hp[max(k - 1, 0)] - p))
                near[i] = d <= GAP_BP
        x = x[~near]
        log.append((name, f"Not within {GAP_BP // 1000} kb of a dev/test variant", len(x)))

        seqs = [genome.fetch("chr" + c, p - 1 - FLANK_5, p - 1 - FLANK_5 + LEN)
                for c, p in zip(x.chrom, x.pos)]
        x["ref_seq"] = seqs
        ok = x.ref_seq.notna() & ~x.ref_seq.fillna("N").str.contains("N")
        ok &= x.ref_seq.str[FLANK_5] == x.ref
        x = x[ok].copy()
        x["alt_seq"] = x.ref_seq.str[:FLANK_5] + x.alt + x.ref_seq.str[FLANK_5 + 1:]
        log.append((name, "Reference base matches hg38", len(x)))

        # standard error from the two-sided p-value: se = |effect| / z
        z = norm.isf(np.clip(x.pvalue.to_numpy(), 1e-300, 1.0) / 2)
        se = np.abs(x.log2FC.to_numpy()) / np.maximum(z, 1e-3)
        se = np.where(se > 0, se, np.nan)
        out.append(pd.DataFrame({
            "study": name, "variant": x.rsid.values, "chrom": x.chrom.values, "pos": x.pos.values,
            "ref": x.ref.values, "alt": x.alt.values, "ref_seq": x.ref_seq.values,
            "alt_seq": x.alt_seq.values, "label": np.nan, "active": 1,
            "skew": x.log2FC.values, "skew_se": se, "act_ref": np.nan, "act_alt": np.nan,
            "group": -1, "split": "train", "fdr": x.fdr.values,
        }))
    df = pd.concat(out, ignore_index=True)
    df.to_csv("data/processed/extra_lcl.tsv", sep="\t", index=False)
    w = pd.DataFrame(log, columns=["study", "step", "variants"])
    w.to_csv("data/processed/waterfall_extra.tsv", sep="\t", index=False)
    print(w.to_string(index=False))
    print(df.groupby("study").agg(n=("variant", "size"), fdr05=("fdr", lambda f: (f < 0.05).sum()),
                                   skew_sd=("skew", "std")))


if __name__ == "__main__":
    main()
