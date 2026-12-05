"""Noise ceiling of the primary metric (skew rho = Spearman(predicted delta, measured skew) on
active CV-pool variants): the rho a perfect predictor of the true skew would reach, given that the
measured skew is noisy.

  python code/noise_ceiling.py        # -> results/noise_ceiling.tsv

Two estimates per library:
- se:  from the published per-variant skew SEs. reliability = 1 - mean(SE^2) / var(skew); the
       Spearman ceiling is simulated: true skews = observed skews shrunk to the noise-corrected
       variance (keeps the heavy-tailed shape), re-measured with each variant's own SE (200 draws).
- rep: from replicate counts (B only: GSE254502, 6 RNA replicates ebv1-6, 4 plasmid control3-6).
       Skew is recomputed from CPMs (it matches the published Log2Skew, Spearman 1.000). Split-half
       Spearman over the 30 fully independent splits (3 vs 3 RNA, 2 vs 2 plasmid), Spearman-Brown
       to full depth, ceiling = sqrt(reliability). Barcode or oligo effects shared by all replicates
       count as signal here, so this is an upper bound.
T replicate counts (GEO GSE297471, OLJR.C counts) are not downloaded; T has only the 'se' estimate.
"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def cv_active(study):
    v = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str},
                    usecols=["study", "variant", "ref", "alt", "active", "skew", "skew_se", "label"])
    f = pd.read_csv("data/processed/cv_folds.tsv", sep="\t")[["study", "variant", "fold"]]
    d = v[v.study == study].merge(f, on=["study", "variant"])
    return d[(d.fold >= 0) & (d.active == 1) & d["skew"].notna()].reset_index(drop=True)


def se_ceiling(d, rng):
    d = d[d.skew_se.notna()]
    y, se = d["skew"].to_numpy(), d.skew_se.to_numpy()
    rel = max(0.0, 1 - np.mean(se ** 2) / y.var())
    t = y.mean() + (y - y.mean()) * np.sqrt(rel)
    sims = [spearmanr(t, t + rng.normal(0, se)).correlation for _ in range(200)]
    return dict(n=len(d), reliability=rel, ceiling=float(np.mean(sims)),
                lo=float(np.percentile(sims, 2.5)), hi=float(np.percentile(sims, 97.5)),
                mean_se2=float(np.mean(se ** 2)), var_skew=float(y.var()))


def rep_ceiling_B(d):
    c = pd.read_csv("data/raw/bcell/GSE254502_Combined_oligo_counts.txt.gz", sep="\t").set_index("Oligo")
    R, D = [f"ebv{i}" for i in range(1, 7)], [f"control{i}" for i in range(3, 7)]
    cpm = c / c.sum() * 1e6
    pc = 0.5 / np.median(c.sum()) * 1e6
    ro, ao = d.variant + ":" + d.ref, d.variant + ":" + d.alt
    assert ro.isin(cpm.index).all() and ao.isin(cpm.index).all()

    def skew(rr, dd):
        a = lambda o: np.log2((cpm.loc[o, rr].mean(1).to_numpy() + pc) / (cpm.loc[o, dd].mean(1).to_numpy() + pc))
        return a(ao) - a(ro)

    check = spearmanr(skew(R, D), d["skew"]).correlation
    rs = []
    for h in itertools.combinations(R, 3):
        if "ebv1" not in h:
            continue
        o = [x for x in R if x not in h]
        for dh in [("control3", "control4"), ("control3", "control5"), ("control3", "control6")]:
            do = [x for x in D if x not in dh]
            rs.append(spearmanr(skew(list(h), list(dh)), skew(o, do)).correlation)
    rs = np.array(rs)
    rf = 2 * rs.mean() / (1 + rs.mean())
    # per-variant SE from the 6 RNA replicates (plasmid pooled), to compare with the published SE
    dna = lambda o: cpm.loc[o, D].mean(1).to_numpy() + pc
    per = np.stack([np.log2((cpm.loc[ao, r].to_numpy() + pc) / dna(ao))
                    - np.log2((cpm.loc[ro, r].to_numpy() + pc) / dna(ro)) for r in R], 1)
    se_rep = per.std(1, ddof=1) / np.sqrt(len(R))
    return dict(n=len(d), split_half=float(rs.mean()), split_half_min=float(rs.min()),
                split_half_max=float(rs.max()), reliability=rf, ceiling=float(np.sqrt(rf)),
                recompute_vs_published=float(check), mean_se2_replicate=float(np.mean(se_rep ** 2)),
                mean_se2=float(np.mean(d.skew_se ** 2)))


def main():
    rng = np.random.default_rng(0)
    rows = []
    for s in ("T", "B"):
        d = cv_active(s)
        rows.append(dict(study=s, method="se", emVars=int(d.label.sum()), **se_ceiling(d, rng)))
        if s == "B":
            rows.append(dict(study=s, method="rep", emVars=int(d.label.sum()), **rep_ceiling_B(d)))
    r = pd.DataFrame(rows)
    r.to_csv("results/noise_ceiling.tsv", sep="\t", index=False)
    print(r.round(3).T.to_string())


if __name__ == "__main__":
    main()
