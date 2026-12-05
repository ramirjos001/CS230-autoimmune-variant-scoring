"""Rebuild final_paired_families.tsv from the milestone-test-set paired comparisons.

  python code/make_paired_families.py results/lockbox_eval/final_paired.tsv results/lockbox_eval/final_paired_families.tsv

Reconstructed after the fact (2026-12-04): the published file had no writer script. It holds the
skew_rho rows (3-seed ensemble estimand) of the 20 comparisons below, in this order, with the Holm
p-value over all 57 rows of the input copied as p_holm_all57 and p_holm_family computed by Holm
within each family. The families were grouped after the test-set evaluation (exploratory).
"""
import sys

import numpy as np
import pandas as pd

FAMILIES = {
    "B: frozen ladder": ["single_B_lenti_cnn", "single_B_scratch_cnn"],
    "B: zero-shot": ["zs_alphagenome_atlas_genomic_select", "zs_borzoi_genomic_select",
                     "zs_chrombpnet_genomic_select", "zs_mpralegnet_genomic_select"],
    "B: post-freeze additions": ["ens_B_k7_cbpzs", "single_B_k7_borzoi", "single_B_k7_cbp", "single_B_k7_cbplc"],
    "T: frozen ladder": ["single_T_lenti_cnn", "single_T_scratch_cnn"],
    "T: zero-shot": ["zs_alphagenome_atlas_genomic_select", "zs_borzoi_genomic_select",
                     "zs_chrombpnet_genomic_select", "zs_mpralegnet_genomic_select"],
    "T: post-freeze additions": ["ens_T_k7_cbpzs", "single_T_k7_borzoi", "single_T_k7_cbp", "single_T_k7_cbplc"],
}
REF = {"B": "single_B_srch_k7_deep6", "T": "single_T_srch_k7_deep6"}
COLS = ["family", "study", "exp", "vs", "value", "ref_value", "diff", "diff_lo", "diff_hi", "p",
        "p_holm_all57", "p_holm_family"]


def holm(p):
    """Holm step-down adjusted p-values (same as code/eval_cv_paired.py)."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return adj


def main():
    src, out = sys.argv[1], sys.argv[2]
    P = pd.read_csv(src, sep="\t")
    P = P[(P.metric == "skew_rho") & (P.estimand == "ensemble")]
    rows = []
    for fam, exps in FAMILIES.items():
        study = fam[0]
        g = pd.DataFrame([dict(study=study, exp=e, vs=REF[study]) for e in exps])
        g = g.merge(P, on=["study", "exp", "vs"], how="left", validate="one_to_one")
        assert g.p.notna().all(), f"{fam}: comparison missing from {src}"
        g = g.rename(columns={"p_holm": "p_holm_all57"}).assign(family=fam)
        g["p_holm_family"] = holm(g.p)
        rows.append(g[COLS])
    pd.concat(rows).to_csv(out, sep="\t", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
