"""Error analysis: activity skill vs. allelic skill on the test split (milestone numbers).

For each study and model (from scratch, lentiMPRA-pretrained), averaged over seeds 0-2:
  - AUROC of the emVar score for active vs. inactive fragments (activity skill)
  - Spearman of the score with measured mean allele activity
  - allelic AUROC: |delta| for emVars vs. confident no-effect variants
    (active, label 0, |skew| + 1.96 * skew_se <= 0.5 log2)
  - AUROC of the emVar score on that same emVar vs. no-effect comparison

Reads data/processed/variants.tsv and results/cnn/{single_T,single_B}[_lenti]_seed{s}_{T,B}.tsv
(written by cnn.py). Run from the project root: .venv/bin/python code/eval_activity_vs_allelic.py
Milestone values (pretrained): activity AUROC .81 T / .78 B; allelic AUROC .54 T / .69 B
(.49 / .60 from scratch); 58 T and 169 B confident no-effect test variants.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

COLS = ["study", "variant", "label", "active", "skew", "skew_se", "act_ref", "act_alt", "split"]


def main():
    v = pd.read_csv("data/processed/variants.tsv", sep="\t", usecols=COLS)
    v = v[v.split == "test"]
    for suffix, name in [("", "from scratch"), ("_lenti", "lentiMPRA-pretrained")]:
        for s in ["T", "B"]:
            rows = []
            for seed in range(3):
                p = pd.read_csv(f"results/cnn/single_{s}{suffix}_seed{seed}_{s}.tsv", sep="\t")
                d = v[v.study == s].merge(p[["variant", "score", "delta"]], on="variant")
                mean_act = (d.act_ref + d.act_alt) / 2
                no_eff = (d.active == 1) & (d.label == 0) & ((d["skew"].abs() + 1.96 * d["skew_se"]) <= 0.5)
                sub = d[(d.label == 1) | no_eff]
                rows.append([roc_auc_score(d.active, d.score), spearmanr(d.score, mean_act)[0],
                             roc_auc_score(sub.label, sub.delta.abs()), roc_auc_score(sub.label, sub.score),
                             int(no_eff.sum()), int(d.label.sum())])
            r = np.array(rows, dtype=float)
            m = r.mean(0)
            print(f"{s} {name:22s} activity AUROC {m[0]:.3f} | rho(score, activity) {m[1]:.3f} | "
                  f"allelic AUROC |delta| {m[2]:.3f} | emVar-score AUROC on same set {m[3]:.3f} | "
                  f"no-effect n={int(r[0, 4])} emVars n={int(r[0, 5])}")


if __name__ == "__main__":
    main()
