"""Plan v2 §3.3: model selection on inner-validation folds only (never a test fold, never the lockbox).

  python code/eval_cv_select.py --lib T --cands single_T_lenti_cnn single_T_srch_wide256 ... \
      [--seed 0] [--out results/search/select_T]

Reads results/cnn/<exp>_cv<k>_seed<s>_<lib>_val.tsv (early-stopping fold (k+1) % 5 of outer fold k)
and reports, per candidate and outer fold, the selection score = Spearman(delta, measured skew) on
active variants (the primary metric), plus val matched AUROC and AP.
Writes <out>_val.tsv (per fold) and <out>_rank.tsv (mean over folds). Also writes a nested-selected
experiment single_<lib>_nested<suffix>: for each outer fold k it copies the test predictions
(<exp>_cv<k>_seed<s>_<lib>.tsv) of the candidate with the best val score on that fold, so
code/eval_cv.py scores the whole selection procedure without the test fold ever informing it.
"""
import argparse
import shutil
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, "code")
from metrics import allelic_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True, choices=["T", "B"])
    ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--nested_suffix", default="_srch")
    a = ap.parse_args()
    out = a.out or f"results/search/select_{a.lib}"
    var = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str},
                      usecols=["study", "variant", "label", "active", "skew", "skew_se", "act_ref",
                               "act_alt", "group"])
    var = var[var.study == a.lib]
    rows = []
    for e in a.cands:
        for k in range(5):
            f = f"results/cnn/{e}_cv{k}_seed{a.seed}_{a.lib}_val.tsv"
            try:
                p = pd.read_csv(f, sep="\t")
            except FileNotFoundError:
                print("missing", f)
                continue
            d = p.merge(var, on=["study", "variant"], how="left", validate="one_to_one")
            m = allelic_metrics(d, d.score.to_numpy(), d.delta.to_numpy())
            rows.append(dict(exp=e, fold=k, val_rho=m["skew_rho"], val_matched=m["matched_auroc"],
                             val_AP=average_precision_score(d.label, d.score)))
    r = pd.DataFrame(rows)
    r.to_csv(out + "_val.tsv", sep="\t", index=False)
    full = r.groupby("exp").fold.nunique().eq(5)
    rank = (r[r.exp.isin(full[full].index)].groupby("exp")[["val_rho", "val_matched", "val_AP"]]
            .mean().sort_values("val_rho", ascending=False))
    rank.to_csv(out + "_rank.tsv", sep="\t")
    print(rank.round(4).to_string())
    # nested selection: best candidate per outer fold, by that fold's inner-val score
    nest = f"single_{a.lib}_nested{a.nested_suffix}"
    picks = []
    for k in range(5):
        rk = r[(r.fold == k) & r.exp.isin(full[full].index)]
        best = rk.sort_values("val_rho", ascending=False).iloc[0]
        picks.append(dict(fold=k, pick=best.exp, val_rho=best.val_rho))
        for s in ("T", "B"):
            shutil.copy(f"results/cnn/{best.exp}_cv{k}_seed{a.seed}_{s}.tsv",
                        f"results/cnn/{nest}_cv{k}_seed{a.seed}_{s}.tsv")
    pk = pd.DataFrame(picks)
    pk.to_csv(out + "_nested_picks.tsv", sep="\t", index=False)
    print(f"\nnested selection -> {nest} (seed {a.seed}):")
    print(pk.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
