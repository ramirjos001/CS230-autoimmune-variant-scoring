"""Evaluate frozen rows on the lockbox, ONCE, with the same metrics and bootstrap as code/eval_cv.py.

  python code/eval_lockbox.py --who <name> --out results/lockbox_final single_T_lenti_cnn single_B_lenti_cnn ...
  python code/eval_lockbox.py ... --n_boot 20000        # final-table CIs

Reads results/lockbox/<exp>_seed<s>_<study>.tsv (from code/score_lockbox.py or a cluster job; columns
variant, study, score, delta) and the lockbox labels (data/lockbox/lockbox_labels.tsv if present, else
data/processed/variants.tsv + cv_folds.tsv). For each (exp, study) it reports the per-seed metrics
averaged over seeds, a 95% locus-group bootstrap CI of that seed-mean, and the 3-seed ensemble
(mean score / delta over seeds). Writes <out>_summary.tsv.

Rules (this is the held-out test set):
- evaluate only rows frozen BEFORE this run, all in one call; never pick, tune or drop a model because
  of a lockbox number;
- every run is appended to results/lockbox/OPENING_LOG.tsv (time, who, rows, output); an existing
  <out>_summary.tsv is never overwritten, so every opening leaves its own file;
- report every number produced, including rows that do badly.
"""
import argparse
import datetime
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
import eval_cv  # noqa: E402

LOG = "results/lockbox/OPENING_LOG.tsv"
COLS = ["study", "variant", "label", "active", "skew", "skew_se", "act_ref", "act_alt", "group"]


def labels():
    if os.path.exists("data/lockbox/lockbox_labels.tsv"):
        return pd.read_csv("data/lockbox/lockbox_labels.tsv", sep="\t", usecols=COLS)
    v = pd.read_csv("data/processed/variants.tsv", sep="\t", usecols=COLS)
    f = pd.read_csv("data/processed/cv_folds.tsv", sep="\t")[["study", "variant", "fold"]]
    v = v.merge(f, on=["study", "variant"])
    return v[v.fold < 0][COLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--out", required=True, help="output prefix, e.g. results/lockbox_final")
    ap.add_argument("--who", required=True, help="who opened the lockbox (goes into the log)")
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    if os.path.exists(a.out + "_summary.tsv"):
        sys.exit(f"{a.out}_summary.tsv exists: every lockbox opening must write a new file (choose a new --out)")
    eval_cv.N_BOOT = a.n_boot
    lab = labels()
    pat = re.compile(r"(?P<exp>.+)_seed(?P<seed>\d+)_(?P<study>[TB])\.tsv$")
    rows = []
    for exp in a.exps:
        files = [(f, pat.search(os.path.basename(f))) for f in glob.glob(f"results/lockbox/{exp}_seed*_*.tsv")]
        files = [(f, m) for f, m in files if m and m.group("exp") == exp]
        if not files:
            sys.exit(f"no lockbox predictions for {exp} in results/lockbox/")
        pred = pd.concat([pd.read_csv(f, sep="\t").assign(seed=int(m.group("seed"))) for f, m in files])
        for study, p in pred.groupby("study"):
            d = p.merge(lab, on=["study", "variant"], how="inner", validate="many_to_one")
            n_lab = int((lab.study == study).sum())
            assert d.groupby("seed").size().eq(n_lab).all(), f"{exp} {study}: predictions do not cover the lockbox"
            seeds = sorted(d.seed.unique())
            ms = [eval_cv.metrics(d[d.seed == s]) for s in seeds]
            r = dict(exp=exp, study=study, seeds=len(seeds), n=n_lab, emVars=int(d[d.seed == seeds[0]].label.sum()))
            for k in eval_cv.METRICS:
                r[k] = float(np.mean([m[k] for m in ms]))
            r.update(eval_cv.boot(d, seeds))
            ens = d.groupby("variant", as_index=False)[["score", "delta"]].mean().merge(lab[lab.study == study], on="variant")
            me = eval_cv.metrics(ens)
            r["skew_rho_ensemble"], r["matched_auroc_ensemble"] = me["skew_rho"], me["matched_auroc"]
            rows.append(r)
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out + "_summary.tsv", sep="\t", index=False)
    new = not os.path.exists(LOG)
    with open(LOG, "a") as f:
        if new:
            f.write("time\twho\tout\tn_boot\trows\n")
        f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')}\t{a.who}\t{a.out}\t{a.n_boot}\t{' '.join(a.exps)}\n")
    show = ["exp", "study", "seeds", "skew_rho", "rho_lo", "rho_hi", "skew_rho_ensemble", "matched_auroc", "AP"]
    print(out[show].round(3).to_string(index=False))
    print(f"wrote {a.out}_summary.tsv; logged in {LOG}")


if __name__ == "__main__":
    main()
