"""Pool outer-CV predictions and report the pre-registered metrics (final_report_plan.md §2).

  python code/eval_cv.py                       # all CV experiments found in results/cnn/
  python code/eval_cv.py single_T_scratch_cnn  # one experiment
  python code/eval_cv.py --n_boot 20000 --out results/cv_final single_T_scratch_cnn ...  # final tables
  python code/eval_cv.py --out results/cv_lenti single_T_lenti_cnn ...  # -> results/cv_lenti_{summary,per_fold}.tsv

Reads results/cnn/<exp>_cv<k>_seed<s>_<study>.tsv, joins with data/processed/variants.tsv,
and for each (exp, study) reports
- pooled: predictions of the 5 fold models concatenated (each variant scored once, by the
  model that never saw its locus), metric per seed, then mean +- s.d. over seeds, with a
  95% locus-group bootstrap CI (2,000 resamples shared across seeds; each resample is scored
  per seed and averaged, so the CI is for the same seed-mean as the point estimate) for AP,
  AP_active, matched AUROC (plain and with the pre-registered skew-SE covariate) and skew rho;
- per-fold: metric per fold (mean over seeds), shown as min..max, so one fold cannot silently
  carry the result: T fold 0 is a single chr17q21 group (143); B fold 2 has all its 63 emVars
  in the MHC group (309, ~20% of B CV-pool variants).
AP is over all variants and every emVar is active, so it is mostly an activity metric;
AP_active (emVars vs active non-emVars) is the allelic version. These are per-seed means;
code/eval_cv_paired.py also reports 3-seed ensembles (rho higher by ~.01-.05).
Writes results/cv_summary.tsv and results/cv_per_fold.tsv (or <--out prefix>_summary.tsv ...).
"""
import glob
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, "code")
from metrics import allelic_metrics, matched_auroc_se  # noqa: E402

PAT = re.compile(r"results/cnn/(?P<exp>.+)_cv(?P<fold>\d)_seed(?P<seed>\d+)_(?P<study>[TB])\.tsv$")
METRICS = ["AP", "AP_active", "matched_auroc", "matched_auroc_se", "allelic_auroc", "activity_auroc", "skew_rho", "sign_acc"]
N_BOOT = 2000
BOOT = ["AP", "AP_active", "matched_auroc", "matched_auroc_se", "skew_rho"]


def metrics(d):
    out = dict(AP=average_precision_score(d.label, d.score), positive_rate=d.label.mean())
    a = d[d.active == 1]
    out["AP_active"] = average_precision_score(a.label, a.score)
    out.update(allelic_metrics(d, d.score.to_numpy(), d.delta.to_numpy()))
    out["matched_auroc_se"] = matched_auroc_se(d, d.delta.to_numpy())
    em = (d.active == 1) & (d.label == 1)
    out["sign_acc"] = float(np.mean(np.sign(d.delta[em]) == np.sign(d["skew"][em])))
    return out


def boot(d, seeds, seed=0):
    """CI of the seed-mean: shared locus-group resamples, metric per seed, averaged."""
    rng = np.random.default_rng(seed)
    per = {s: d[d.seed == s].sort_values("variant").reset_index(drop=True) for s in seeds}
    ref = per[seeds[0]]
    assert all((per[s].variant.to_numpy() == ref.variant.to_numpy()).all() for s in seeds)
    groups = ref.group.to_numpy()
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(N_BOOT):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if ref.label.to_numpy()[take].sum() == 0:
            continue
        ms = [metrics(per[s].iloc[take]) for s in seeds]
        vals.append([np.mean([m[k] for m in ms]) for k in BOOT])
    lo, hi = np.nanpercentile(np.array(vals), [2.5, 97.5], axis=0)
    names = dict(AP="AP", AP_active="APa", matched_auroc="matched", matched_auroc_se="mse",
                 skew_rho="rho")
    out = {}
    for i, k in enumerate(BOOT):
        out[names[k] + "_lo"], out[names[k] + "_hi"] = lo[i], hi[i]
    return out


def check_complete(pred, folds_path="data/processed/cv_folds.tsv"):
    """Fail loudly on incomplete CV runs (added 2026-12-04 after review; complete runs are unaffected).
    For every (exp, study): folds 0-4 all present, every seed has every fold, no duplicate variant
    within a (fold, seed) file, and each fold's variants equal that fold's variants in cv_folds.tsv."""
    cvf = pd.read_csv(folds_path, sep="\t")
    want = {(st, k): set(g.variant) for (st, k), g in cvf[cvf.fold >= 0].groupby(["study", "fold"])}
    bad = []
    for (exp, study), d in pred.groupby(["exp", "study"]):
        if set(d.fold) != set(range(5)):
            bad.append(f"{exp} {study}: folds {sorted(d.fold.unique())}, expected 0-4")
            continue
        for s, ds in d.groupby("seed"):
            if set(ds.fold) != set(range(5)):
                bad.append(f"{exp} {study} seed {s}: folds {sorted(ds.fold.unique())}")
            for k, g in ds.groupby("fold"):
                if g.variant.duplicated().any():
                    bad.append(f"{exp} {study} seed {s} fold {k}: duplicate variants")
                if set(g.variant) != want[(study, k)]:
                    bad.append(f"{exp} {study} seed {s} fold {k}: {len(set(g.variant))} variants, "
                               f"expected {len(want[(study, k)])} from {folds_path}")
    if bad:
        sys.exit("incomplete CV predictions:\n  " + "\n  ".join(bad[:20]))


def main():
    argv = sys.argv[1:]
    prefix = "results/cv"
    if "--out" in argv:                       # e.g. --out results/cv_lenti -> results/cv_lenti_summary.tsv
        i = argv.index("--out")
        prefix = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if "--n_boot" in argv:                    # final tables: --n_boot 20000
        i = argv.index("--n_boot")
        global N_BOOT
        N_BOOT = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    want = set(argv)
    files = [(f, PAT.match(f).groupdict()) for f in glob.glob("results/cnn/*_cv*_seed*_*.tsv")
             if PAT.match(f)]
    if want:
        files = [(f, m) for f, m in files if m["exp"] in want]
    if not files:
        sys.exit("no CV prediction files found")
    var = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str},
                      usecols=["study", "variant", "label", "active", "skew", "skew_se",
                               "act_ref", "act_alt", "group"])
    pred = pd.concat([pd.read_csv(f, sep="\t").assign(exp=m["exp"], fold=int(m["fold"]),
                                                     seed=int(m["seed"])) for f, m in files])
    pred = pred.merge(var, on=["study", "variant"], how="left", validate="many_to_one")
    check_complete(pred)

    summary, per_fold = [], []
    for (exp, study), d in pred.groupby(["exp", "study"]):
        folds = sorted(d.fold.unique())
        seeds = sorted(d.seed.unique())
        # pooled over folds, per seed (only seeds with all folds present)
        full = [s for s in seeds if set(d[d.seed == s].fold) == set(folds)]
        pooled = pd.DataFrame([metrics(d[d.seed == s]) for s in full])
        row = dict(exp=exp, study=study, folds=len(folds), seeds=len(full),
                   n=int((d.seed == full[0]).sum()) if full else 0,
                   emVars=int(d[d.seed == full[0]].label.sum()) if full else 0)
        for m in METRICS + ["n_no_effect"]:
            row[m] = pooled[m].mean() if len(pooled) else np.nan
            row[m + "_sd"] = pooled[m].std(ddof=1) if len(pooled) > 1 else np.nan
        if full:
            row.update(boot(d, full))
        # per fold, mean over seeds
        pf = pd.DataFrame([dict(fold=k, seed=s, **metrics(g))
                           for (k, s), g in d.groupby(["fold", "seed"]) if g.label.sum() > 0])
        pfm = pf.groupby("fold")[METRICS].mean().reset_index().assign(exp=exp, study=study)
        per_fold.append(pfm)
        for m in ["AP", "matched_auroc", "skew_rho"]:
            row[m + "_fold_min"], row[m + "_fold_max"] = pfm[m].min(), pfm[m].max()
        summary.append(row)

    s = pd.DataFrame(summary)
    s.to_csv(f"{prefix}_summary.tsv", sep="\t", index=False)
    pd.concat(per_fold).to_csv(f"{prefix}_per_fold.tsv", sep="\t", index=False)
    show = ["exp", "study", "folds", "seeds", "emVars", "AP", "AP_lo", "AP_hi", "AP_active",
            "APa_lo", "APa_hi", "matched_auroc",
            "matched_lo", "matched_hi", "matched_auroc_se", "mse_lo", "mse_hi", "allelic_auroc", "activity_auroc", "skew_rho", "rho_lo",
            "rho_hi", "sign_acc"]
    print(s[[c for c in show if c in s]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
