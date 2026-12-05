"""Paired locus-group bootstrap between CV experiments (final_report_plan.md §2: 2,000 resamples, Holm).

  python code/eval_cv_paired.py --ref single_T_scratch_cnn \
      --alt single_T_scratch_attnpool single_T_scratch_lstm single_T_scratch_transformer --study T
  python code/eval_cv_paired.py --pairs --ref single_T_scratch_cnn single_T_scratch_lstm \
      --alt single_T_lenti_cnn single_T_lenti_lstm --study T --out results/cv_paired_T_lenti_vs_scratch.tsv

--estimand ensemble (default): per-variant score and delta averaged over seeds (a 3-seed
ensemble of the pooled out-of-fold predictions). --estimand seedmean: the metric is computed
per seed and averaged (the estimand of results/cv_summary.tsv). Report both: archs differ in
how much they gain from ensembling (B: cnn gains most), so ensemble gaps can overstate.
Every experiment is scored on exactly the same variants. Each bootstrap resample draws locus groups with replacement and is shared
by all experiments, so the differences are paired. Reports metric(alt) - metric(ref), its
95% percentile CI, a two-sided bootstrap p-value, and Holm-adjusted p over all alt x metric
tests. p uses the (k+1)/(B+1) correction, so it is never 0 (resolution ~1/B; Holm with 6
tests cannot go below ~6/B). matched_auroc_se (pre-registered SE covariate) is reported, not
Holm-tested, until the plan says which matched variant is primary. Primary metrics: matched_auroc and skew_rho; AP (all variants, activity-confounded) and
AP_active (emVars vs active non-emVars) are reported but not Holm-tested.
Writes results/cv_paired_<study>_<ref[0]>[_seedmean].tsv, or exactly --out if given (no _seedmean suffix is added, so pass e.g. --out results/cv_paired_T_lenti_vs_scratch_seedmean.tsv with --estimand seedmean). Columns: exp, metric, estimand, seeds, value, lo, hi, vs, diff, diff_lo, diff_hi, p, p_holm (p_holm only on the matched_auroc / skew_rho comparison rows). The 4 files cv_paired_{T,B}_single_{T,B}_scratch_cnn[_seedmean].tsv were written by an earlier version and have no `vs` column; their reference is the ref in the file name.
"""
import argparse
import glob
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, "code")
from metrics import allelic_metrics, matched_auroc_se  # noqa: E402

PRIMARY = ["matched_auroc", "skew_rho"]
SHOW = PRIMARY + ["matched_auroc_se", "AP", "AP_active"]


def load(exp, study, estimand, only_seeds=None):
    pat = re.compile(rf"results/cnn/{re.escape(exp)}_cv(\d)_seed(\d+)_{study}\.tsv$")
    fs = [f for f in glob.glob(f"results/cnn/{exp}_cv*_seed*_{study}.tsv") if pat.match(f)]
    d = pd.concat([pd.read_csv(f, sep="\t").assign(fold=int(pat.match(f).group(1)),
                                                  seed=int(pat.match(f).group(2))) for f in fs])
    if only_seeds:                      # --seeds (added 2026-11-29): compare runs on matching seeds only
        d = d[d.seed.isin(only_seeds)]
    seeds = sorted(d.seed.unique())
    full = [s for s in seeds if d[d.seed == s].fold.nunique() == 5]
    d = d[d.seed.isin(full)]
    assert d.groupby("variant").size().eq(len(full)).all(), f"{exp}: variant scored != once per seed"
    if estimand == "ensemble":
        return [d.groupby("variant")[["score", "delta"]].mean()], len(full)
    return [d[d.seed == s].set_index("variant")[["score", "delta"]] for s in full], len(full)


def metrics(v, s, dl):
    m = allelic_metrics(v, s, dl)
    act = v.active.to_numpy() == 1
    return dict(matched_auroc=m["matched_auroc"], skew_rho=m["skew_rho"],
                matched_auroc_se=matched_auroc_se(v, dl),
                AP=average_precision_score(v.label, s),
                AP_active=average_precision_score(v.label.to_numpy()[act], np.asarray(s)[act]))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--alt", nargs="+", required=True)
    ap.add_argument("--study", default="T")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--estimand", default="ensemble", choices=["ensemble", "seedmean"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="use only these seeds (e.g. 0 when one run has 1 seed and the other 3)")
    ap.add_argument("--out", help="output tsv (default results/cv_paired_<study>_<ref>[_seedmean].tsv)")
    ap.add_argument("--pairs", action="store_true",
                    help="compare alt[i] with ref[i] pairwise (--ref takes as many names as --alt) "
                         "instead of every alt with one ref; Holm runs over all pairs")
    ap.add_argument("--holm", nargs="+", default=PRIMARY, choices=SHOW,
                    help="metrics in the Holm family (default matched_auroc skew_rho; plan v2 "
                         "made skew_rho the single primary metric: pass --holm skew_rho)")
    a = ap.parse_args()

    var = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str},
                      usecols=["study", "variant", "label", "active", "skew", "skew_se",
                               "act_ref", "act_alt", "group"])
    var = var[var.study == a.study].set_index("variant")
    if a.pairs:
        assert len(a.ref) == len(a.alt), "--pairs needs one --ref per --alt"
        pairs = list(zip(a.alt, a.ref))
    else:
        assert len(a.ref) == 1, "several --ref names need --pairs"
        pairs = [(e, a.ref[0]) for e in a.alt]
    exps = list(dict.fromkeys(a.ref + a.alt))
    preds, nseeds = {}, {}
    for e in exps:
        preds[e], nseeds[e] = load(e, a.study, a.estimand, a.seeds)
    common = sorted(set.intersection(*[set(p.index) for ps in preds.values() for p in ps]))
    assert all(len(p) == len(common) for ps in preds.values() for p in ps), \
        "experiments cover different variants"
    v = var.loc[common].reset_index()
    S = {e: [p.loc[common, "score"].to_numpy() for p in preds[e]] for e in exps}
    D = {e: [p.loc[common, "delta"].to_numpy() for p in preds[e]] for e in exps}

    def avg(vv, e, take=None):
        ms = [metrics(vv, s if take is None else s[take], d if take is None else d[take])
              for s, d in zip(S[e], D[e])]
        return {m: float(np.mean([x[m] for x in ms])) for m in SHOW}

    point = {e: avg(v, e) for e in exps}
    groups = v.group.to_numpy()
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(a.seed)
    boot = {e: {m: [] for m in SHOW} for e in exps}
    for _ in range(a.n_boot):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        vb = v.iloc[take].reset_index(drop=True)
        if vb.label.sum() == 0:
            continue
        for e in exps:
            mb = avg(vb, e, take)
            for m in SHOW:
                boot[e][m].append(mb[m])

    def ci_row(e, m):
        b = np.array(boot[e][m])
        return dict(exp=e, metric=m, estimand=a.estimand, seeds=nseeds[e], value=point[e][m],
                    lo=np.nanpercentile(b, 2.5), hi=np.nanpercentile(b, 97.5))

    rows = []
    refs_only = [e for e in exps if e not in a.alt]
    for e in refs_only:                       # reference rows: point + CI only
        rows += [ci_row(e, m) for m in SHOW]
    for e, ref in pairs:
        for m in SHOW:
            row = ci_row(e, m)
            diff = np.array(boot[e][m]) - np.array(boot[ref][m])
            diff = diff[~np.isnan(diff)]
            row.update(vs=ref, diff=point[e][m] - point[ref][m],
                       diff_lo=np.percentile(diff, 2.5), diff_hi=np.percentile(diff, 97.5),
                       p=min(1.0, 2 * (1 + min((diff <= 0).sum(), (diff >= 0).sum()))
                             / (len(diff) + 1)))
            rows.append(row)
    r = pd.DataFrame(rows)
    test = r.vs.notna() & r.metric.isin(a.holm)
    r.loc[test, "p_holm"] = holm(r.loc[test, "p"])
    out = a.out or (f"results/cv_paired_{a.study}_{a.ref[0]}"
                    + ("" if a.estimand == "ensemble" else "_seedmean") + ".tsv")
    r.to_csv(out, sep="\t", index=False)
    print(f"{a.study}: {len(v)} variants, {int(v.label.sum())} emVars, {len(ug)} locus groups, "
          f"{a.n_boot} paired resamples; {len(pairs)} comparisons; estimand = {a.estimand}")
    print(r.round(3).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
