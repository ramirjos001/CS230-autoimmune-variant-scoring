"""k-mer baselines for both use cases, evaluated on held-out locus groups.

Classification (emVar vs not): L2 logistic regression on
  [mean k-mer frequency of the two alleles, |alt - ref| k-mer count difference],
  which is symmetric under swapping the alleles.
Regression (allelic skew, active variants only): ridge with no intercept on
  (alt - ref) k-mer count differences, so the prediction flips sign with the alleles.

Writes results/baseline_results.tsv and results/data_checks.tsv.
"""
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

KS = (1, 2, 3, 4, 5)
N_BOOT = 1000
rng = np.random.default_rng(0)

KMERS = {k: {"".join(p): i for i, p in enumerate(itertools.product("ACGT", repeat=k))} for k in KS}
OFFSETS = np.cumsum([0] + [4 ** k for k in KS])


def kmer_counts(seq):
    v = np.zeros(OFFSETS[-1], dtype=np.float32)
    for j, k in enumerate(KS):
        idx = KMERS[k]
        for i in range(len(seq) - k + 1):
            h = idx.get(seq[i:i + k])
            if h is not None:
                v[OFFSETS[j] + h] += 1
    return v


def features(df):
    R = np.stack([kmer_counts(s) for s in df.ref_seq])
    A = np.stack([kmer_counts(s) for s in df.alt_seq])
    L = df.ref_seq.str.len().to_numpy()[:, None]
    ctx = (R + A) / 2 / L          # length-normalized so 200-nt and 150-nt oligos are comparable
    diff = A - R
    return np.hstack([ctx, np.abs(diff)]).astype(np.float64), diff.astype(np.float64)


def boot_ci(y, s, groups, metric):
    """95% CI by resampling locus groups."""
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(N_BOOT):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if metric is average_precision_score and y[take].sum() == 0:
            continue
        vals.append(metric(y[take], s[take]))
    return np.percentile(vals, [2.5, 97.5])


def spear(y, s):
    return spearmanr(y, s).correlation


def fit_classifier(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr)
    best = None
    for C in (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
        m.fit(sc.transform(Xtr), ytr)
        ap = average_precision_score(yva, m.decision_function(sc.transform(Xva)))
        if best is None or ap > best[0]:
            best = (ap, C, m)
    return best, sc


def fit_regressor(Dtr, ytr, Dva, yva):
    sc = StandardScaler(with_mean=False).fit(Dtr)     # no centering keeps f(alt,ref) = -f(ref,alt)
    best = None
    for a in (1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
        m = Ridge(alpha=a, fit_intercept=False).fit(sc.transform(Dtr), ytr)
        r = spear(yva, m.predict(sc.transform(Dva)))
        if best is None or r > best[0]:
            best = (r, a, m)
    return best, sc


def main():
    df = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str})
    X, D = features(df)
    rows, models = [], {}

    for st in ("T", "B"):
        m = (df.study == st).to_numpy()
        sp = df.split.to_numpy()
        y = df.label.to_numpy()
        tr, va, te = m & (sp == "train"), m & (sp == "val"), m & (sp == "test")
        (ap_va, C, clf), sc = fit_classifier(X[tr], y[tr], X[va], y[va])
        models[st] = (clf, sc)
        s_te = clf.decision_function(sc.transform(X[te]))
        ap_te = average_precision_score(y[te], s_te)
        lo, hi = boot_ci(y[te], s_te, df.group.to_numpy()[te], average_precision_score)
        rows.append(dict(use_case=st, model="k-mer logistic", metric="AP", split="val", value=ap_va))
        rows.append(dict(use_case=st, model="k-mer logistic", metric="AP", split="test",
                         value=ap_te, ci_lo=lo, ci_hi=hi, n=int(te.sum()), positives=int(y[te].sum()),
                         hyper=f"C={C}"))
        rows.append(dict(use_case=st, model="positive rate", metric="AP", split="test",
                         value=y[te].mean(), n=int(te.sum()), positives=int(y[te].sum())))

        # allelic-skew regression on active variants with a measured skew
        sk = df["skew"].to_numpy()
        act = (df.active.to_numpy() == 1) & ~np.isnan(sk)
        (r_va, a, reg), scr = fit_regressor(D[tr & act], sk[tr & act], D[va & act], sk[va & act])
        p_te = reg.predict(scr.transform(D[te & act]))
        r_te = spear(sk[te & act], p_te)
        lo, hi = boot_ci(sk[te & act], p_te, df.group.to_numpy()[te & act], spear)
        em = (y[te & act] == 1)
        sign_acc = np.mean(np.sign(p_te[em]) == np.sign(sk[te & act][em]))
        rows.append(dict(use_case=st, model="k-mer ridge", metric="Spearman (active)", split="val", value=r_va))
        rows.append(dict(use_case=st, model="k-mer ridge", metric="Spearman (active)", split="test",
                         value=r_te, ci_lo=lo, ci_hi=hi, n=int((te & act).sum()), hyper=f"alpha={a}"))
        rows.append(dict(use_case=st, model="k-mer ridge", metric="sign accuracy (emVars)", split="test",
                         value=sign_acc, n=int(em.sum())))

    # zero-shot cross-study transfer of the classifier
    for src, tgt in (("T", "B"), ("B", "T")):
        clf, sc = models[src]
        te = ((df.study == tgt) & (df.split == "test")).to_numpy()
        y = df.label.to_numpy()[te]
        s = clf.decision_function(sc.transform(X[te]))
        lo, hi = boot_ci(y, s, df.group.to_numpy()[te], average_precision_score)
        rows.append(dict(use_case=tgt, model=f"k-mer logistic trained on {src}", metric="AP",
                         split="test", value=average_precision_score(y, s), ci_lo=lo, ci_hi=hi,
                         n=int(te.sum()), positives=int(y.sum())))

    res = pd.DataFrame(rows)
    res.to_csv("results/baseline_results.tsv", sep="\t", index=False)
    print(res.to_string())

    # data check: variants measured in both libraries
    t = df[df.study == "T"].set_index(["chrom", "pos", "ref", "alt"])
    b = df[df.study == "B"].set_index(["chrom", "pos", "ref", "alt"])
    j = t.join(b, lsuffix="_T", rsuffix="_B", how="inner")
    both_act = j[(j.active_T == 1) & (j.active_B == 1) & j.skew_B.notna()]
    checks = {
        "shared_snvs": len(j),
        "shared_emvar_T": int(j.label_T.sum()), "shared_emvar_B": int(j.label_B.sum()),
        "shared_emvar_both": int((j.label_T & j.label_B).sum()),
        "shared_active_both": len(both_act),
        "skew_spearman_T_vs_B_active_both": spear(both_act.skew_T, both_act.skew_B),
    }
    print(json.dumps(checks, indent=1))
    pd.Series(checks).to_csv("results/data_checks.tsv", sep="\t", header=False)


if __name__ == "__main__":
    main()
