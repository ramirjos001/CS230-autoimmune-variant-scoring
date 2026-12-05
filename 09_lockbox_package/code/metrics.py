"""Shared evaluation helpers (used by cnn.py, eval_cv.py, eval_cv_paired.py, eval_external_baseline.py).

evaluate            milestone metrics: AP, Spearman(delta, skew) on active rows, sign accuracy, group-bootstrap CIs
allelic_metrics     activity_auroc, allelic_auroc (vs confident no-effect), matched_auroc (pre-registered primary), skew_rho (co-primary)
matched_auroc_se    matched_auroc with the pre-registered skew-SE tertile covariate
confident_no_effect active non-emVars with |skew| + 1.96*skew_se <= 0.5
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

N_BOOT = 1000


def spear(y, s):
    return spearmanr(y, s).correlation


def boot_ci(y, s, groups, metric, seed=0):
    """95% CI by resampling locus groups with replacement."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(N_BOOT):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if metric is average_precision_score and y[take].sum() == 0:
            continue
        vals.append(metric(y[take], s[take]))
    return np.percentile(vals, [2.5, 97.5])


def evaluate(df, score, delta):
    """df: test rows of one study; score: emVar score; delta: predicted alt-ref skew."""
    y = df.label.to_numpy()
    groups = df.group.to_numpy()
    sk = df["skew"].to_numpy()
    act = (df.active.to_numpy() == 1) & ~np.isnan(sk)
    em = act & (y == 1)
    ap = average_precision_score(y, score)
    ap_ci = boot_ci(y, score, groups, average_precision_score)
    rho = spear(sk[act], delta[act])
    rho_ci = boot_ci(sk[act], delta[act], groups[act], spear)
    sign = np.mean(np.sign(delta[em]) == np.sign(sk[em]))
    return dict(AP=ap, AP_lo=ap_ci[0], AP_hi=ap_ci[1], positive_rate=y.mean(),
                spearman=rho, sp_lo=rho_ci[0], sp_hi=rho_ci[1], sign_acc=sign,
                n=len(y), positives=int(y.sum()), n_active=int(act.sum()))


# ---------------------------------------------------------------- allelic metrics (final report)
def _auc(pos, neg):
    """Mann-Whitney AUROC of scores pos vs neg (ties count 1/2)."""
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.r_[pos, neg])
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def confident_no_effect(df):
    """Active non-emVars whose 95% skew interval lies inside |skew| <= 0.5 (milestone rule)."""
    return ((df.active.to_numpy() == 1) & (df.label.to_numpy() == 0)
            & ((np.abs(df["skew"].to_numpy()) + 1.96 * df.skew_se.to_numpy()) <= 0.5))


def allelic_metrics(df, score, delta, n_bins=10):
    """df: rows of one study with label, active, skew, skew_se, act_ref, act_alt.

    activity_auroc   emVar-head score, active vs inactive fragments
    allelic_auroc    |delta|, emVars vs confident no-effect variants (milestone metric)
    matched_auroc    |delta|, emVars vs active non-emVars, counting only pairs in the same
                     measured-activity decile (deciles over active variants); this is the
                     pre-registered primary allelic metric
    skew_rho         Spearman(delta, measured skew) on active variants (co-primary)
    """
    y = df.label.to_numpy()
    act = df.active.to_numpy() == 1
    ad = np.abs(np.asarray(delta, float))
    out = dict(activity_auroc=_auc(np.asarray(score)[act], np.asarray(score)[~act]))
    ne = confident_no_effect(df)
    out["allelic_auroc"] = _auc(ad[y == 1], ad[ne])
    out["n_no_effect"] = int(ne.sum())
    m_act = (df.act_ref.to_numpy(float) + df.act_alt.to_numpy(float)) / 2
    keep = act & ~np.isnan(m_act)
    edges = np.quantile(m_act[keep], np.linspace(0, 1, n_bins + 1)[1:-1])
    b = np.digitize(m_act, edges)
    num = den = 0.0
    for k in range(n_bins):
        p = keep & (b == k) & (y == 1)
        n = keep & (b == k) & (y == 0)
        if p.sum() and n.sum():
            w = p.sum() * n.sum()
            num += _auc(ad[p], ad[n]) * w
            den += w
    out["matched_auroc"] = num / den if den else np.nan
    sk = df["skew"].to_numpy(float)
    ok = act & ~np.isnan(sk)
    out["skew_rho"] = spear(sk[ok], np.asarray(delta, float)[ok])
    return out


def matched_auroc_se(df, delta, n_act=10, n_se=3):
    """matched_auroc with the pre-registered measurement-precision covariate: emVars vs active
    non-emVars, counting only pairs in the same (measured-activity decile x skew-SE tertile)
    stratum, scored by |delta|. Better-measured fragments are called emVars more often (B: skew
    SE alone separates emVars from active non-emVars at AUROC ~.72), so matching on SE removes
    that advantage from the comparison. Deciles/tertiles are over active variants."""
    y = df.label.to_numpy()
    act = df.active.to_numpy() == 1
    ad = np.abs(np.asarray(delta, float))
    m_act = (df.act_ref.to_numpy(float) + df.act_alt.to_numpy(float)) / 2
    se = df.skew_se.to_numpy(float)
    keep = act & ~np.isnan(m_act) & ~np.isnan(se)
    ba = np.digitize(m_act, np.quantile(m_act[keep], np.linspace(0, 1, n_act + 1)[1:-1]))
    bs = np.digitize(se, np.quantile(se[keep], np.linspace(0, 1, n_se + 1)[1:-1]))
    num = den = 0.0
    for i in range(n_act):
        for j in range(n_se):
            cell = keep & (ba == i) & (bs == j)
            pos, neg = cell & (y == 1), cell & (y == 0)
            if pos.sum() and neg.sum():
                w = pos.sum() * neg.sum()
                num += _auc(ad[pos], ad[neg]) * w
                den += w
    return num / den if den else np.nan
