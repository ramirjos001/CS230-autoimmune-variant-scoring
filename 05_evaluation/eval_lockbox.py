"""eval_lockbox.py -- score the frozen rows on the lockbox (fold -1), ONCE.

  # 1. dry run: a CV fold stands in for the lockbox (reads results/cnn/ + CV labels only;
  #    never opens --labels and never reads results/lockbox/)
  python code/eval_lockbox.py --dry_run_fold 0 --exps single_B_srch_k7_deep6 ... \
      --ref single_B_srch_k7_deep6 --out <scratch prefix>

  # 2. the one real opening (needs the labels file from the full project tree)
  python code/eval_lockbox.py --labels /path/to/variants_with_lockbox.tsv \
      --exps <frozen rows> --ref_T single_T_srch_k7_deep6 --ref_B single_B_srch_k7_deep6 \
      --n_boot 20000 --out results/lockbox_eval/final --i_am_opening_the_lockbox

Predictions: results/lockbox/<exp>_seed<s>_<study>.tsv (variant, study, score, delta), written
by code/score_lockbox.py (CNN rows: mean of the 5 outer-fold models) and
code/import_external_scores.py (zero-shot rows: the track picked most often across folds).
Each exp is scored on every library it has files for (T-trained models on B too, as in CV).

Metrics: the CV functions themselves (eval_cv.metrics for point estimates; eval_cv_paired.metrics
for the bootstrap), so lockbox and CV numbers mean the same thing. Per (exp, study):
  seedmean  metric per seed, averaged  (the estimand of the CV summary tables)
  ensemble  score/delta averaged over seeds first (the estimand of the paired tests)
95% CIs from locus-group resamples shared by all exps of a study (paired). With --ref_<study>,
every other exp gets metric(exp) - metric(ref) with CI, two-sided bootstrap p and Holm over
skew_rho (the pre-registered primary metric, plan v2 decision 2).

Safety (a lockbox is spent the first time it is looked at):
  * the real run needs --i_am_opening_the_lockbox, refuses if <out>_summary.tsv exists, and
    writes <out>_OPENED.txt: time, command, sha256 of the labels file and of every prediction file;
  * every exp must cover exactly the lockbox variant set of the study (no partial rows);
  * labels must cover every lockbox variant; the lockbox set and locus groups come from
    data/variants_scoring.tsv (fold < 0), never from the labels file.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import eval_cv  # noqa: E402
import eval_cv_paired  # noqa: E402

SHOW = eval_cv_paired.SHOW            # matched_auroc, skew_rho, matched_auroc_se, AP, AP_active
POINT = eval_cv.METRICS
LABEL_COLS = ["label", "active", "skew", "skew_se", "act_ref", "act_alt"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_preds(exp, study, dry_fold):
    if dry_fold is None:
        pat = re.compile(rf"results/lockbox/{re.escape(exp)}_seed(\d+)_{study}\.tsv$")
        fs = [f for f in glob.glob(f"results/lockbox/{exp}_seed*_{study}.tsv") if pat.match(f)]
    else:
        pat = re.compile(rf"results/cnn/{re.escape(exp)}_cv{dry_fold}_seed(\d+)_{study}\.tsv$")
        fs = [f for f in glob.glob(f"results/cnn/{exp}_cv{dry_fold}_seed*_{study}.tsv") if pat.match(f)]
    per = {int(pat.match(f).group(1)): pd.read_csv(f, sep="\t").set_index("variant")[["score", "delta"]]
           for f in sorted(fs)}
    return per, sorted(fs)


_BOOT = {}


def _boot_one(take):
    """Metrics of every exp on one locus-group resample: (seed-mean, ensemble) per exp; None if no emVar."""
    B = _BOOT
    vb = B["v"].iloc[take].reset_index(drop=True)
    if vb.label.sum() == 0:
        return None
    out = {}
    for e in B["exps"]:
        ms = [eval_cv_paired.metrics(vb, s_[take], d_[take]) for s_, d_ in zip(B["S"][e], B["D"][e])]
        me = ms[0] if len(ms) == 1 else eval_cv_paired.metrics(vb, B["ES"][e][take], B["ED"][e][take])
        out[e] = ({m: np.mean([x[m] for x in ms]) for m in SHOW}, {m: me[m] for m in SHOW})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--labels", help="TSV with study, variant and " + ", ".join(LABEL_COLS) +
                    " for (at least) every lockbox variant")
    ap.add_argument("--ref_T", default="", help="reference exp for paired diffs on T")
    ap.add_argument("--ref_B", default="", help="reference exp for paired diffs on B")
    ap.add_argument("--ref", default="", help="same reference for both studies")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="processes for the bootstrap (same results)")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--dry_run_fold", type=int, default=None,
                    help="use CV fold k as a stand-in lockbox (CV predictions + CV labels)")
    ap.add_argument("--i_am_opening_the_lockbox", action="store_true")
    a = ap.parse_args(argv)

    dry = a.dry_run_fold is not None
    if dry and (a.labels or a.i_am_opening_the_lockbox):
        sys.exit("[stop] --dry_run_fold never takes --labels or --i_am_opening_the_lockbox")
    if not dry:
        if not (a.labels and a.i_am_opening_the_lockbox):
            sys.exit("[stop] the real run needs --labels and --i_am_opening_the_lockbox")
        if os.path.exists(f"{a.out}_summary.tsv"):
            sys.exit(f"[stop] {a.out}_summary.tsv exists: the lockbox has been opened with this "
                     f"prefix already. Do not re-run; read that file.")
    refs = {"T": a.ref_T or a.ref, "B": a.ref_B or a.ref}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    # ---- variant set, groups and labels -------------------------------------------------
    if dry:
        lab = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str},
                          usecols=["study", "variant", "group"] + LABEL_COLS)
        f = pd.read_csv("data/processed/cv_folds.tsv", sep="\t")[["study", "variant", "fold"]]
        V = lab.merge(f, on=["study", "variant"], validate="one_to_one")
        V = V[V.fold == a.dry_run_fold].drop(columns="fold")
        labels_sha = "dry run: data/processed/variants.tsv " + sha("data/processed/variants.tsv")
    else:
        sc = pd.read_csv("data/variants_scoring.tsv", sep="\t", usecols=["study", "variant", "fold", "group"])
        lb = sc[sc.fold < 0][["study", "variant", "group"]]
        lab = pd.read_csv(a.labels, sep="\t", dtype={"chrom": str})
        miss_c = [c for c in LABEL_COLS if c not in lab.columns]
        if miss_c:
            sys.exit(f"[stop] {a.labels} lacks columns {miss_c}")
        lab = lab[["study", "variant"] + LABEL_COLS].drop_duplicates(["study", "variant"])
        V = lb.merge(lab, on=["study", "variant"], how="left", validate="one_to_one")
        nmiss = int(V.label.isna().sum())
        if nmiss:
            sys.exit(f"[stop] {nmiss} lockbox variants have no label in {a.labels}")
        labels_sha = f"{a.labels} {sha(a.labels)}"
    print(f"[{'DRY RUN fold ' + str(a.dry_run_fold) if dry else 'LOCKBOX'}] "
          + ", ".join(f"{s}: {int((V.study == s).sum())} variants, {int(V[V.study == s].label.sum())} emVars"
                      for s in ("T", "B")))

    summary, paired, used = [], [], []
    for study in ("T", "B"):
        v = V[V.study == study].sort_values("variant").reset_index(drop=True)
        if v.empty:
            continue
        want = set(v.variant)
        preds = {}
        for e in a.exps:
            per, fs = load_preds(e, study, a.dry_run_fold)
            if not per:
                print(f"  [skip] {e} has no {study} predictions")
                continue
            for s, p in per.items():
                if set(p.index) != want:
                    sys.exit(f"[stop] {e} seed {s} on {study}: {len(set(p.index) ^ want)} variants differ "
                             f"from the {'fold' if dry else 'lockbox'} set (partial or wrong rows)")
                if p[["score", "delta"]].isna().any().any():
                    sys.exit(f"[stop] {e} seed {s} on {study}: NaN predictions")
            preds[e] = {s: p.loc[v.variant] for s, p in per.items()}
            used += fs
        exps = list(preds)
        ref = refs[study] if refs[study] in preds else ""
        if refs[study] and not ref:
            print(f"  [warn] reference {refs[study]} has no {study} predictions; no paired diffs on {study}")

        # score/delta arrays: per seed, and the seed ensemble
        S = {e: [preds[e][s].score.to_numpy() for s in sorted(preds[e])] for e in exps}
        D = {e: [preds[e][s].delta.to_numpy() for s in sorted(preds[e])] for e in exps}
        ES = {e: np.mean(S[e], 0) for e in exps}
        ED = {e: np.mean(D[e], 0) for e in exps}

        def frame(sc, dl, take=None):
            d = v if take is None else v.iloc[take].reset_index(drop=True)
            return d.assign(score=sc if take is None else sc[take], delta=dl if take is None else dl[take])

        # point estimates with the CV summary function (all metrics)
        point = {}
        for e in exps:
            sm = pd.DataFrame([eval_cv.metrics(frame(s_, d_)) for s_, d_ in zip(S[e], D[e])]).mean()
            en = eval_cv.metrics(frame(ES[e], ED[e]))
            point[e] = (sm, en)

        # shared locus-group bootstrap
        groups = v.group.to_numpy()
        ug = np.unique(groups)
        idx = {g: np.where(groups == g)[0] for g in ug}
        rng = np.random.default_rng(a.seed)
        bs = {e: {m: [] for m in SHOW} for e in exps}      # seedmean
        be = {e: {m: [] for m in SHOW} for e in exps}      # ensemble
        # resample index sets drawn up front in the same order as before (identical rng stream), then
        # evaluated serially or in worker processes; results are gathered in draw order
        takes = [np.concatenate([idx[g] for g in rng.choice(ug, len(ug))]) for _ in range(a.n_boot)]
        _BOOT.update(v=v, S=S, D=D, ES=ES, ED=ED, exps=exps)
        if a.workers > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(a.workers) as pool:
                res = pool.map(_boot_one, takes, chunksize=max(1, len(takes) // (a.workers * 8)))
        else:
            res = [_boot_one(t) for t in takes]
        for r in res:
            if r is None:
                continue
            for e in exps:
                for m in SHOW:
                    bs[e][m].append(r[e][0][m])
                    be[e][m].append(r[e][1][m])

        for e in exps:
            sm, en = point[e]
            row = dict(exp=e, study=study, seeds=len(S[e]), n=len(v), emVars=int(v.label.sum()),
                       locus_groups=len(ug), n_boot=a.n_boot)
            for m in POINT:
                row[m] = sm[m]
                row[f"{m}_ens"] = en[m]
            for m in SHOW:
                row[f"{m}_lo"], row[f"{m}_hi"] = np.nanpercentile(bs[e][m], [2.5, 97.5])
                row[f"{m}_ens_lo"], row[f"{m}_ens_hi"] = np.nanpercentile(be[e][m], [2.5, 97.5])
            summary.append(row)
            if ref and e != ref:
                for m in SHOW:
                    diff = np.array(be[e][m]) - np.array(be[ref][m])
                    diff = diff[~np.isnan(diff)]
                    paired.append(dict(study=study, exp=e, vs=ref, metric=m, estimand="ensemble",
                                       value=point[e][1][m], ref_value=point[ref][1][m],
                                       diff=point[e][1][m] - point[ref][1][m],
                                       diff_lo=np.percentile(diff, 2.5), diff_hi=np.percentile(diff, 97.5),
                                       p=min(1.0, 2 * (1 + min((diff <= 0).sum(), (diff >= 0).sum()))
                                             / (len(diff) + 1))))

    s = pd.DataFrame(summary)
    s.to_csv(f"{a.out}_summary.tsv", sep="\t", index=False)
    if paired:
        p = pd.DataFrame(paired)
        for study in p.study.unique():
            t = (p.study == study) & (p.metric == "skew_rho")
            p.loc[t, "p_holm"] = eval_cv_paired.holm(p.loc[t, "p"])
        p.to_csv(f"{a.out}_paired.tsv", sep="\t", index=False)
    if not dry:
        with open(f"{a.out}_OPENED.txt", "w") as f:
            f.write(f"lockbox opened {datetime.datetime.now().isoformat()}\n")
            f.write("command: " + " ".join(sys.argv) + "\n")
            f.write(f"labels: {labels_sha}\n")
            for u in sorted(set(used)):
                f.write(f"pred: {u} {sha(u)}\n")
    show = ["exp", "study", "seeds", "emVars", "skew_rho", "skew_rho_lo", "skew_rho_hi", "skew_rho_ens",
            "matched_auroc", "matched_auroc_lo", "matched_auroc_hi", "AP", "AP_active"]
    print(s[show].round(3).to_string(index=False))
    if paired:
        print(p[p.metric.isin(["skew_rho", "matched_auroc", "AP_active"])]
              [["study", "exp", "vs", "metric", "value", "ref_value", "diff", "diff_lo", "diff_hi", "p", "p_holm"]]
              .round(3).to_string(index=False))
    print(f"wrote {a.out}_summary.tsv" + (f", {a.out}_paired.tsv" if paired else "")
          + ("" if dry else f", {a.out}_OPENED.txt"))


if __name__ == "__main__":
    main()
