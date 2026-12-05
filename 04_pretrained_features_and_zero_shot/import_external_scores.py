"""Plan v2 items 9-10: bring cluster outputs back into the local CV evaluation.

Zero-shot scores (item 9), one long-format file per model and mode (cluster README, item 9):
  python code/import_external_scores.py zs --zs cluster_results/zs_borzoi_oligo.tsv.gz \
      --tracks cluster_results/zs_borzoi_tracks.tsv --filter "assay=DNASE|ATAC" --how select
  -> results/cnn/zs_borzoi_oligo_<how>_cv{k}_seed0_{T,B}.tsv   (scored by code/eval_cv.py)
     results/lockbox/zs_borzoi_oligo_<how>_seed0_{T,B}.tsv      (never read by eval_cv.py)
     results/external/zs_borzoi_oligo_<how>_picks.tsv            (which track was used, and why)

  --how select  per outer fold k and study, use the filtered track with the highest
                Spearman(delta, measured skew) on active variants of the inner-val fold (k+1) % 5
                (the same rule as eval_cv_select.py: the test fold never informs the choice)
  --how mean    mean over the filtered tracks of delta / sd(delta) (no labels used at all)
  --how fixed   one pre-specified track per study: --track_T <id> --track_B <id>
  score = |delta| (zero-shot models have no emVar head), delta = alt - ref.

Fine-tuned per-fold predictions (item 10):
  python code/import_external_scores.py folds --dir cluster_results --exp single_B_ftAG1lenti
  checks <exp>_cv{k}_seed{s}_{T,B}.tsv (columns, no NaN, variant set = that fold's variants),
  copies them to results/cnn/ and moves <exp>_lockbox_cv{k}_seed{s}_{T,B}.tsv to results/lockbox/.
  Lockbox files must never sit in results/cnn/: eval_cv.py would read <exp>_lockbox as a CV exp.

Track filter: "col=regex[;col=regex]" on the tracks file (case-insensitive), e.g.
  "assay=DNASE|ATAC;cell_type=CD4|T cell|B cell|GM12878". Only matching tracks are loaded, so
  the long file is streamed in chunks and never held in memory whole.
"""
import argparse
import glob
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FOLDS = "data/processed/cv_folds.tsv"
VARS = "data/processed/variants.tsv"


SCORING = "data/variants_scoring.tsv"   # all variants incl. the lockbox (fold -1); NO labels


def load_truth():
    v = pd.read_csv(VARS, sep="\t", dtype={"chrom": str},
                    usecols=["study", "variant", "active", "skew"])
    f = pd.read_csv(FOLDS, sep="\t")[["study", "variant", "fold"]]
    t = v.merge(f, on=["study", "variant"], validate="one_to_one")
    # 2026-12-04 fix: the full tables from the preprocessing scripts also hold fold -1 rows (with
    # labels). Keep only CV rows here; fold -1 is appended below, label-free.
    full_lb = t.loc[t.fold < 0, ["study", "variant", "fold"]]
    t = t[t.fold >= 0]
    # Fix 2026-12-01: the CV files above hold no lockbox rows, so lockbox predictions came out
    # empty. Add the lockbox variants (fold -1) from the label-free scoring table; their
    # active/skew stay NaN (no lockbox labels exist in this tree, and none are needed here).
    if os.path.exists(SCORING):          # cluster bundle (01_data/make_cluster_bundle.py)
        sc = pd.read_csv(SCORING, sep="\t", usecols=["study", "variant", "fold"])
        lb = sc[sc.fold < 0]
    else:                                 # full tables only: fold -1 rows in variants.tsv order
        lb = full_lb
    assert not set(zip(lb.study, lb.variant)) & set(zip(t.study, t.variant)), "lockbox in CV pool"
    return pd.concat([t, lb.assign(active=np.nan, skew=np.nan)], ignore_index=True)


def track_filter(tracks_path, spec):
    if not tracks_path:
        return None
    t = pd.read_csv(tracks_path, sep="\t", dtype=str).fillna("")
    keep = np.ones(len(t), bool)
    for part in filter(None, (spec or "").split(";")):
        col, rx = part.split("=", 1)
        keep &= t[col.strip()].str.contains(rx, flags=re.I, regex=True).to_numpy()
    print(f"track filter {spec!r}: {keep.sum()} of {len(t)} tracks")
    return set(t.track_id[keep])


def read_wide(path, keep):
    parts = []
    for ch in pd.read_csv(path, sep="\t", chunksize=2_000_000, dtype={"track_id": str},
                          usecols=["study", "variant", "track_id", "delta"]):
        parts.append(ch if keep is None else ch[ch.track_id.isin(keep)])
    d = pd.concat(parts)
    assert not d.duplicated(["study", "variant", "track_id"]).any(), "duplicate rows"
    return d.pivot(index=["study", "variant"], columns="track_id", values="delta")


def write_pred(exp, df, delta, lockbox_only=False):
    out = df[["variant", "study"]].assign(score=np.abs(delta), delta=delta)
    os.makedirs("results/lockbox", exist_ok=True)
    for s in ("T", "B"):
        for k in range(5):
            o = out[(df.study == s).to_numpy() & (df.fold == k).to_numpy()]
            f = f"results/cnn/{exp}_cv{k}_seed0_{s}.tsv"
            if lockbox_only:            # leave the CV files alone, but prove they would not change
                old = pd.read_csv(f, sep="\t")
                assert (old.variant.to_numpy() == o.variant.to_numpy()).all() and \
                    np.allclose(old.delta.to_numpy(), o.delta.to_numpy(), rtol=1e-12, atol=0), \
                    f"{f}: CV predictions would change"
                continue
            o.to_csv(f, sep="\t", index=False)
        lb = out[(df.study == s).to_numpy() & (df.fold < 0).to_numpy()]
        lb.to_csv(f"results/lockbox/{exp}_seed0_{s}.tsv", sep="\t", index=False)


def cmd_zs(a):
    exp = a.name or re.sub(r"\.tsv(\.gz)?$", "", os.path.basename(a.zs))
    exp = f"{exp}_{a.how}"
    keep = track_filter(a.tracks, a.filter)
    if a.how == "fixed":
        keep = {a.track_T, a.track_B}
    W = read_wide(a.zs, keep)
    truth = load_truth()
    df = truth.merge(W.reset_index(), on=["study", "variant"], how="left")
    tr = list(W.columns)
    miss = df[tr].isna().all(axis=1)
    print(f"{len(tr)} tracks; {len(df)} variants, {int(miss.sum())} unscored "
          f"(T {int(miss[df.study == 'T'].sum())}, B {int(miss[df.study == 'B'].sum())}); unscored get delta 0")
    delta = np.zeros(len(df))
    picks = []
    for s in ("T", "B"):
        ms = (df.study == s).to_numpy()
        # scale each track by its s.d. over all of this study's variants (no labels, no centring,
        # so the sign of alt - ref is kept): fold pieces picked from different tracks are then on
        # one scale when eval_cv.py pools the 5 folds
        # (over CV-pool rows only, so adding the lockbox rows leaves the CV predictions unchanged)
        sd = np.nanstd(df.loc[ms & (df.fold >= 0).to_numpy(), tr].to_numpy(float), 0)
        sd[~(sd > 0)] = 1
        df.loc[ms, tr] = df.loc[ms, tr] / sd
        X = df.loc[ms, tr].to_numpy(float)
        if a.how == "mean":
            delta[ms] = np.nan_to_num(np.nanmean(X, 1))
            picks.append(dict(study=s, fold="all", track=f"mean of {len(tr)}"))
            continue
        if a.how == "fixed":
            t = a.track_T if s == "T" else a.track_B
            delta[ms] = np.nan_to_num(df.loc[ms, t].to_numpy(float))
            picks.append(dict(study=s, fold="all", track=t))
            continue
        sub = df[ms]
        for k in range(5):
            v = ((sub.fold == (k + 1) % 5) & (sub.active == 1) & sub["skew"].notna()).to_numpy()
            rho = {t: spearmanr(sub["skew"][v], sub[t][v], nan_policy="omit").correlation for t in tr}
            best = max(rho, key=lambda t: -np.inf if np.isnan(rho[t]) else rho[t])
            te = ms & (df.fold == k).to_numpy()
            delta[te] = np.nan_to_num(df.loc[te, best].to_numpy(float))
            picks.append(dict(study=s, fold=k, track=best, val_rho=rho[best], n_val=int(v.sum())))
        # lockbox: the track picked most often across the 5 outer folds (no lockbox labels used)
        lb = ms & (df.fold < 0).to_numpy()
        top = pd.Series([p["track"] for p in picks if p["study"] == s]).mode()[0]
        delta[lb] = np.nan_to_num(df.loc[lb, top].to_numpy(float))
        picks.append(dict(study=s, fold="lockbox", track=top))
    write_pred(exp, df, delta, a.lockbox_only)
    n_lb = {s: int(((df.study == s) & (df.fold < 0)).sum()) for s in ("T", "B")}
    print(f"lockbox rows written: T {n_lb['T']}, B {n_lb['B']}")
    os.makedirs("results/external", exist_ok=True)
    pk = pd.DataFrame(picks)
    if a.lockbox_only:                  # picks must match the earlier import exactly
        old = pd.read_csv(f"results/external/{exp}_picks.tsv", sep="\t", dtype=str)
        assert (old.track.to_numpy() == pk.track.astype(str).to_numpy()).all(), "picks changed"
    pk.to_csv(f"results/external/{exp}_picks.tsv", sep="\t", index=False)
    print(pk.to_string(index=False))
    print(f"wrote results/cnn/{exp}_cv{{0..4}}_seed0_{{T,B}}.tsv; evaluate with "
          f"code/eval_cv.py --out results/cv_external {exp} ...")


def cmd_folds(a):
    truth = load_truth()
    os.makedirs("results/lockbox", exist_ok=True)
    pat = re.compile(rf"{re.escape(a.exp)}_(lockbox_)?cv(\d)_seed(\d+)_([TB])\.tsv$")
    n = 0
    for f in sorted(glob.glob(os.path.join(a.dir, f"{a.exp}_*.tsv"))):
        m = pat.search(os.path.basename(f))
        if not m:
            continue
        lock, k, s = bool(m.group(1)), int(m.group(2)), m.group(4)
        p = pd.read_csv(f, sep="\t")
        assert list(p.columns[:4]) == ["variant", "study", "score", "delta"], f"{f}: bad columns"
        assert (p.study == s).all() and p[["score", "delta"]].notna().all().all(), f"{f}: study/NaN"
        want = truth[(truth.study == s) & ((truth.fold < 0) if lock else (truth.fold == k))].variant
        got = set(p.variant)
        assert got <= set(want), f"{f}: {len(got - set(want))} variants not in this fold"
        if len(got) < len(want):
            print(f"  warning {os.path.basename(f)}: {len(want) - len(got)} of {len(want)} variants missing")
        dst = "results/lockbox" if lock else "results/cnn"
        shutil.copy(f, os.path.join(dst, os.path.basename(f)))
        n += 1
    print(f"imported {n} files for {a.exp}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    z = sp.add_parser("zs")
    z.add_argument("--zs", required=True)
    z.add_argument("--tracks", default="")
    z.add_argument("--filter", default="")
    z.add_argument("--how", choices=["select", "mean", "fixed"], default="select")
    z.add_argument("--track_T", default="")
    z.add_argument("--track_B", default="")
    z.add_argument("--name", default="", help="exp name stem (default: the zs file name)")
    z.add_argument("--lockbox_only", action="store_true",
                   help="write only results/lockbox/ files; assert the CV files and picks are unchanged")
    f = sp.add_parser("folds")
    f.add_argument("--dir", required=True)
    f.add_argument("--exp", required=True)
    a = ap.parse_args()
    if a.cmd == "zs":
        if a.how == "fixed" and not (a.track_T and a.track_B):
            sys.exit("--how fixed needs --track_T and --track_B")
        cmd_zs(a)
    else:
        cmd_folds(a)


if __name__ == "__main__":
    main()
