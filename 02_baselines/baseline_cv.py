"""Plan v2 item 1: baselines on the outer CV folds, written in the cnn.py CV file format so
code/eval_cv.py and code/eval_cv_paired.py score them like any model.

  python code/baseline_cv.py                    # all baselines, both training libraries
  python code/baseline_cv.py kmer               # one baseline

Baselines (outer fold k: test = fold k, model selection on val = fold (k+1) % 5, train = rest):
  kmer        k-mer counts (k = 1..5; code/baseline_kmer.py features). emVar score: logistic on
              [mean allele k-mer frequency, |alt - ref| counts]; delta: ridge without intercept on
              (alt - ref) counts, trained on active variants. C / alpha chosen on val.
              Exp single_{T,B}_kmer.
  lentiprobe  linear probe on the frozen CV-safe lentiMPRA CNN encoder (no MPRA fine-tuning):
              delta = ridge on (z_alt - z_ref), emVar score = logistic on [|z_alt - z_ref|,
              (z_alt + z_ref)/2]. Shows how much fine-tuning adds over pretraining. Exp
              single_{T,B}_lentiprobe.
  gcchange    no training: delta = GC fraction(alt oligo) - GC fraction(ref oligo), score = |delta|.
              Exp zs_gcchange (the same per-variant values for every fold file).
Each trained baseline scores both libraries' fold-k test variants (the other library = transfer).
Writes results/cnn/<exp>_cv<k>_seed0_<study>.tsv and results/baseline_cv_log.tsv.
"""
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "code")
from baseline_kmer import features, spear  # noqa: E402
from cnn import CENTRE, cv_split, encode, make_encoder, onehot  # noqa: E402

FOLDS = range(5)


def fit_clf(Xtr, ytr, Xva, yva, Cs=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1)):
    sc = StandardScaler().fit(Xtr)
    best = None
    for C in Cs:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(Xtr), ytr)
        ap = average_precision_score(yva, m.decision_function(sc.transform(Xva)))
        if best is None or ap > best[0]:
            best = (ap, C, m)
    return best, sc


def fit_reg(Dtr, ytr, Dva, yva, alphas=(1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6)):
    sc = StandardScaler(with_mean=False).fit(Dtr)      # no centring: f(alt, ref) = -f(ref, alt)
    best = None
    for a in alphas:
        m = Ridge(alpha=a, fit_intercept=False).fit(sc.transform(Dtr), ytr)
        r = spear(yva, m.predict(sc.transform(Dva)))
        if best is None or r > best[0]:
            best = (r, a, m)
    return best, sc


@torch.no_grad()
def embed(seqs, centre, enc, bs=2048):
    x = torch.tensor(encode(list(seqs), centre))
    return torch.cat([enc(onehot(x[i:i + bs])) for i in range(0, len(x), bs)]).numpy()


def lentiprobe_features(df):
    enc = make_encoder("cnn")
    enc.load_state_dict(torch.load("results/pretrain/encoder_lentimpra_cvsafe_cnn.pt", map_location="cpu"))
    enc.eval()
    zr, za = np.zeros((len(df), 128)), np.zeros((len(df), 128))
    for s in ("T", "B"):
        m = (df.study == s).to_numpy()
        zr[m] = embed(df.ref_seq[m], CENTRE[s], enc)
        za[m] = embed(df.alt_seq[m], CENTRE[s], enc)
    return np.hstack([np.abs(za - zr), (za + zr) / 2]), za - zr


def run(name, X, D, df, log):
    y = df.label.to_numpy()
    sk = df["skew"].to_numpy(float)
    act = (df.active.to_numpy() == 1) & ~np.isnan(sk)
    for k in FOLDS:
        sp = cv_split(df, k)
        for st in ("T", "B"):
            m = (df.study == st).to_numpy()
            tr, va = m & (sp == "train"), m & (sp == "val")
            (ap_va, C, clf), sc = fit_clf(X[tr], y[tr], X[va], y[va])
            (r_va, a, reg), scr = fit_reg(D[tr & act], sk[tr & act], D[va & act], sk[va & act])
            log.append(dict(baseline=name, train=st, fold=k, val_AP=ap_va, C=C, val_rho=r_va, alpha=a))
            for s in ("T", "B"):
                te = (df.study == s).to_numpy() & (sp == "test")
                pd.DataFrame({"variant": df.variant[te].values, "study": s,
                              "score": clf.decision_function(sc.transform(X[te])),
                              "delta": reg.predict(scr.transform(D[te]))}).to_csv(
                    f"results/cnn/single_{st}_{name}_cv{k}_seed0_{s}.tsv", sep="\t", index=False)
            print(f"{name} train {st} fold {k}: val AP {ap_va:.3f} (C {C}), val rho {r_va:.3f} "
                  f"(alpha {a})", flush=True)


def gc(s):
    s = s.str.upper()
    return (s.str.count("G") + s.str.count("C")) / s.str.len()


def main():
    want = set(sys.argv[1:]) or {"kmer", "lentiprobe", "gcchange"}
    df = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str})
    df = df[df.study.isin(["T", "B"])].reset_index(drop=True)
    log = []
    if "gcchange" in want:
        d = (gc(df.alt_seq) - gc(df.ref_seq)).to_numpy()
        for k in FOLDS:
            sp = cv_split(df, k)
            for s in ("T", "B"):
                te = (df.study == s).to_numpy() & (sp == "test")
                pd.DataFrame({"variant": df.variant[te].values, "study": s, "score": np.abs(d[te]),
                              "delta": d[te]}).to_csv(f"results/cnn/zs_gcchange_cv{k}_seed0_{s}.tsv",
                                                      sep="\t", index=False)
        print("gcchange written", flush=True)
    if "lentiprobe" in want:
        X, D = lentiprobe_features(df)
        run("lentiprobe", X, D, df, log)
    if "kmer" in want:
        X, D = features(df)
        run("kmer", X, D, df, log)
    if log:
        out = "results/baseline_cv_log.tsv"
        new = pd.DataFrame(log)
        try:
            old = pd.read_csv(out, sep="\t")
            new = pd.concat([old[~old.baseline.isin(new.baseline.unique())], new], ignore_index=True)
        except FileNotFoundError:
            pass
        new.to_csv(out, sep="\t", index=False)


if __name__ == "__main__":
    main()
