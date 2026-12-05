"""Score the k-mer baselines on the outside B-cell test set (data/processed/external_lcl_test.tsv).

Refits the classifier and ridge exactly as baseline_kmer.py does (hyperparameters chosen on
validation), on the B-cell training set and, for transfer, on the T-cell training set.
Writes (overwrites) results/external_results.tsv.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
from baseline_kmer import features, fit_classifier, fit_regressor  # noqa: E402
from metrics import evaluate  # noqa: E402


def main():
    df = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str})
    ext = pd.read_csv("data/processed/external_lcl_test.tsv", sep="\t", dtype={"chrom": str})
    X, D = features(df)
    Xe, De = features(ext)
    rows = []
    for st in ("B", "T"):
        m = (df.study == st).to_numpy()
        sp = df.split.to_numpy()
        y = df.label.to_numpy()
        tr, va = m & (sp == "train"), m & (sp == "val")
        (_, C, clf), sc = fit_classifier(X[tr], y[tr], X[va], y[va])
        sk = df["skew"].to_numpy()
        act = (df.active.to_numpy() == 1) & ~np.isnan(sk)
        (_, a, reg), scr = fit_regressor(D[tr & act], sk[tr & act], D[va & act], sk[va & act])
        score = clf.decision_function(sc.transform(Xe))
        delta = reg.predict(scr.transform(De))
        for s in ext.study.unique():
            k = (ext.study == s).to_numpy()
            rows.append(dict(model=f"k-mer, trained on {st}", test_study=s, hyper=f"C={C}, alpha={a}",
                             **evaluate(ext[k], score[k], delta[k])))
    res = pd.DataFrame(rows)
    res.to_csv("results/external_results.tsv", sep="\t", index=False)
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
