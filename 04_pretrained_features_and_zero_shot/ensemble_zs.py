"""Fixed 50/50 ensemble of a trained CV model and a zero-shot row (added 2026-12-02; HANDOFF §10.z8).

  python code/ensemble_zs.py --cnn single_T_srch_k7_deep6 --zs zs_chrombpnet_genomic_mean \
      --study T --out ens_T_k7_cbpzs

For every fold k and CNN seed s, reads results/cnn/<cnn>_cv<k>_seed<s>_<study>.tsv and the
zero-shot file results/cnn/<zs>_cv<k>_seed0_<study>.tsv (same held-out variants), and writes
results/cnn/<out>_cv<k>_seed<s>_<study>.tsv with
  delta = 0.5 * delta_cnn / sd(delta_cnn) + 0.5 * delta_zs / sd(delta_zs)
  score = 0.5 * z(score_cnn) + 0.5 * z(score_zs)
where sd and z are taken over that held-out file. The weight is fixed (not tuned) and no
labels are read, so this adds no selection on the CV pool. Missing zero-shot scores are
already delta 0 in the zs files.

  --lockbox: same combination on the lockbox prediction files (results/lockbox/<cnn>_seed<s>_<study>.tsv
  + results/lockbox/<zs>_seed0_<study>.tsv -> results/lockbox/<out>_seed<s>_<study>.tsv). Reads no labels.
"""
import argparse


import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--cnn", required=True)
ap.add_argument("--zs", required=True)
ap.add_argument("--study", required=True, choices=["T", "B"])
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--lockbox", action="store_true")
a = ap.parse_args()

z = lambda x: (x - x.mean()) / x.std()
if a.lockbox:
    F = lambda e, s, k: f"results/lockbox/{e}_seed{s}_{a.study}.tsv"
else:
    F = lambda e, s, k: f"results/cnn/{e}_cv{k}_seed{s}_{a.study}.tsv"
for k in ([None] if a.lockbox else range(5)):
    zs = pd.read_csv(F(a.zs, 0, k), sep="\t").set_index("variant")
    for s in a.seeds:
        c = pd.read_csv(F(a.cnn, s, k), sep="\t")
        q = zs.loc[c.variant]
        assert len(q) == len(c) and q.delta.notna().all()
        out = c[["variant", "study"]].assign(
            score=0.5 * z(c.score.to_numpy()) + 0.5 * z(q.score.to_numpy()),
            delta=0.5 * c.delta.to_numpy() / c.delta.std() + 0.5 * q.delta.to_numpy() / q.delta.std())
        out.to_csv(F(a.out, s, k), sep="\t", index=False)
print("wrote", F(a.out, "{" + ",".join(map(str, a.seeds)) + "}", "{0..4}"))
