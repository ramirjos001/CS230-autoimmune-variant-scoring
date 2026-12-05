"""5-fold locus-group cross-validation folds plus a lockbox (final_report_plan.md §2).

  python code/make_cv_folds.py      # writes data/processed/cv_folds.tsv

- Lockbox: the milestone test split (split == "test"), never used for model selection;
  opened once at the end. Fold = -1.
- The remaining locus groups (milestone train + val) are dealt into 5 folds. Groups are
  the 50-kb single-linkage groups from build_dataset.py, built over T and B together, so a
  locus never straddles two folds in either study.
- Greedy balancing: groups are visited largest-emVar-count first (random tie-break) and
  each goes to the fold with the lowest score, where the score sums each study's
  emVar and variant share. This balances emVars and variants per study across folds.
- Caveat: two locus groups are huge chains under 50-kb linkage, the MHC (chr6 30.4-33.8 Mb,
  5,708 T+B variants) and chr17q21 (45.4-46.8 Mb, 3,114). They cannot be split without
  leakage, so one T fold is essentially a single locus. Report pooled metrics as primary and
  per-fold metrics alongside.
- Training for outer fold k: test = fold k, early-stopping validation = fold (k+1) % 5
  (inner split, never the scored fold), train = the other three folds.
"""
import numpy as np
import pandas as pd

N_FOLDS = 5
SEED = 0


def main():
    df = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str},
                     usecols=["study", "variant", "chrom", "pos", "label", "group", "split"])
    rng = np.random.default_rng(SEED)
    pool = df[df.split != "test"]
    studies = sorted(df.study.unique())

    # per-group counts by study: variants and emVars
    g = pool.groupby(["group", "study"]).agg(n=("label", "size"), e=("label", "sum")).unstack(fill_value=0)
    tot_n = {s: g["n"][s].sum() for s in studies}
    tot_e = {s: g["e"][s].sum() for s in studies}
    gid = g.index.to_numpy()
    e_all = g["e"].sum(axis=1).to_numpy()
    n_all = g["n"].sum(axis=1).to_numpy()
    order = np.lexsort((rng.random(len(gid)), -n_all, -e_all))   # most emVars first

    load_n = np.zeros((N_FOLDS, len(studies)))
    load_e = np.zeros((N_FOLDS, len(studies)))
    fold_of = {}
    for i in order:
        n_i = np.array([g["n"][s].iloc[i] for s in studies])
        e_i = np.array([g["e"][s].iloc[i] for s in studies])
        frac_n = (load_n + n_i) / np.array([tot_n[s] for s in studies])
        frac_e = (load_e + e_i) / np.array([max(tot_e[s], 1) for s in studies])
        present = n_i > 0                            # only the studies this group touches
        score = (frac_n + frac_e)[:, present].max(axis=1)   # most-loaded such study after adding i
        k = int(np.argmin(score + 1e-9 * rng.random(N_FOLDS)))
        fold_of[gid[i]] = k
        load_n[k] += n_i
        load_e[k] += e_i

    df["fold"] = df.group.map(fold_of).fillna(-1).astype(int)
    assert (df.loc[df.split == "test", "fold"] == -1).all()
    assert df.groupby("group").fold.nunique().max() == 1
    df[["study", "variant", "group", "fold"]].to_csv("data/processed/cv_folds.tsv", sep="\t", index=False)

    summ = df.groupby(["study", "fold"]).agg(variants=("label", "size"), emVars=("label", "sum"),
                                             groups=("group", "nunique"))
    print(summ.to_string())
    summ.reset_index().to_csv("data/processed/waterfall_cv_folds.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
