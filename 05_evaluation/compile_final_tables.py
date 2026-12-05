"""Compile every final (20,000-resample) summary and paired-test file into two master tables
(added 2026-12-02; reads only result files, recomputes nothing).

  .venv/bin/python code/compile_final_tables.py

Reads   results/final*/summary_*_summary.tsv and results/final*/paired_*.tsv
Writes  results/FINAL_summary_all.tsv  one row per (exp, test library); own_library = True when the
                                       model was trained on that library (zero-shot rows: always True)
        results/FINAL_paired_all.tsv   every paired comparison row, with the source file in `source`
Summary values are seed means over 3 seeds (1 for seed-0-only rows); CIs are 95% locus-group
bootstrap. Paired rows use the estimand stated in the file (final tables: ensemble).
"""
import glob

import pandas as pd

S = []
for f in sorted(glob.glob("results/final*/summary_*_summary.tsv")):
    d = pd.read_csv(f, sep="\t")
    d["source"] = f
    S.append(d)
s = pd.concat(S, ignore_index=True).drop_duplicates(["exp", "study"], keep="last")


def own(r):
    e = r.exp
    if e.startswith(("single_T", "ens_T")):
        return r.study == "T"
    if e.startswith(("single_B", "ens_B")):
        return r.study == "B"
    return True                      # zero-shot / label-free rows


s["own_library"] = s.apply(own, axis=1)
cols = ["exp", "study", "own_library", "seeds", "n", "emVars", "skew_rho", "rho_lo", "rho_hi",
        "matched_auroc", "matched_lo", "matched_hi", "matched_auroc_se", "AP", "AP_lo", "AP_hi",
        "AP_active", "allelic_auroc", "activity_auroc", "sign_acc", "source"]
s[[c for c in cols if c in s.columns]].sort_values(["own_library", "study", "skew_rho"],
                                                   ascending=[False, True, False]).to_csv(
    "results/FINAL_summary_all.tsv", sep="\t", index=False)

P = []
for f in sorted(glob.glob("results/final*/paired_*.tsv")):
    d = pd.read_csv(f, sep="\t")
    d["source"] = f
    P.append(d)
p = pd.concat(P, ignore_index=True)
p.to_csv("results/FINAL_paired_all.tsv", sep="\t", index=False)
print(f"summary rows {len(s)} ({s.own_library.sum()} own-library) from {len(S)} files; "
      f"paired rows {len(p)} from {len(P)} files")
