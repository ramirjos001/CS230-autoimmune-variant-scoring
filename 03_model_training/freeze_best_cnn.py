"""Plan v2 §3.3 / item 7: freeze the "best CNN" for the downstream cluster rows (item 8).

  python code/eval_cv_select.py --lib T --cands single_T_lenti_cnn single_T_srch_<id> ...
  python code/eval_cv_select.py --lib B --cands single_B_lenti_cnn single_B_srch_<id> ...
  python code/freeze_best_cnn.py          # -> results/search/best_cnn.json, best_cnn_meta.json

Rule (fixed in final_report_plan_v2.md §3.3 before any result): the config with the best mean
inner-validation skew rho (seed 0, mean over the 5 folds, then over T and B); tie-break: mean
inner-validation matched AUROC. Only configs with all 5 folds in both libraries count.
`lenti_cnn` is the current CNN (arch cnn, default layers).

best_cnn.json holds ONLY the encoder keyword arguments (cnn.py --arch_cfg passes it as
make_encoder(arch, **cfg)), so the architecture name is in best_cnn_meta.json ("arch") and must
be passed as --arch. Training-recipe options of the winner (e.g. --es rho) are in "extra"; they
matter only for MPRA fine-tuning, not for pretraining an encoder.
Also reports, for information only, the inner-val score averaged over every seed available
(stage 2), which does not change the pick.
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

VARS = "data/processed/variants.tsv"


def seed_mean_val(exp, lib):
    """Mean over seeds of the mean over folds of inner-val skew rho, using every seed on disk."""
    v = pd.read_csv(VARS, sep="\t", usecols=["study", "variant", "active", "skew"])
    v = v[(v.study == lib) & (v.active == 1) & v["skew"].notna()]
    per = {}
    for f in os.listdir("results/cnn"):
        m = re.fullmatch(rf"{re.escape(exp)}_cv(\d)_seed(\d+)_{lib}_val\.tsv", f)
        if m:
            p = pd.read_csv(f"results/cnn/{f}", sep="\t").merge(v, on=["study", "variant"])
            per.setdefault(int(m.group(2)), []).append(spearmanr(p.delta, p["skew"]).correlation)
    full = {s: np.mean(r) for s, r in per.items() if len(r) == 5}
    return (float(np.mean(list(full.values()))) if full else np.nan), sorted(full)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank_T", default="results/search/select_T_rank.tsv")
    ap.add_argument("--rank_B", default="results/search/select_B_rank.tsv")
    ap.add_argument("--out_dir", default="results/search")
    a = ap.parse_args()
    rT = pd.read_csv(a.rank_T, sep="\t").assign(id=lambda d: d.exp.str.replace(r"^single_T_", "", regex=True))
    rB = pd.read_csv(a.rank_B, sep="\t").assign(id=lambda d: d.exp.str.replace(r"^single_B_", "", regex=True))
    r = rT.merge(rB, on="id", suffixes=("_T", "_B"))
    r["val_rho"] = (r.val_rho_T + r.val_rho_B) / 2
    r["val_matched"] = (r.val_matched_T + r.val_matched_B) / 2
    r = r.sort_values(["val_rho", "val_matched"], ascending=False).reset_index(drop=True)
    for lib in ("T", "B"):
        sm = [seed_mean_val(f"single_{lib}_{i}", lib) for i in r.id]
        r[f"allseeds_rho_{lib}"] = [x[0] for x in sm]
        r[f"seeds_{lib}"] = [",".join(map(str, x[1])) for x in sm]
    cols = ["id", "val_rho", "val_rho_T", "val_rho_B", "val_matched", "allseeds_rho_T", "allseeds_rho_B",
            "seeds_T", "seeds_B"]
    print(r[cols].round(4).to_string(index=False))
    best = r.id.iloc[0]
    if best == "lenti_cnn":
        arch, cfg, extra = "cnn", {}, ""
    else:
        sid = best.replace("srch_", "", 1)
        c = json.load(open("results/search/configs.json"))[sid]
        arch, cfg, extra = c["arch"], c.get("cfg", {}), c.get("extra", "")
        assert cfg == json.load(open(f"results/search/cfg_{sid}.json")), "cfg file differs from configs.json"
    enc = (f"results/pretrain/encoder_lentimpra_cvsafe_{best}.pt" if best != "lenti_cnn"
           else "results/pretrain/encoder_lentimpra_cvsafe_cnn.pt")
    if not os.path.exists(enc):    # recipe-only configs reuse the current CNN's CV-safe encoder
        enc = "results/pretrain/encoder_lentimpra_cvsafe_cnn.pt"
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(cfg, open(f"{a.out_dir}/best_cnn.json", "w"))
    meta = dict(id=best, arch=arch, cfg=cfg, extra=extra, cvsafe_lenti_encoder=enc,
                rule="best mean inner-val skew rho (seed 0, folds then T/B); tie-break matched AUROC",
                n_candidates=int(len(r)), table=r[cols].round(4).to_dict(orient="records"))
    json.dump(meta, open(f"{a.out_dir}/best_cnn_meta.json", "w"), indent=1)
    print(f"\nbest CNN: {best} (arch {arch}, cfg {cfg}, extra {extra!r}); "
          f"wrote {a.out_dir}/best_cnn.json and best_cnn_meta.json")


if __name__ == "__main__":
    main()
