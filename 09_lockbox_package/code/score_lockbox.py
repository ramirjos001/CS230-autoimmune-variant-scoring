"""Score the lockbox (fold -1 variants) with the CV fold models of trained experiments.

  python code/score_lockbox.py single_T_lenti_cnn single_B_srch_k7_deep6 ...   # named experiments
  python code/score_lockbox.py --all                                        # every complete CV experiment
  python code/score_lockbox.py --gc                                         # also the GC-change baseline

For each experiment and seed, every one of the 5 outer-fold models (results/models/<exp>_cv<k>_seed<s>.pt)
scores all lockbox variants of both libraries; the 5 predictions are averaged (a fold ensemble), and
written to results/lockbox/<exp>_seed<s>_{T,B}.tsv (variant, study, score, delta), the same columns as
the CV files. A seed is skipped unless all 5 fold models exist. No labels are read here.

Sequences: data/variants_scoring.tsv (handout / cluster bundle; fold column) if present, else
data/lockbox/lockbox_labels.tsv (lockbox package), else data/processed/variants.tsv +
data/processed/cv_folds.tsv (laptop). Architectures are resolved from
the experiment tag: _scratch_/_lenti_<arch>, _X_cnn, _LX_cnn, _srch_<id> (configs.json), _big_<id>
(configs_big.json). Models were trained without reverse-complement averaging, so none is applied.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "code")
from cnn import CENTRE, PairedCNN, encode  # noqa: E402

CFG_DIRS = ["results/search", "configs"]


def find_cfg(name):
    for d in CFG_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return json.load(open(p))
    raise FileNotFoundError(name)


def resolve(exp):
    tag = re.sub(r"^single_[TB]", "", exp)
    m = re.fullmatch(r"_(scratch|lenti)_(cnn|attnpool|lstm|transformer)", tag)
    if m:
        return m.group(2), {}
    if tag in ("_X_cnn", "_LX_cnn"):
        return "cnn", {}
    m = re.fullmatch(r"_srch_(.+)", tag)
    if m:
        c = find_cfg("configs.json")[m.group(1)]
        return c["arch"], c.get("cfg", {})
    m = re.fullmatch(r"_(big_.+)", tag)
    if m:
        c = find_cfg("configs_big.json")[m.group(1)]
        return c["arch"], c.get("cfg", {})
    raise ValueError(f"cannot resolve the architecture of {exp}")


def lockbox_sequences():
    if os.path.exists("data/variants_scoring.tsv"):
        v = pd.read_csv("data/variants_scoring.tsv", sep="\t", dtype={"chrom": str})
        v = v[v.fold < 0]
    elif os.path.exists("data/lockbox/lockbox_labels.tsv"):          # the lockbox package
        v = pd.read_csv("data/lockbox/lockbox_labels.tsv", sep="\t", dtype={"chrom": str})
    else:
        v = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str},
                        usecols=["study", "variant", "ref_seq", "alt_seq"])
        f = pd.read_csv("data/processed/cv_folds.tsv", sep="\t")
        v = v.merge(f[["study", "variant", "fold"]], on=["study", "variant"])
        v = v[v.fold < 0]
    return v[["study", "variant", "ref_seq", "alt_seq"]].reset_index(drop=True)


def complete_seeds(exp):
    seeds = {}
    for p in glob.glob(f"results/models/{exp}_cv[0-4]_seed*.pt"):
        m = re.search(r"_cv(\d)_seed(\d+)\.pt$", p)
        seeds.setdefault(int(m.group(2)), set()).add(int(m.group(1)))
    return sorted(s for s, ks in seeds.items() if ks == set(range(5)))


@torch.no_grad()
def score(exp, v, device):
    arch, cfg = resolve(exp)
    xr = np.concatenate([encode(v.ref_seq[v.study == s].tolist(), CENTRE[s]) for s in ("T", "B")])
    xa = np.concatenate([encode(v.alt_seq[v.study == s].tolist(), CENTRE[s]) for s in ("T", "B")])
    order = pd.concat([v[v.study == s] for s in ("T", "B")])
    xr, xa = torch.tensor(xr), torch.tensor(xa)
    written = []
    for seed in complete_seeds(exp):
        sc, de = [], []
        for k in range(5):
            model = PairedCNN(1, emb=128, arch=arch, cfg=cfg).to(device)
            sd = torch.load(f"results/models/{exp}_cv{k}_seed{seed}.pt", map_location=device, weights_only=True)
            model.load_state_dict(sd)
            model.eval()
            s_k, d_k = [], []
            for i in range(0, len(xr), 2048):
                h = torch.zeros(len(xr[i:i + 2048]), dtype=torch.long, device=device)
                _, _, d, logit = model(xr[i:i + 2048].to(device), xa[i:i + 2048].to(device), h)
                s_k.append(logit.cpu()); d_k.append(d.cpu())
            sc.append(torch.cat(s_k).numpy()); de.append(torch.cat(d_k).numpy())
        out = order[["variant", "study"]].assign(score=np.mean(sc, 0), delta=np.mean(de, 0))
        for s in ("T", "B"):
            out[out.study == s].to_csv(f"results/lockbox/{exp}_seed{seed}_{s}.tsv", sep="\t", index=False)
        written.append(seed)
    return arch, written


def gc_change(v):
    gc = lambda s: (s.str.count("G") + s.str.count("C")) / s.str.len()
    d = (gc(v.alt_seq) - gc(v.ref_seq)).to_numpy()
    out = v[["variant", "study"]].assign(score=np.abs(d), delta=d)
    for s in ("T", "B"):
        out[out.study == s].to_csv(f"results/lockbox/zs_gcchange_seed0_{s}.tsv", sep="\t", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="*")
    ap.add_argument("--all", action="store_true", help="every experiment with CV checkpoints")
    ap.add_argument("--gc", action="store_true", help="also write the GC-change baseline")
    a = ap.parse_args()
    os.makedirs("results/lockbox", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    v = lockbox_sequences()
    print(f"lockbox: {len(v)} variants ({(v.study == 'T').sum()} T, {(v.study == 'B').sum()} B); device {device}")
    exps = list(a.exps)
    if a.all:
        exps += sorted({re.sub(r"_cv\d_seed\d+\.pt$", "", os.path.basename(p))
                        for p in glob.glob("results/models/single_*_cv[0-4]_seed*.pt")})
    if a.gc:
        gc_change(v)
        print("zs_gcchange: written")
    for exp in dict.fromkeys(exps):
        try:
            arch, seeds = score(exp, v, device)
        except (ValueError, KeyError, FileNotFoundError) as e:
            print(f"{exp}: skipped ({e})")
            continue
        print(f"{exp}: arch {arch}, seeds {seeds or 'none complete'}")


if __name__ == "__main__":
    main()
