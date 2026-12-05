"""
score_lockbox.py -- score the held-out lockbox with CV checkpoints. Needed for Dec 1.

    python code/score_lockbox.py --exp single_T_srch_k7_deep6 --seeds 0 1 2

WHAT IT DOES
For a named experiment it rebuilds PairedCNN with that experiment's architecture, loads
the five outer-fold checkpoints (results/models/<exp>_cv<k>_seed<s>.pt), scores every
fold == -1 variant of BOTH libraries, averages the five fold models, and writes

    results/lockbox/<exp>_seed<s>_<study>.tsv     variant  study  score  delta

THE LOCKBOX RULE, ENFORCED HERE
  * Only data/variants_scoring.tsv is read, and only its sequence columns. It carries NO
    labels at all, so this script CANNOT look at lockbox outcomes even by accident.
  * Output goes to results/lockbox/, never results/cnn/. eval_cv.py globs results/cnn/
    and would silently treat a lockbox file as another CV experiment.
  * Nothing here selects, tunes or early-stops. It is pure inference with frozen weights.
  * The lockbox metrics are computed separately, on the laptop that holds the labels,
    once, on Dec 1.

WHY IT REFUSES THINGS
A lockbox is spent the first time you look at it, so a wrong number here is not a bug you
can fix by re-running. Hence: it refuses a partial fold set rather than quietly averaging
three models; it reads the architecture from results/cnn_cv_results.tsv instead of
trusting a flag; and it checks the rebuilt encoder's parameter count against the
enc_params recorded at training time, so a mismatched --arch_cfg is caught before any
weights load.
"""
from __future__ import annotations
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # cnn.py imports siblings
import torch                                                      # noqa: E402
from cnn import (CENTRE, STUDIES, PairedCNN, encode, make_encoder,  # noqa: E402
                 predict, load_borzoi, fill_missing_borzoi)

N_FOLDS = 5
EXPECTED_LOCKBOX = 6820


def split_exp(name):
    """'single_T_srch_k7_deep6' -> ('single_T', '_srch_k7_deep6')."""
    for base in ("joint_shared", "joint_sep", "single_T", "single_B"):
        if name == base or name.startswith(base + "_"):
            return base, name[len(base):]
    raise SystemExit(f"[stop] cannot parse experiment name {name!r}: it must start with "
                     f"single_T, single_B, joint_shared or joint_sep")


def lookup_arch(exp, results="results/cnn_cv_results.tsv"):
    """Read arch and enc_params for exp from the CV results table (no labels involved)."""
    if not os.path.exists(results):
        return None, None
    r = pd.read_csv(results, sep="\t")
    r = r[r.exp == exp]
    if r.empty:
        return None, None
    arch = r.arch.dropna().unique()
    npar = r.enc_params.dropna().unique()
    if len(arch) > 1 or len(npar) > 1:
        raise SystemExit(f"[stop] {exp} has inconsistent arch/enc_params in {results}: "
                         f"{arch} / {npar}. Refusing to guess.")
    return (arch[0] if len(arch) else None,
            int(npar[0]) if len(npar) else None)


def guess_cfg(tag):
    """Map an experiment tag to its encoder config file, if one exists.

    Two naming conventions are in play and only trying both gets them all:
        _srch_k7_deep6   -> configs/cfg_k7_deep6.json       (search tag, prefix dropped)
        _big_legnet_l    -> configs/cfg_big_legnet_l.json   (item 7b, prefix KEPT)
    So try the whole tag first, then the tag with a leading srch_/big_ removed.
    """
    stem = tag.lstrip("_")
    cands = [stem, re.sub(r"^(?:srch|big)_", "", stem)]
    for c in cands:
        p = f"configs/cfg_{c}.json"
        if c and os.path.exists(p):
            return p
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True,
                    help="full experiment name as it appears in cnn_cv_results.tsv, "
                         "e.g. single_T_srch_k7_deep6")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)),
                    help=f"outer folds to average. Anything other than all {N_FOLDS} needs "
                         f"--allow_partial and is written to a differently named file")
    ap.add_argument("--allow_partial", action="store_true",
                    help="permit averaging fewer than all folds. The output filename then "
                         "carries the fold set, so it can never be mistaken for, or overwrite, "
                         "the canonical all-fold prediction")
    ap.add_argument("--variants", default="data/variants_scoring.tsv")
    ap.add_argument("--models", default="results/models")
    ap.add_argument("--outdir", default="results/lockbox")
    ap.add_argument("--arch", default="", help="override; normally read from the results table")
    ap.add_argument("--arch_cfg", default="", help="override; normally inferred from --exp")
    ap.add_argument("--borzoi", default="results/zs_borzoi/zs_borzoi_embeddings.npz",
                    help="Borzoi embeddings, used only if the checkpoints have a Borzoi input")
    ap.add_argument("--bz_key", default="3", help="must match the training run's --bz_key")
    ap.add_argument("--skip_param_check", action="store_true",
                    help="allow a rebuilt encoder whose size disagrees with enc_params. "
                         "Only for experiments predating that column")
    a = ap.parse_args(argv)

    if os.path.abspath(a.outdir).rstrip("/").endswith("results/cnn"):
        raise SystemExit("[stop] refusing to write lockbox predictions into results/cnn/: "
                         "eval_cv.py would read them as a CV experiment")

    # A partial fold set gives a prediction that is NOT comparable to the CV rows, and must
    # never land on the canonical filename. Require it to be asked for, and name it apart.
    folds = sorted(set(a.folds))
    partial = folds != list(range(N_FOLDS))
    if partial and not a.allow_partial:
        raise SystemExit(
            f"\n[stop] --folds {' '.join(map(str, folds))} is not the full set "
            f"{list(range(N_FOLDS))}.\n       Averaging a subset gives a number that is not "
            f"comparable to the CV rows, and it\n       would overwrite the canonical "
            f"all-fold file. Pass --allow_partial to do it anyway\n       (the output is then "
            f"named <exp>_folds{''.join(map(str, folds))}_seed<s>_<study>.tsv).")
    fold_sfx = f"_folds{''.join(map(str, folds))}" if partial else ""

    base, tag = split_exp(a.exp)
    n_heads = 2 if base == "joint_sep" else 1
    rec_arch, rec_par = lookup_arch(a.exp)
    arch = a.arch or rec_arch or "cnn"
    cfg = a.arch_cfg or guess_cfg(tag)
    print(f"[exp]   {a.exp}  (base {base}, tag {tag!r})")
    print(f"[arch]  {arch}" + (f"  cfg {cfg}" if cfg else "  (no cfg)")
          + (f"   [recorded: {rec_arch}]" if rec_arch else "   [not in results table]"))

    n_par = sum(p.numel() for p in make_encoder(arch, cfg=cfg).parameters())
    if rec_par is not None and n_par != rec_par and not a.skip_param_check:
        raise SystemExit(
            f"\n[stop] rebuilt encoder has {n_par:,} parameters but {a.exp} was trained with "
            f"{rec_par:,}.\n       The architecture does not match the checkpoints. Pass the "
            f"right --arch/--arch_cfg\n       (configs/cfg_*.json), or --skip_param_check if "
            f"you are certain.")
    print(f"[check] encoder params {n_par:,}" +
          (f" == recorded {rec_par:,} OK" if rec_par is not None else " (nothing to compare)"))

    # ---- checkpoints: all or nothing -------------------------------------------------
    want = [(s, k) for s in a.seeds for k in folds]
    missing = [(s, k) for s, k in want
               if not os.path.exists(f"{a.models}/{a.exp}_cv{k}_seed{s}.pt")]
    if missing:
        raise SystemExit(
            f"\n[stop] {len(missing)} of {len(want)} checkpoints are missing, e.g.\n" +
            "\n".join(f"       {a.models}/{a.exp}_cv{k}_seed{s}.pt" for s, k in missing[:5]) +
            f"\n       Averaging over a partial fold set would give a number that is not "
            f"comparable\n       to the CV rows. Wait for the missing runs.")

    # ---- lockbox variants: sequences only --------------------------------------------
    v = pd.read_csv(a.variants, sep="\t", dtype={"chrom": str})
    label_cols = [c for c in v.columns
                  if c in ("label", "active", "skew", "skew_se", "act_ref", "act_alt")]
    assert not label_cols, (f"{a.variants} unexpectedly contains label columns {label_cols}; "
                            f"this script must never read lockbox outcomes")
    lb = v[v.fold < 0].reset_index(drop=True)
    print(f"[data]  {len(lb):,} lockbox variants "
          f"({', '.join(f'{s} {int((lb.study==s).sum()):,}' for s in STUDIES)})"
          + ("" if len(lb) == EXPECTED_LOCKBOX else
             f"   WARNING: expected {EXPECTED_LOCKBOX:,}"))
    if lb.empty:
        raise SystemExit("[stop] no rows with fold == -1")

    # encode per study, with that study's variant offset (T 99, B 75)
    xr = np.zeros((len(lb), 200), dtype=np.int64)
    xa = np.zeros_like(xr)
    for s in lb.study.unique():
        m = (lb.study == s).to_numpy()
        xr[m] = encode(lb.ref_seq[m], CENTRE[s])
        xa[m] = encode(lb.alt_seq[m], CENTRE[s])
    t = dict(xr=torch.tensor(xr), xa=torch.tensor(xa),
             study=torch.tensor(lb.study.map(STUDIES.index).to_numpy()))
    head_of = (lambda s: s) if n_heads == 2 else (lambda s: torch.zeros_like(s))

    # Borzoi-input models (cnn.py --borzoi): detected from the checkpoint; the training
    # standardisation (bz_mu, bz_sd) is stored in each checkpoint
    sd0 = torch.load(f"{a.models}/{a.exp}_cv{folds[0]}_seed{a.seeds[0]}.pt", map_location="cpu")
    bz = dict(bz_dim=sd0["bz_mu"].numel(), bz_proj=sd0["bz_proj.weight"].shape[0],
              no_seq="no_seq_flag" in sd0) if "bz_proj.weight" in sd0 else {}
    if bz:
        t["br"], t["ba"] = load_borzoi(a.borzoi, lb, a.bz_key)
        t["bz_ok"] = ~torch.isnan(t["br"]).any(1)
        print(f"[bz]    Borzoi input {bz}, key {a.bz_key}; "
              f"{int((~t['bz_ok']).sum())} lockbox rows without an embedding get the training mean")

    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs(a.outdir, exist_ok=True)
    idx = np.arange(len(lb))

    for seed in a.seeds:
        per_fold_s, per_fold_d = [], []
        for k in folds:
            ckpt = f"{a.models}/{a.exp}_cv{k}_seed{seed}.pt"
            model = PairedCNN(n_heads, arch=arch, cfg=cfg, **bz).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            if bz:                    # this fold model's own training mean for missing rows
                fill_missing_borzoi(model, t)
            s_, d_ = predict(model, t, idx, head_of, device)
            per_fold_s.append(s_); per_fold_d.append(d_)
            print(f"  [seed {seed} fold {k}] scored {len(idx):,}")
            del model
        S, D = np.stack(per_fold_s), np.stack(per_fold_d)

        # agreement between fold models: a sanity signal, uses no labels
        if len(folds) > 1:
            cd = np.corrcoef(D)[np.triu_indices(len(folds), 1)]
            print(f"  [seed {seed}] mean pairwise fold-model correlation of delta "
                  f"{cd.mean():.3f} (min {cd.min():.3f})")

        for s in STUDIES:
            m = (lb.study == s).to_numpy()
            if not m.any():
                continue
            out = f"{a.outdir}/{a.exp}{fold_sfx}_seed{seed}_{s}.tsv"
            pd.DataFrame({"variant": lb.variant[m].values, "study": s,
                          "score": S[:, m].mean(0), "delta": D[:, m].mean(0)}
                         ).to_csv(out, sep="\t", index=False)
            print(f"  wrote {out}  ({int(m.sum()):,} rows)")

    print(f"\n[done] {a.exp}: averaged {len(folds)} fold models per seed. "
          f"Metrics are computed separately, on the machine that holds the labels.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
