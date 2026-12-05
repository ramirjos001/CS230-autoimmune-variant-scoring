"""Complete manifest of every saved model checkpoint, with the exact command that made it (added 2026-12-02).

  .venv/bin/python -W ignore code/make_weights_manifest.py            # writes the two manifests below
  .venv/bin/python -W ignore code/make_weights_manifest.py --check    # also reloads every checkpoint

Writes
  results/models/MANIFEST_all.tsv       one row per results/models/*.pt (all CV fold x seed models)
  results/pretrain/MANIFEST_pretrain.tsv one row per pretrained encoder in results/pretrain/
The older results/models/MANIFEST_cv.tsv (240 lenti/scratch rows, 2026-11-23) is kept unchanged.

`command` is a per-checkpoint command that reproduces that checkpoint: cnn.py re-seeds
(torch + numpy) at the start of every (fold, seed), so `--cv k --seeds s` trains exactly what the
original multi-fold / multi-seed launch trained for that (k, s), up to GPU/MPS nondeterminism
(from-scratch MPS runs are not bit-reproducible). `launched_by` names the script that actually
ran it (copies of the AWS scripts are in results/aws_scripts/). Paths are relative to the project
root. On AWS the interpreter was /opt/pytorch/bin/python3 and the config path
results/search/cfg_k7_deep6.json (byte-identical to configs/cfg_k7_deep6.json).
Fails loudly if a checkpoint matches no recipe, so a new tag must be added here first.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

import pandas as pd

PY = ".venv/bin/python -W ignore code/cnn.py"
ENC = "results/pretrain/encoder_lentimpra_cvsafe_{}.pt"
K7 = ("--arch cnnx --arch_cfg configs/cfg_k7_deep6.json "
      "--init results/pretrain/encoder_lentimpra_cvsafe_srch_k7_deep6.pt")
BZ = "--borzoi results/zs_borzoi/zs_borzoi_embeddings.npz --bz_key 3 --bz_proj 32"
CBP = "--borzoi results/zs_chrombpnet/zs_chrombpnet_embeddings.npz --bz_key C --bz_proj 32"
CBPLC = "--borzoi results/zs_chrombpnet/zs_chrombpnet_logcounts.npz --bz_key L --bz_proj 32"
LAM = {"em03": "--lam 1 1 0.3", "em3": "--lam 1 1 3", "noskew": "--lam 0 1 1",
       "actonly": "--lam 0 1 0 --es rho"}
SRCH = json.load(open("results/search/configs.json"))
LAPTOP, AWS = "laptop (Apple M-series, MPS)", "AWS g5.2xlarge (A10G, CUDA)"


def recipe(tag, study, seed):
    """-> (family, flags, platform, launched_by) for a CV checkpoint tag."""
    other = "B" if study == "T" else "T"
    m = re.fullmatch(r"_(scratch|lenti)_(cnn|attnpool|lstm|transformer)", tag)
    if m:
        kind, a = m.groups()
        fl = f"--arch {a}" + (f" --init {ENC.format(a)}" if kind == "lenti" else "")
        return (f"encoder comparison ({kind})", fl, LAPTOP,
                "code/run_cv_arch.sh" if kind == "scratch" else "code/run_cv_lenti.sh")
    m = re.fullmatch(r"_(X|LX)_cnn", tag)
    if m:
        src = "scratch" if m.group(1) == "X" else "lenti"
        return ("cross-library transfer", f"--arch cnn --init_cv results/models/single_{other}_{src}_cnn"
                "_cv{fold}_seed{seed}.pt", LAPTOP, "results/search/jobs_v2.txt")
    m = re.fullmatch(r"_srch_(\w+)", tag)
    if m:
        c = SRCH[m.group(1)]
        enc = (f"results/pretrain/encoder_lentimpra_cvsafe_srch_{m.group(1)}.pt" if c["pretrain"]
               else ENC.format("cnn"))
        fl = f"--arch {c['arch']} --arch_cfg configs/cfg_{m.group(1)}.json --init {enc} {c.get('extra', '')}"
        return ("architecture search (item 7)", fl.strip(), LAPTOP,
                "code/run_v2_search.sh (seed 0) / code/run_v2_stage2.sh (seeds 1-2)")
    atac = {"_atac_k7": ("configs/best_cnn.json", "encoder_atac_cvsafe_srch_k7_deep6.pt", LAPTOP,
                         "HANDOFF 10.z6 (laptop)"),
            "_atac_then_lenti_k7": ("configs/best_cnn.json", "encoder_atac_then_lenti_k7_deep6.pt", AWS,
                                    "results/aws_scripts/run_q2.sh"),
            "_atac_then_lenti_k7_gelu": ("configs/cfg_k7_deep6_gelu.json",
                                         "encoder_atac_then_lenti_k7_gelu.pt", AWS,
                                         "results/aws_scripts/run_atac_gelu.sh"),
            "_atac_then_lenti_k7_linemb": ("configs/cfg_k7_deep6_linemb.json",
                                           "encoder_atac_then_lenti_k7_linemb.pt", AWS,
                                           "results/aws_scripts/run_atac_linemb.sh")}
    if tag in atac:
        cfg, enc, plat, by = atac[tag]
        return ("ATAC pretraining (item 8)", f"--arch cnnx --arch_cfg {cfg} --init results/pretrain/{enc}",
                plat, by)
    if tag in ("_k7_gelu", "_k7_linemb"):
        v = tag[4:]
        fl = f"--arch cnnx --arch_cfg configs/cfg_k7_deep6_{v}.json --init {ENC.format('k7_' + v)}"
        return ("embedding activation (dead-unit fix)", fl, LAPTOP if seed == 0 else AWS,
                f"results/pretrain/encoder_lentimpra_cvsafe_k7_{v}.cmd (seed 0) / "
                f"results/aws_scripts/run_q{1 if v == 'gelu' else 3}.sh (seeds 1-2)")
    bz = {"_k7_borzoi": f"{K7} {BZ}", "_k7_bzperm": f"{K7} {BZ} --bz_permute 0", "_k7_aws": K7}
    if tag in bz:
        return ("Borzoi embedding input", bz[tag], AWS, "results/aws_scripts/run_bz.sh")
    m = re.fullmatch(r"_k7bz_(em03|em3|noskew|actonly|bzonly)", tag)
    if m:
        x = "--no_seq" if m.group(1) == "bzonly" else LAM[m.group(1)]
        return ("loss/architecture ablation, with Borzoi", f"{K7} {BZ} {x}", AWS,
                "results/aws_scripts/jobs_abl.txt")
    m = re.fullmatch(r"_k7_(em03|em3|noskew|actonly)", tag)
    if m:
        return ("loss ablation, without Borzoi", f"{K7} {LAM[m.group(1)]}", AWS,
                "results/aws_scripts/jobs_abl2.txt (run_abl2.sh)")
    cb = {"_k7_cbp": f"{K7} {CBP}", "_k7_cbpperm": f"{K7} {CBP} --bz_permute 0",
          "_k7_cbplc": f"{K7} {CBPLC}", "_k7_cbplcperm": f"{K7} {CBPLC} --bz_permute 0"}
    if tag in cb:
        return ("ChromBPNet input", cb[tag], AWS,
                f"results/aws_scripts/run_{'cbplc' if 'lc' in tag else 'cbp'}.sh")
    raise SystemExit(f"no recipe for tag {tag!r}: add it to make_weights_manifest.py")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="reload each checkpoint (weights_only) and count params")
    a = ap.parse_args()
    if a.check:
        import torch
    rows = []
    for f in sorted(glob.glob("results/models/*.pt")):
        m = re.fullmatch(r"results/models/single_([TB])(\w*?)_cv(\d)_seed(\d)\.pt", f)
        assert m, f"unexpected checkpoint name {f}"
        study, tag, fold, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        fam, fl, plat, by = recipe(tag, study, seed)
        cmd = f"{PY} --exp single_{study} --cv {fold} --seeds {seed} {fl} --tag {tag}"
        r = dict(file=f, exp=f"single_{study}{tag}", tag=tag, train_study=study, fold=fold, seed=seed,
                 family=fam, platform=plat, launched_by=by, command=cmd,
                 bytes=os.path.getsize(f), sha256=sha(f))
        if a.check:
            sd = torch.load(f, map_location="cpu", weights_only=True)
            r["n_tensors"] = len(sd)
            r["n_params"] = int(sum(v.numel() for k, v in sd.items()
                                    if v.is_floating_point() and "running_" not in k and k not in ("bz_mu", "bz_sd")))
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv("results/models/MANIFEST_all.tsv", sep="\t", index=False)
    cv = pd.read_csv("results/cnn_cv_results.tsv", sep="\t")
    keys = set(zip(cv.exp, cv.fold, cv.seed))
    have = set(zip(d.exp, d.fold, d.seed))
    print(f"{len(d)} checkpoints, {d.exp.nunique()} exps; result rows without a checkpoint: "
          f"{len({k for k in keys if k[1] >= 0} - have)}; checkpoints without a result row: {len(have - keys)}")
    print(d.groupby(["family", "platform"]).size().to_string())

    P = []
    for f in sorted(glob.glob("results/pretrain/*.pt")):
        b = os.path.basename(f)[:-3]
        cmdf = f"results/pretrain/{b}.cmd"
        hist = f"results/pretrain/{b}_history.tsv"
        P.append(dict(file=f, bytes=os.path.getsize(f), sha256=sha(f),
                      cmd_file=cmdf if os.path.exists(cmdf) else "",
                      history=hist if os.path.exists(hist) else "",
                      note="DO NOT USE (collapsed run, HANDOFF 10.z6)" if b.startswith("BAD_")
                      else ("DO NOT USE (stopped after 1 epoch)" if "PARTIAL" in b or "FAILED" in b else "")))
    pd.DataFrame(P).to_csv("results/pretrain/MANIFEST_pretrain.tsv", sep="\t", index=False)
    print(f"{len(P)} pretrained encoders -> results/pretrain/MANIFEST_pretrain.tsv")


if __name__ == "__main__":
    sys.exit(main())
