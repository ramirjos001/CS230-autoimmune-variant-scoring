"""Item 9b: MPRALegNet zero-shot variant scoring (docs/cluster_bundle_README.md, Item 9b).

Run from the authors' repo dir (github.com/autosome-ru/human_legnet @ a20dbc7) so their
utils / training_config / model modules are used as-is (A0 G1 C2 T3 encoding, their LegNet):

  cd human_legnet && python /path/zs_mpralegnet.py WINDOWS DUMP_DIR OUT_DIR [--max_models N] [--cells K562,...]

WINDOWS: TSV study, variant, ref_seq231, alt_seq231 (231-bp hg38 window, variant at index 115,
built on the laptop from data/variants_scoring.tsv + hg38.2bit; ref base checked there).
Recipe (authors' asb_predict.py with --max_shift 0): per model, score ref and alt, forward and
reverse complement; per allele average fwd/rev, then average over all models of the cell line;
delta = alt - ref. Inference in fp16 autocast like the authors' precision='16-mixed'.
Writes OUT_DIR/zs_mpralegnet_genomic.tsv.gz, zs_mpralegnet_tracks.tsv, zs_mpralegnet_models.tsv,
and per-model deltas zs_mpralegnet_permodel_<cell>.npy (models x variants) for checks.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
from training_config import TrainingConfig  # noqa: E402
from utils import encode_seq, reverse_complement  # noqa: E402

AGG = "231bp_fwdrev_mean_90models"
CELLS = ["K562", "HepG2", "WTC11"]


def encode_all(seqs):
    return torch.stack([encode_seq(s) for s in seqs])          # N x 4 x 231


@torch.no_grad()
def predict(model, X, bs=4096):
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(xb).float().cpu())
    return torch.cat(out).numpy()


def load(path, cfg):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k[len("model."):]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}
    m = cfg.get_model()
    m.load_state_dict(sd)                                       # strict: every key must match
    return m.cuda().eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("windows"); ap.add_argument("dump"); ap.add_argument("out")
    ap.add_argument("--max_models", type=int, default=0)
    ap.add_argument("--cells", default=",".join(CELLS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_float32_matmul_precision("medium")

    w = pd.read_csv(a.windows, sep="\t")
    assert (w.ref_seq231.str.len() == 231).all() and (w.alt_seq231.str.len() == 231).all()
    diff = [sum(x != y for x, y in zip(r, s)) for r, s in zip(w.ref_seq231, w.alt_seq231)]
    assert set(diff) == {1} and all(r[115] != s[115] for r, s in zip(w.ref_seq231, w.alt_seq231))
    t0 = time.time()
    X = {"ref_fwd": encode_all(w.ref_seq231), "alt_fwd": encode_all(w.alt_seq231),
         "ref_rev": encode_all(w.ref_seq231.map(reverse_complement)),
         "alt_rev": encode_all(w.alt_seq231.map(reverse_complement))}
    X = {k: v.pin_memory() for k, v in X.items()}
    print(f"encoded {len(w)} variants x 4 in {time.time() - t0:.0f}s", flush=True)

    rows, mrows = [], []
    for cell in a.cells.split(","):
        mdir = os.path.join(a.dump, "models", cell, "md_shift_reverse_noavg_noch")
        cfgp = os.path.join(mdir, "config.json")
        if not os.path.exists(cfgp):
            cfgp = glob.glob(os.path.join(a.dump, "**", cell, "**", "config.json"), recursive=True)[0]
        cfg = TrainingConfig.from_json(cfgp)
        assert not cfg.use_reverse_channel
        paths = sorted(glob.glob(os.path.join(mdir, "*.ckpt")))
        if a.max_models:
            paths = paths[:a.max_models]
        print(f"{cell}: {len(paths)} checkpoints, config {cfgp}", flush=True)
        ref_sum = np.zeros(len(w)); alt_sum = np.zeros(len(w)); per = []
        for i, p in enumerate(paths):
            m = load(p, cfg)
            pr = {k: predict(m, v) for k, v in X.items()}
            assert all(v.shape == (len(w),) for v in pr.values()), {k: v.shape for k, v in pr.items()}
            r = (pr["ref_fwd"] + pr["ref_rev"]) / 2; s = (pr["alt_fwd"] + pr["alt_rev"]) / 2
            ref_sum += r; alt_sum += s; per.append((s - r).astype(np.float32))
            mrows.append(dict(cell=cell, checkpoint=os.path.basename(p), mean_ref=r.mean(),
                              fwd_rev_corr=np.corrcoef(pr["ref_fwd"], pr["ref_rev"])[0, 1]))
            if i % 10 == 0 or i == len(paths) - 1:
                print(f"  {cell} model {i + 1}/{len(paths)}  {time.time() - t0:.0f}s", flush=True)
            del m; torch.cuda.empty_cache()
        n = len(paths)
        np.save(os.path.join(a.out, f"zs_mpralegnet_permodel_{cell}.npy"), np.stack(per))
        agg = AGG if n == 90 else f"231bp_fwdrev_mean_{n}models"
        rows.append(pd.DataFrame(dict(study=w.study, variant=w.variant, track_id=f"MPRALegNet_{cell}",
                                      ref_score=ref_sum / n, alt_score=alt_sum / n,
                                      delta=(alt_sum - ref_sum) / n, aggregation=agg)))
    pd.concat(rows).to_csv(os.path.join(a.out, "zs_mpralegnet_genomic.tsv.gz"), sep="\t", index=False)
    pd.DataFrame(mrows).to_csv(os.path.join(a.out, "zs_mpralegnet_models.tsv"), sep="\t", index=False)
    pd.DataFrame(dict(track_id=[f"MPRALegNet_{c}" for c in a.cells.split(",")], assay="lentiMPRA",
                      cell_type=a.cells.split(","), condition="", strand="both",
                      description="MPRALegNet (Agarwal 2025), Zenodo 10558183 final_dump, "
                                  "md_shift_reverse_noavg_noch; zero-shot, genomic 231bp window")
                 ).to_csv(os.path.join(a.out, "zs_mpralegnet_tracks.tsv"), sep="\t", index=False)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
