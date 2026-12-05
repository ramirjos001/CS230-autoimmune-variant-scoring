"""ChromBPNet zero-shot variant scores + embeddings (added 2026-12-01; see HANDOFF §10.z8).

  python code/zs_chrombpnet.py VARIANTS HG38_2BIT OUT_DIR [--limit N] [--chunk 2000] [--bs 128]
  python code/zs_chrombpnet.py VARIANTS HG38_2BIT OUT_DIR --merge

WHY: the Calderon ATAC pretraining used one read count per ~500-bp peak (no base resolution),
so a single-base change barely moves its target. ChromBPNet models are trained on ATAC at
base resolution (per-base Tn5 profile + total counts, 2,114-bp input, Tn5 bias factored out),
and are an allowed teacher (plan v2). Two cell types, bias-free ("accessibility") branch only:
  gm12878  ENCODE ENCSR389HIH (GM12878 ATAC ENCSR637XSC, ChromBPNet manuscript), 5 folds,
           models/gm12878/fold_<k>/model.chrombpnet_nobias.fold_<k>.ENCSR637XSC.h5
           (loaded with bpnetlite BPNet.from_chrombpnet; h5 = plain data)
  cd4      Zenodo 19898941 (stimulated CD4+ T ATAC, ImmVar; CC-BY-4.0), 9 folds,
           models/cd4/f<k>.accessibility.torch (bpnet-lite pickles). Loaded with
           torch.load(weights_only=True) and an explicit allowlist of the classes the pickle
           references (checked with pickletools first), so no arbitrary code runs.

Input: 2,114 bp of hg38 centred on the variant (variant at index 1057; off-chromosome = N =
all-zero), ref and alt, forward strand. Per cell type:
  logfc  = mean over fold models of [logcount(alt) - logcount(ref)]   (signed; the zero-shot score)
  jsd    = mean over fold models of JSD(softmax profile ref, alt)     (unsigned shape change)
  emb    = trunk output (512 ch, after the 8 dilated residual layers) of the FIRST fold model,
           mean over 3 bp (1056-1058) and over 33 bp (1041-1073) around the variant. The trunk
           receptive field is 1,041 bp, so the centre is unaffected by edge padding.
Embeddings of the two cell types are concatenated: key "C" (3 bp) and "C33" (33 bp), 1,024-d.
Chunks are saved as OUT_DIR/chunk_<i>.npz and skipped if present (resumable). --merge writes
zs_chrombpnet_genomic.tsv.gz (long format for import_external_scores.py), zs_chrombpnet_tracks.tsv,
zs_chrombpnet_embeddings.npz and zs_chrombpnet_failed.tsv. No labels are read.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twobit import TwoBit  # noqa: E402

SEQ_LEN, HALF = 2114, 1057
E3, E33 = slice(HALF - 1, HALF + 2), slice(HALF - 16, HALF + 17)
CELLS = ("gm12878", "cd4")


def onehot(seqs):
    a = np.frombuffer("".join(seqs).encode(), np.uint8).reshape(len(seqs), -1)
    return np.stack([a == ord(b) for b in "ACGT"], 1).astype(np.float32)


def window(g, chrom, pos0):
    size = g._header(chrom)[0]
    s, e = pos0 - HALF, pos0 + HALF
    seq = g.fetch(chrom, max(s, 0), min(e, size)).upper()
    return "N" * max(0, -s) + seq + "N" * max(0, e - size)


def load_models(mdir, device):
    import torch
    from bpnetlite.bpnet import BPNet
    from bpnetlite.logging import Logger
    torch.serialization.add_safe_globals([BPNet, Logger, set, torch.nn.ReLU, torch.nn.ModuleList,
                                          torch.nn.Conv1d, torch.nn.Linear])
    gm = sorted(glob.glob(f"{mdir}/gm12878/fold_*/model.chrombpnet_nobias.fold_*.h5"))
    cd = sorted(glob.glob(f"{mdir}/cd4/f*.accessibility.torch"))
    assert len(gm) == 5 and len(cd) == 9, (len(gm), len(cd))
    M = {"gm12878": [BPNet.from_chrombpnet(f) for f in gm],
         "cd4": [torch.load(f, weights_only=True) for f in cd]}
    for k in M:
        M[k] = [m.to(device).eval() for m in M[k]]
    return M, {"gm12878": gm, "cd4": cd}


def trunk(m, x):
    h = m.irelu(m.iconv(x))
    for i in range(m.n_layers):
        h = h + m.rrelus[i](m.rconvs[i](h))
    return h


def run(a):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False      # small allelic differences: keep fp32
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v = pd.read_csv(a.variants, sep="\t")
    if a.limit:
        v = v.iloc[:a.limit]
    g = TwoBit(a.genome)
    M, files = load_models(a.models, dev)
    print(f"{len(v)} variants; models {[(k, len(x)) for k, x in M.items()]}; device {dev}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    t0, done = time.time(), 0
    for c, lo in enumerate(range(0, len(v), a.chunk)):
        path = os.path.join(a.out, f"chunk_{c:04d}.npz")
        if os.path.exists(path):
            continue
        sub = v.iloc[lo:lo + a.chunk]
        R, A = [], []
        for r in sub.itertuples():
            ref = window(g, r.chrom, int(r.pos_hg38) - 1)
            assert len(ref) == SEQ_LEN and ref[HALF] == r.ref.upper(), (r.variant, ref[HALF])
            R.append(ref); A.append(ref[:HALF] + r.alt.upper() + ref[HALF + 1:])
        out = {k: [] for k in ("lc_ref_gm12878", "lc_alt_gm12878", "lc_ref_cd4", "lc_alt_cd4",
                               "jsd_gm12878", "jsd_cd4", "refC", "altC", "refC33", "altC33")}
        for i in range(0, len(sub), a.bs):
            xr = torch.from_numpy(onehot(R[i:i + a.bs])).to(dev)
            xa = torch.from_numpy(onehot(A[i:i + a.bs])).to(dev)
            embs = {"refC": [], "altC": [], "refC33": [], "altC33": []}
            with torch.no_grad():
                for cell in CELLS:
                    lr, la, js = [], [], []
                    for j, m in enumerate(M[cell]):
                        pr, cr = m(xr); pa, ca = m(xa)
                        lr.append(cr[:, 0]); la.append(ca[:, 0])
                        p = torch.softmax(pr[:, 0], -1); q = torch.softmax(pa[:, 0], -1)
                        mm = (p + q) / 2
                        js.append(0.5 * ((p * (p / mm).clamp_min(1e-12).log()).sum(-1) +
                                         (q * (q / mm).clamp_min(1e-12).log()).sum(-1)))
                        if j == 0:
                            hr, ha = trunk(m, xr), trunk(m, xa)
                            embs["refC"].append(hr[:, :, E3].mean(-1)); embs["altC"].append(ha[:, :, E3].mean(-1))
                            embs["refC33"].append(hr[:, :, E33].mean(-1)); embs["altC33"].append(ha[:, :, E33].mean(-1))
                    out[f"lc_ref_{cell}"].append(torch.stack(lr).mean(0).cpu().numpy())
                    out[f"lc_alt_{cell}"].append(torch.stack(la).mean(0).cpu().numpy())
                    out[f"jsd_{cell}"].append(torch.stack(js).mean(0).cpu().numpy())
            for k in embs:
                out[k].append(torch.cat(embs[k], 1).cpu().numpy().astype(np.float16))
            done += xr.shape[0]
        np.savez(path, study=sub.study.to_numpy(), variant=sub.variant.to_numpy(),
                 **{k: np.concatenate(x) for k, x in out.items()})
        el = time.time() - t0
        print(f"  chunk {c}: {done} variants  {el:.0f}s  {done / el:.1f} var/s", flush=True)
    print(f"done {done} variants in {time.time() - t0:.0f}s; model files: {files}", flush=True)


def merge(a):
    P = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(a.out, "chunk_*.npz")))]
    cat = lambda k: np.concatenate([p[k] for p in P])
    st, var = cat("study"), cat("variant")
    parts = []
    for cell in CELLS:
        r, al = cat(f"lc_ref_{cell}"), cat(f"lc_alt_{cell}")
        parts.append(pd.DataFrame(dict(study=st, variant=var, track_id=f"cbp_{cell}_logfc",
                                       ref_score=r, alt_score=al, delta=al - r,
                                       aggregation="mean over folds of logcount(alt)-logcount(ref), bias-free model")))
    pd.concat(parts).to_csv(os.path.join(a.out, "zs_chrombpnet_genomic.tsv.gz"), sep="\t", index=False)
    pd.DataFrame(dict(track_id=["cbp_gm12878_logfc", "cbp_cd4_logfc"], assay="ATAC",
                      cell_type=["GM12878", "CD4-positive T cell, stimulated"], condition="",
                      strand=".", description=["ChromBPNet ENCSR389HIH (5 folds)",
                                               "ChromBPNet Zenodo 19898941 (9 folds)"])
                 ).to_csv(os.path.join(a.out, "zs_chrombpnet_tracks.tsv"), sep="\t", index=False)
    np.savez(os.path.join(a.out, "zs_chrombpnet_embeddings.npz"), study=st, variant=var,
             refC=cat("refC"), altC=cat("altC"), refC33=cat("refC33"), altC33=cat("altC33"),
             jsd_gm12878=cat("jsd_gm12878"), jsd_cd4=cat("jsd_cd4"))
    v = pd.read_csv(a.variants, sep="\t")
    got = set(zip(st, var))
    miss = v[[(s, x) not in got for s, x in zip(v.study, v.variant)]]
    miss[["study", "variant"]].assign(reason="not scored").to_csv(
        os.path.join(a.out, "zs_chrombpnet_failed.tsv"), sep="\t", index=False)
    print(f"merged {len(st)} variants; {len(miss)} not scored")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("variants", "genome", "out"):
        ap.add_argument(x)
    ap.add_argument("--models", default=os.path.expanduser("~/chrombpnet/models"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    merge(a) if a.merge else run(a)
