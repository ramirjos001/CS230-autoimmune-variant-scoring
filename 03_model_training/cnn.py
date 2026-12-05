r"""Paired-sequence model for allelic regulatory effects (use cases T and B).

Milestone split (rows upserted into results/cnn_results.tsv, keyed on exp+tag):
  python -W ignore code/cnn.py --exp single_T --seeds 0 1 2 --tag _new
  --exp joint_shared: both studies, one shared head; --exp joint_sep: separate T and B heads
Outer CV (data/processed/cv_folds.tsv; rows upserted into results/cnn_cv_results.tsv on exp, fold, seed):
  python -W ignore code/cnn.py --exp single_T --cv 0 1 2 3 4 --seeds 0 1 2 --arch lstm \
      --init results/pretrain/encoder_lentimpra_cvsafe_lstm.pt --tag _lenti_lstm
  --tag is required, --extra is refused, the outside B set is not scored, and only
  encoder_lentimpra_cvsafe_<arch>.pt is a CV-safe --init. Test = fold k, early-stopping val =
  fold (k+1) % 5; the lockbox (fold -1) is never used. Both studies' fold-k variants are scored.

Model: encoder g (--arch cnn | attnpool | lstm | transformer; emb 128), per-cell-type heads.
  activity a_c(x) = h_c(g(x));  delta = a_c(alt) - a_c(ref)          (antisymmetric in alleles)
  emVar logit_c = MLP_c([|g(alt)-g(ref)|, (g(alt)+g(ref))/2, |delta|, (a_c(alt)+a_c(ref))/2])
Loss: lambda1 * weighted MSE(delta, skew) on active variants
    + lambda2 * MSE(activity, per-oligo log2FC) on both alleles
    + lambda3 * class-weighted BCE(logit, emVar).
Stage 1 = activity loss only (early stop on val Pearson); stage 2 = full loss (early stop on val
emVar AP). Outputs are in per-study standardised units (train mean/SD, not saved). RC
augmentation and RC test-time averaging only with --rc 1 (off by default).

Loss variants (all OFF by default, so existing runs reproduce exactly):
  --soft_active 1        skew term sees every variant with a measured skew, inverse-variance
                         weighted, instead of only active ones. Only T gains rows: B has NaN
                         skew when inactive, so it is unchanged.
  --skew_loss huber      Huber instead of squared error on the skew residual. Scaled to equal
                         r**2 inside the quadratic region, so lambda1 keeps its meaning.
  --bce_norm weight      divide the BCE by the weights actually applied instead of by the
                         number of labelled rows. The default ("mask") lets the positive
                         class weight inflate term 3, by a different factor for T and B.
  --es rho               early-stop stage 2 on val skew rho instead of val emVar AP. NOTE:
                         the resulting val score is optimistic as a SELECTION number (it
                         early-stops on the metric it reports); the test metric is unaffected.
None of these touch metrics.py or the saved prediction files, so results stay comparable to
every earlier run: skew_rho is a rank correlation computed after the fact from delta.

Borzoi embedding input (added 2026-12-01; OFF unless --borzoi is given):
  --borzoi results/zs_borzoi/zs_borzoi_embeddings.npz [--bz_key 3] [--bz_proj 32]
  Each allele's frozen Borzoi embedding (1,920-d final_joined_convs output at the variant,
  genomic mode, mean of the 3 central 32-bp bins = ref3/alt3) is standardised per dimension
  with the training rows' mean/sd (stored as model buffers, so lockbox scoring needs no
  stats), linearly projected to --bz_proj dims (no dropout: separate ref/alt dropout masks
  would swamp the small allelic signal) and concatenated to that allele's CNN embedding:
      z(x) = [g(x), P((b(x) - mu) / sd)]
  so activity, delta = a(alt) - a(ref) (still antisymmetric) and the emVar head all see it.
  Variants without an embedding (no hg38 ref match) get mu, i.e. a zero projected input.
  Without --borzoi the model, its parameters and the RNG stream are exactly the original.
  Ablation: --no_seq drops the one-hot CNN branch, so z(x) = P((b(x) - mu) / sd) only.
  Control: --bz_permute <seed> shuffles the embedding rows across variants within each study
  (ref and alt of a variant stay together), so the input keeps its distribution but no longer
  belongs to the variant. A gain that survives this is not variant-specific Borzoi information.

Outputs (name = <exp><tag>; cv = _cv<k> under --cv):
  results/cnn/<name>[cv]_seed<s>_{T,B}.tsv   variant, study, score (emVar logit), delta
  results/cnn/<name>_seed<s>_ext.tsv         outside B set (milestone mode, --extra 0)
  results/models/<name>[cv]_seed<s>.pt       full state_dict; reload with
      PairedCNN(2 if exp == 'joint_sep' else 1, emb=128, arch=<arch>).load_state_dict(...), then .eval()
Rerunning an existing exp+tag overwrites all of these; MPS from-scratch runs do not reproduce.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from metrics import allelic_metrics, evaluate

L = 200            # model input length; variant placed at index 99
USE_RC = False     # MPRA reporters are orientation-specific; set with --rc
CENTRE = {"T": 99, "B": 75}
STUDIES = ["T", "B"]
BASE = {c: i for i, c in enumerate("ACGT")}


# ---------------------------------------------------------------- data
def encode(seqs, centre):
    """Integer-encode and align so the variant sits at index 99; 4 = padding."""
    out = np.full((len(seqs), L), 4, dtype=np.int64)
    left = 99 - centre
    for i, s in enumerate(seqs):
        idx = [BASE.get(c, 4) for c in s]
        out[i, left:left + len(idx)] = idx[: L - left]
    return out


def revcomp(x):
    """Reverse complement integer-encoded batch (padding stays padding)."""
    rc = torch.where(x < 4, 3 - x, x)
    return rc.flip(-1)


def onehot(x):
    return F.one_hot(x, 5)[..., :4].permute(0, 2, 1).float()


def cv_split(df, k, path="data/processed/cv_folds.tsv"):
    """Outer CV fold k (code/make_cv_folds.py): test = fold k, early-stopping val =
    fold (k+1) % 5, train = the other folds, lockbox (milestone test split) = 'lockbox'."""
    f = pd.read_csv(path, sep="\t").set_index(["study", "variant"]).fold
    fold = f.reindex(pd.MultiIndex.from_arrays([df.study, df.variant])).to_numpy()
    assert not np.isnan(fold).any(), "variants missing from cv_folds.tsv"
    n = int(f.max()) + 1
    return np.select([fold < 0, fold == k, fold == (k + 1) % n], ["lockbox", "test", "val"], "train")


def load(studies, extra=False, extra_only=None, cv_fold=None, soft_active=False,
         borzoi="", bz_key="3", bz_permute=None):
    """Load the core T/B studies; with extra=True also add the LCL training rows
    (data/processed/extra_lcl.tsv), which feed the B-cell head and only the skew loss.
    With cv_fold=k the milestone split is replaced by outer CV fold k (see cv_split).
    soft_active=True drops the active-only gate on the skew loss (see skew_mask below)."""
    df = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str})
    df = df[df.study.isin(studies)].reset_index(drop=True)
    if cv_fold is not None:
        df["split"] = cv_split(df, cv_fold)
    extra_studies = []
    if extra:
        ex = pd.read_csv("data/processed/extra_lcl.tsv", sep="\t", dtype={"chrom": str})
        if extra_only:                       # keep only the named extra studies
            ex = ex[ex.study.isin(extra_only)]
        extra_studies = sorted(ex.study.unique())
        df = pd.concat([df, ex[df.columns]], ignore_index=True)
    all_studies = list(studies) + extra_studies
    xr = np.zeros((len(df), L), dtype=np.int64)
    xa = np.zeros_like(xr)
    for st in all_studies:
        m = (df.study == st).to_numpy()
        xr[m] = encode(df.ref_seq[m], CENTRE.get(st, 75))
        xa[m] = encode(df.alt_seq[m], CENTRE.get(st, 75))

    # per-study scaling from training rows: activity standardized, skew divided by the
    # same sd so that (alt - ref) activity and skew share units
    act_r = df.act_ref.to_numpy(float).copy()
    act_a = df.act_alt.to_numpy(float).copy()
    skew = df["skew"].to_numpy(float).copy()
    se = df.skew_se.to_numpy(float).copy()
    for st in studies:
        m = (df.study == st).to_numpy()
        tr = m & (df.split == "train").to_numpy()
        mu = np.nanmean(np.r_[act_r[tr], act_a[tr]])
        sd = np.nanstd(np.r_[act_r[tr], act_a[tr]])
        act_r[m] = (act_r[m] - mu) / sd
        act_a[m] = (act_a[m] - mu) / sd
        skew[m] /= sd
        se[m] /= sd
    if extra_studies:
        # extra studies have no activity; rescale their skew to the spread of the
        # B-cell training skew (active variants) so the B head sees one scale
        b_tr = ((df.study == "B") & (df.split == "train") & (df.active == 1)).to_numpy()
        b_sd = np.nanstd(skew[b_tr])
        for st in extra_studies:
            m = (df.study == st).to_numpy()
            f = b_sd / np.nanstd(skew[m])
            skew[m] *= f
            se[m] *= f
    # Default: only ACTIVE variants carry skew loss. That gate is harsh for T, where a skew
    # was measured for every row (14,088) but only ~9% are called active, so ~90% of the T
    # rows never reach term 1. With soft_active the gate is dropped and every row with a
    # measured skew contributes, downweighted by its own inverse variance -- inactive
    # variants have noisier skew, so the data does the discounting instead of a 0/1 cut.
    # B is unaffected either way: its skew is NaN whenever the variant is inactive.
    skew_mask = ~np.isnan(skew) & ~np.isnan(se)
    if not soft_active:
        skew_mask &= (df.active.to_numpy() == 1)

    # capped inverse-variance weights: omega = 1 / max(se^2, s_min^2), s_min = 25th pct
    w = np.zeros(len(df))
    for st in all_studies:
        m = (df.study == st).to_numpy() & skew_mask
        tr = m & (df.split == "train").to_numpy()
        smin2 = np.percentile(se[tr] ** 2, 25)
        w[m] = 1.0 / np.maximum(se[m] ** 2, smin2)
        w[m] /= w[tr].mean()

    t = dict(
        xr=torch.tensor(xr), xa=torch.tensor(xa),
        act_r=torch.tensor(np.nan_to_num(act_r), dtype=torch.float32),
        act_a=torch.tensor(np.nan_to_num(act_a), dtype=torch.float32),
        act_mask=torch.tensor(~np.isnan(act_r) & ~np.isnan(act_a)),
        skew=torch.tensor(np.nan_to_num(skew), dtype=torch.float32),
        skew_w=torch.tensor(np.where(skew_mask, w, 0.0), dtype=torch.float32),
        y=torch.tensor(np.nan_to_num(df.label.to_numpy(float)), dtype=torch.float32),
        y_mask=torch.tensor(~np.isnan(df.label.to_numpy(float))),
        # head index = cell type; LCL rows are B-cell lineage and use the B head
        study=torch.tensor(df.study.map(lambda s: STUDIES.index(s) if s in STUDIES
                                        else STUDIES.index("B")).to_numpy()),
    )
    if borzoi:
        t["br"], t["ba"] = load_borzoi(borzoi, df, bz_key)
        if bz_permute is not None:      # control: embeddings no longer match their variant
            rng = np.random.default_rng(bz_permute)
            perm = np.arange(len(df))
            for st in df.study.unique():
                m = np.where((df.study == st).to_numpy())[0]
                perm[m] = rng.permutation(m)
            t["br"], t["ba"] = t["br"][perm], t["ba"][perm]
            print(f"borzoi rows PERMUTED within study (control, seed {bz_permute})", flush=True)
        t["bz_ok"] = ~torch.isnan(t["br"]).any(1)
    return df, t


def load_borzoi(path, df, key="3"):
    """Borzoi ref/alt embeddings aligned to df rows (float32; NaN rows = no embedding).
    The file holds only sequence-derived features (no labels)."""
    z = np.load(path, allow_pickle=True)
    pos = {(s, v): i for i, (s, v) in enumerate(zip(z["study"], z["variant"]))}
    idx = np.array([pos.get((s, v), -1) for s, v in zip(df.study, df.variant)])
    ok = idx >= 0
    br = np.full((len(df), z[f"ref{key}"].shape[1]), np.nan, np.float32)
    ba = br.copy()
    br[ok] = z[f"ref{key}"][idx[ok]].astype(np.float32)
    ba[ok] = z[f"alt{key}"][idx[ok]].astype(np.float32)
    print(f"borzoi {path} key {key}: {int(ok.sum()):,} of {len(df):,} rows have an embedding",
          flush=True)
    return torch.tensor(br), torch.tensor(ba)


def fill_borzoi(model, t, rows):
    """Set the model's standardisation buffers from `rows` (training rows that have an
    embedding; mean-filled rows are excluded via t["bz_ok"], so this is the same for every
    seed) and replace missing embeddings by that mean."""
    rows = rows[t["bz_ok"][rows]]
    b = torch.cat([t["br"][rows], t["ba"][rows]])
    mu = torch.nanmean(b, 0)
    sd = torch.sqrt(torch.nanmean((b - mu) ** 2, 0)).clamp(min=1e-6)
    model.bz_mu.copy_(mu); model.bz_sd.copy_(sd)
    fill_missing_borzoi(model, t)


def fill_missing_borzoi(model, t):
    for k in ("br", "ba"):
        bad = ~t["bz_ok"] if "bz_ok" in t else torch.isnan(t[k]).any(1)
        if bad.any():
            t[k][bad] = model.bz_mu.cpu()


# ---------------------------------------------------------------- model
class ResBlock(nn.Module):
    def __init__(self, c, dilation, p):
        super().__init__()
        self.bn = nn.BatchNorm1d(c)
        self.conv = nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        return x + self.drop(self.conv(F.relu(self.bn(x))))


class Encoder(nn.Module):
    def __init__(self, c=128, emb=128, p=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, c, 15, padding=7), nn.BatchNorm1d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(c, d, p) for d in (1, 2, 4, 8)])
        self.fc = nn.Sequential(nn.Linear(2 * c, emb), nn.ReLU(), nn.Dropout(p))

    def forward(self, x):
        h = self.blocks(self.stem(x))
        h = torch.cat([h.amax(-1), h.mean(-1)], dim=1)
        return self.fc(h)


class AttnPoolEncoder(nn.Module):
    """R2a: the CNN encoder, with global max+mean pooling replaced by learned attention
    pooling. Each of `heads` heads softmax-weights the positions and pools its own c/heads
    channel slice."""
    def __init__(self, c=128, emb=128, p=0.2, heads=4):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, c, 15, padding=7), nn.BatchNorm1d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(c, d, p) for d in (1, 2, 4, 8)])
        self.heads = heads
        self.att = nn.Conv1d(c, heads, 1)
        self.fc = nn.Sequential(nn.Linear(c, emb), nn.ReLU(), nn.Dropout(p))

    def forward(self, x):
        h = self.blocks(self.stem(x))                       # (B, c, L)
        w = torch.softmax(self.att(h), dim=-1)              # (B, heads, L)
        B, c, L = h.shape
        hv = h.view(B, self.heads, c // self.heads, L)
        pooled = (hv * w[:, :, None, :]).sum(-1).reshape(B, c)
        return self.fc(pooled)


class LSTMEncoder(nn.Module):
    """R2l (DanQ-style): conv stem + 2 dilated residual blocks, max-pool x4 (200 -> 50
    positions), one bidirectional LSTM layer, then global max+mean pooling."""
    def __init__(self, c=128, emb=128, p=0.2, hidden=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, c, 15, padding=7), nn.BatchNorm1d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock(c, d, p) for d in (1, 2)])
        self.pool = nn.MaxPool1d(4)
        self.lstm = nn.LSTM(c, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(p)
        self.fc = nn.Sequential(nn.Linear(4 * hidden, emb), nn.ReLU(), nn.Dropout(p))

    def forward(self, x):
        h = self.pool(self.blocks(self.stem(x))).transpose(1, 2)    # (B, 50, c)
        h, _ = self.lstm(h)
        h = self.drop(h)
        return self.fc(torch.cat([h.amax(1), h.mean(1)], dim=1))


class TransformerEncoder(nn.Module):
    """R2t: conv stem + 1 residual block, max-pool x4 (200 -> 50 positions), learned
    positional embeddings, `layers` pre-norm self-attention layers, global max+mean pooling.
    Padding positions are not masked (they are all-zero one-hot after the conv stem)."""
    def __init__(self, c=128, emb=128, p=0.2, layers=2, nhead=4, ff=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, c, 15, padding=7), nn.BatchNorm1d(c), nn.ReLU())
        self.blocks = ResBlock(c, 1, p)
        self.pool = nn.MaxPool1d(4)
        self.pos = nn.Parameter(torch.zeros(1, L // 4, c))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(c, nhead, ff, p, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(c)
        self.fc = nn.Sequential(nn.Linear(2 * c, emb), nn.ReLU(), nn.Dropout(p))

    def forward(self, x):
        h = self.pool(self.blocks(self.stem(x))).transpose(1, 2) + self.pos   # (B, 50, c)
        h = self.norm(self.tf(h))
        return self.fc(torch.cat([h.amax(1), h.mean(1)], dim=1))


class SE(nn.Module):
    """Squeeze-and-excitation: reweight channels by a gate computed from their global mean."""
    def __init__(self, c, r=4):
        super().__init__()
        h = max(8, c // r)
        self.fc = nn.Sequential(nn.Linear(c, h), nn.SiLU(), nn.Linear(h, c), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean(-1))[:, :, None]


class ResBlockX(nn.Module):
    """ResBlock with a configurable kernel and optional squeeze-excitation."""
    def __init__(self, c, dilation, p, k=3, se=False):
        super().__init__()
        self.bn = nn.BatchNorm1d(c)
        self.conv = nn.Conv1d(c, c, k, padding=dilation * (k // 2), dilation=dilation)
        self.se = SE(c) if se else nn.Identity()
        self.drop = nn.Dropout(p)

    def forward(self, x):
        return x + self.drop(self.se(self.conv(F.relu(self.bn(x)))))


class CNNxEncoder(nn.Module):
    """Configurable version of the milestone Encoder (item 7 search). With the defaults it has
    the same layers as Encoder (c 128, stem kernel 15, dilations 1-2-4-8, kernel 3, no SE)."""
    def __init__(self, emb=128, c=128, stem_k=15, dilations=(1, 2, 4, 8), k=3, p=0.2, se=False,
                 emb_act="relu"):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, c, stem_k, padding=stem_k // 2), nn.BatchNorm1d(c),
                                  nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlockX(c, d, p, k, se) for d in dilations])
        # emb_act (added 2026-11-29): "relu" = original (most embedding units die: HANDOFF 10.z6);
        # "none" = linear embedding, no dead units; "gelu" = smooth nonlinearity with nonzero gradient for
        # negative inputs (no dead units, keeps the last nonlinearity). Default unchanged.
        act = {"relu": [nn.ReLU()], "none": [], "gelu": [nn.GELU()]}[emb_act]
        self.fc = nn.Sequential(nn.Linear(2 * c, emb), *act, nn.Dropout(p))

    def forward(self, x):
        h = self.blocks(self.stem(x))
        return self.fc(torch.cat([h.amax(-1), h.mean(-1)], dim=1))


class EffBlock(nn.Module):
    """Inverted-bottleneck conv block with squeeze-excitation (EfficientNetV2 / LegNet style):
    1x1 expand, depthwise conv, SE, 1x1 project, residual."""
    def __init__(self, cin, cout, k=9, expand=4, p=0.2):
        super().__init__()
        h = cin * expand
        self.net = nn.Sequential(
            nn.Conv1d(cin, h, 1, bias=False), nn.BatchNorm1d(h), nn.SiLU(),
            nn.Conv1d(h, h, k, padding=k // 2, groups=h, bias=False), nn.BatchNorm1d(h), nn.SiLU(),
            SE(h), nn.Conv1d(h, cout, 1, bias=False), nn.BatchNorm1d(cout))
        self.skip = nn.Identity() if cin == cout else nn.Conv1d(cin, cout, 1, bias=False)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        return F.silu(self.skip(x) + self.drop(self.net(x)))


class LegNetEncoder(nn.Module):
    """LegNet-style encoder (inspired by Penzar et al. 2023, the DREAM 2022 MPRA winner; not a
    faithful re-implementation): conv stem, EffBlocks with SE, max-pool x2 after every
    `pool_every` blocks, global max+mean pooling."""
    def __init__(self, emb=128, stem=64, stem_k=11, channels=(128, 128, 64, 64), k=9, expand=4,
                 p=0.2, pool_every=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, stem, stem_k, padding=stem_k // 2),
                                  nn.BatchNorm1d(stem), nn.SiLU())
        layers, cin = [], stem
        for i, c in enumerate(channels):
            layers.append(EffBlock(cin, c, k, expand, p))
            cin = c
            if pool_every and (i + 1) % pool_every == 0 and i + 1 < len(channels):
                layers.append(nn.MaxPool1d(2))
        self.blocks = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Linear(2 * cin, emb), nn.SiLU(), nn.Dropout(p))

    def forward(self, x):
        h = self.blocks(self.stem(x))
        return self.fc(torch.cat([h.amax(-1), h.mean(-1)], dim=1))


ARCHS = {"cnn": Encoder, "attnpool": AttnPoolEncoder, "lstm": LSTMEncoder,
         "transformer": TransformerEncoder, "cnnx": CNNxEncoder, "legnet": LegNetEncoder}


def load_cfg(cfg):
    """--arch_cfg: a JSON file path, an inline JSON object, or empty (defaults)."""
    if not cfg:
        return {}
    if isinstance(cfg, dict):
        return cfg
    return json.load(open(cfg)) if os.path.exists(cfg) else json.loads(cfg)


def make_encoder(arch="cnn", emb=128, cfg=None):
    return ARCHS[arch](emb=emb, **load_cfg(cfg))


class PairedCNN(nn.Module):
    def __init__(self, n_heads, emb=128, arch="cnn", cfg=None, bz_dim=0, bz_proj=32, no_seq=False):
        super().__init__()
        self.enc = make_encoder(arch, emb, cfg)
        self.bz_dim = bz_dim
        self.no_seq = bool(no_seq)
        assert not self.no_seq or bz_dim, "--no_seq needs --borzoi"
        # --no_seq: the one-hot encoder is built (same RNG stream) but never used; z = Borzoi only
        zdim = (0 if self.no_seq else emb) + (bz_proj if bz_dim else 0)
        self.act = nn.Linear(zdim, n_heads)    # column c = activity head for cell type c
        # emVar head sees allele-symmetric features: |z_alt - z_ref|, mean embedding,
        # |delta| and mean activity (an emVar must be both active and skewed)
        self.cls = nn.ModuleList([nn.Sequential(nn.Linear(2 * zdim + 2, 64), nn.ReLU(),
                                                nn.Linear(64, 1)) for _ in range(n_heads)])
        if bz_dim:                             # created last, so the original RNG stream is kept
            self.bz_proj = nn.Linear(bz_dim, bz_proj)
            self.register_buffer("bz_mu", torch.zeros(bz_dim))
            self.register_buffer("bz_sd", torch.ones(bz_dim))
            if self.no_seq:                # recorded in the checkpoint for score_lockbox.py
                self.register_buffer("no_seq_flag", torch.ones(1))

    def embed(self, x, b=None):
        if self.no_seq:
            return self.bz_proj((b.float() - self.bz_mu) / self.bz_sd)
        z = self.enc(onehot(x))
        if self.bz_dim:
            z = torch.cat([z, self.bz_proj((b.float() - self.bz_mu) / self.bz_sd)], dim=1)
        return z

    def forward(self, xr, xa, head, br=None, ba=None):
        zr, za = self.embed(xr, br), self.embed(xa, ba)
        g = head[:, None]
        ar = self.act(zr).gather(1, g).squeeze(1)
        aa = self.act(za).gather(1, g).squeeze(1)
        delta = aa - ar
        feats = torch.cat([(za - zr).abs(), (za + zr) / 2,
                           delta.abs()[:, None], ((aa + ar) / 2)[:, None]], dim=1)
        logit = torch.stack([c(feats).squeeze(1) for c in self.cls], dim=1).gather(1, g).squeeze(1)
        return ar, aa, delta, logit


# ---------------------------------------------------------------- training
def batch_loss(out, b, pos_weight, lam, skew_loss="mse", huber_delta=1.0, bce_norm="mask"):
    ar, aa, delta, logit = out
    r = delta - b["skew"]
    if skew_loss == "huber":
        # Scaled Huber: exactly r**2 inside |r| <= huber_delta, linear outside. The usual
        # 0.5*r**2 form would halve term 1 and silently change what lam[0] means, so the
        # factor 2 is deliberate -- it keeps mse and huber on one scale for a lam sweep.
        a = r.abs()
        per = torch.where(a <= huber_delta, r ** 2,
                          2 * huber_delta * a - huber_delta ** 2)
    else:
        per = r ** 2
    l_skew = (b["skew_w"] * per).sum() / b["skew_w"].sum().clamp(min=1e-6)
    m = b["act_mask"].float()
    l_act = (m * ((ar - b["act_r"]) ** 2 + (aa - b["act_a"]) ** 2)).sum() / (2 * m.sum()).clamp(min=1)
    pw = pos_weight[b["study"]]
    wb = torch.where(b["y"] > 0, pw, 1.0) * b["y_mask"].float()       # rows without a label are masked
    # "mask" (default, original) divides by the COUNT of labelled rows while the numerator
    # carries the positive-class weights, so term 3 is inflated by roughly
    # 1 + p*(pos_weight-1) -- a different factor for T and B, which makes a nominal
    # lam[2]=1 mean two different things. "weight" divides by the weights actually applied.
    denom = wb.sum() if bce_norm == "weight" else b["y_mask"].float().sum()
    l_bce = (F.binary_cross_entropy_with_logits(logit, b["y"], reduction="none") * wb).sum() \
        / denom.clamp(min=1)
    parts = torch.stack([l_skew.detach(), l_act.detach(), l_bce.detach()])
    return lam[0] * l_skew + lam[1] * l_act + lam[2] * l_bce, parts


@torch.no_grad()
def predict(model, t, idx, head_of, device, bs=1024):
    model.eval()
    scores, deltas = [], []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        xr, xa = t["xr"][j].to(device), t["xa"][j].to(device)
        h = head_of(t["study"][j]).to(device)
        bz = (t["br"][j].to(device), t["ba"][j].to(device)) if "br" in t else (None, None)
        _, _, d1, l1 = model(xr, xa, h, *bz)
        if USE_RC:
            _, _, d2, l2 = model(revcomp(xr), revcomp(xa), h)
            l1, d1 = (l1 + l2) / 2, (d1 + d2) / 2
        scores.append(l1.cpu()); deltas.append(d1.cpu())
    return torch.cat(scores).numpy(), torch.cat(deltas).numpy()


@torch.no_grad()
def predict_act_r(model, t, idx, head_of, device, bs=1024):
    """Pearson correlation of predicted vs measured ref-allele activity."""
    model.eval()
    preds = []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        xr = t["xr"][j].to(device)
        h = head_of(t["study"][j]).to(device)[:, None]
        br = t["br"][j].to(device) if "br" in t else None
        preds.append(model.act(model.embed(xr, br)).gather(1, h).squeeze(1).cpu())
    return float(np.corrcoef(torch.cat(preds).numpy(), t["act_r"][idx].numpy())[0, 1])


def load_external(path="data/processed/external_lcl_test.tsv"):
    """Outside B-cell test set (built by build_external_lcl.py); scored with the B head."""
    if not os.path.exists(path):
        return None
    ext = pd.read_csv(path, sep="\t", dtype={"chrom": str})
    et = dict(xr=torch.tensor(encode(ext.ref_seq, 75)), xa=torch.tensor(encode(ext.alt_seq, 75)),
              study=torch.full((len(ext),), STUDIES.index("B"), dtype=torch.long))
    return ext, et


def train_one(exp, seed, df, t, device, args, ext=None):
    torch.manual_seed(seed); np.random.seed(seed)
    train_studies = {"single_T": ["T"], "single_B": ["B"]}.get(exp, STUDIES)
    # extra LCL rows (if loaded) train the B head; dev/test stay on the core studies
    extra_st = [s for s in df.study.unique() if s not in STUDIES] if "B" in train_studies else []
    n_heads = 2 if exp == "joint_sep" else 1
    sid = {s: i for i, s in enumerate(STUDIES)}
    head_of = (lambda s: s) if n_heads == 2 else (lambda s: torch.zeros_like(s))

    split = df.split.to_numpy()
    in_train = df.study.isin(train_studies + extra_st).to_numpy()
    tr_idx = np.where(in_train & (split == "train"))[0]
    va_idx = {s: np.where((df.study == s).to_numpy() & (split == "val"))[0] for s in train_studies}

    # class weights per study; sampling weights balance the studies in joint training
    pos_weight = torch.ones(len(STUDIES))
    samp_w = np.zeros(len(tr_idx))
    for s in train_studies:
        m = df.study.to_numpy()[tr_idx] == s
        yy = df.label.to_numpy()[tr_idx][m]
        pos_weight[sid[s]] = np.sqrt((1 - yy.mean()) / yy.mean())   # softened class weight
    cell = t["study"].numpy()[tr_idx]                                # balance by cell type
    for c in np.unique(cell):
        samp_w[cell == c] = 1.0 / (cell == c).sum()
    pos_weight = pos_weight.to(device)
    sampler = torch.utils.data.WeightedRandomSampler(samp_w, len(tr_idx), replacement=True,
                                                     generator=torch.Generator().manual_seed(seed))
    order_all = torch.tensor(tr_idx)

    model = PairedCNN(n_heads, arch=args.arch, cfg=args.arch_cfg,
                      bz_dim=t["br"].shape[1] if "br" in t else 0, bz_proj=args.bz_proj,
                      no_seq=args.no_seq).to(device)
    if "br" in t:                     # standardise Borzoi features on this fold's training rows
        fill_borzoi(model, t, torch.tensor(tr_idx))
    if args.init:                     # transfer learning: start from a pretrained encoder
        model.enc.load_state_dict(torch.load(args.init, map_location=device))
    if args.init_cv:                  # cross-library transfer: encoder of a fold/seed-matched model
        assert args.fold is not None, "--init_cv is for CV runs (it needs the fold)"
        src = args.init_cv.format(fold=args.fold, seed=seed)
        sd = torch.load(src, map_location=device)
        model.enc.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("enc.")})
        print(f"  [{exp} s{seed}] encoder initialised from {src}", flush=True)

    def val_ap():
        return {s: average_precision_score(df.label.to_numpy()[va_idx[s]],
                                           predict(model, t, va_idx[s], head_of, device)[0])
                for s in train_studies}

    def val_act():
        return {s: predict_act_r(model, t, va_idx[s], head_of, device) for s in train_studies}

    def val_rho():                    # --es rho: Spearman(delta, skew) on active val variants
        out = {}
        for s in train_studies:
            v = va_idx[s]
            ok = (df.active.to_numpy()[v] == 1) & ~np.isnan(df["skew"].to_numpy(float)[v])
            d = predict(model, t, v[ok], head_of, device)[1]
            out[s] = float(pd.Series(d).corr(pd.Series(df["skew"].to_numpy(float)[v][ok]),
                                             method="spearman"))
        return out

    def run_stage(name, lam, lr, epochs, patience, val_fn):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)
        best, best_state, bad = -np.inf, None, 0
        for epoch in range(epochs):
            model.train()
            t0, tot, parts_sum = time.time(), 0.0, torch.zeros(3)
            perm = order_all[torch.tensor(list(sampler))] if len(train_studies) > 1 \
                else order_all[torch.randperm(len(tr_idx))]
            for i in range(0, len(perm), args.bs):
                j = perm[i:i + args.bs]
                b = {k: v[j].to(device) for k, v in t.items()}
                if USE_RC and torch.rand(1).item() < 0.5:        # reverse-complement augmentation
                    b["xr"], b["xa"] = revcomp(b["xr"]), revcomp(b["xa"])
                out = model(b["xr"], b["xa"], head_of(b["study"]), b.get("br"), b.get("ba"))
                loss, parts = batch_loss(out, b, pos_weight, lam, args.skew_loss,
                                         args.huber_delta, args.bce_norm)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(j)
                parts_sum += parts.cpu() * len(j)
            vals = val_fn()
            if device.type == "mps":      # release cached GPU memory (several jobs share 16 GB)
                torch.mps.empty_cache()
            val = float(np.mean(list(vals.values())))
            p = (parts_sum / len(perm)).numpy()
            print(f"  [{exp} s{seed} {name}] ep {epoch:2d} loss {tot / len(perm):.3f} "
                  f"(skew {p[0]:.3f} act {p[1]:.3f} bce {p[2]:.3f}) val "
                  f"{{{', '.join(f'{k}: {v:.3f}' for k, v in vals.items())}}} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if val > best:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(best_state)
        return best

    # stage 1: learn regulatory activity from every oligo (val metric: Pearson of activity)
    if args.pre_epochs > 0:
        run_stage("pretrain", [0.0, 1.0, 0.0], args.lr, args.pre_epochs, 4, val_act)
    # stage 2: full multi-task objective (val metric: emVar AP)
    best = run_stage("finetune", args.lam, args.lr2, args.epochs, args.patience,
                     val_rho if args.es == "rho" else val_ap)

    rows = []
    cv = "" if args.fold is None else f"_cv{args.fold}"
    for s in STUDIES:          # evaluate on both test sets (other study = zero-shot transfer)
        te = np.where((df.study == s).to_numpy() & (split == "test"))[0]
        score, delta = predict(model, t, te, head_of, device)
        pd.DataFrame({"variant": df.variant[te].values, "study": s, "score": score,
                      "delta": delta}).to_csv(f"results/cnn/{exp}{args.tag}{cv}_seed{seed}_{s}.tsv",
                                              sep="\t", index=False)
        rows.append(dict(exp=exp, seed=seed, test_study=s, val_AP=best,
                         **evaluate(df.iloc[te], score, delta),
                         **allelic_metrics(df.iloc[te], score, delta)))
    if args.fold is not None:  # inner-validation predictions, for model selection (never test)
        for s in train_studies:
            v = va_idx[s]
            score, delta = predict(model, t, v, head_of, device)
            pd.DataFrame({"variant": df.variant[v].values, "study": s, "score": score,
                          "delta": delta}).to_csv(
                f"results/cnn/{exp}{args.tag}{cv}_seed{seed}_{s}_val.tsv", sep="\t", index=False)
    os.makedirs("results/models", exist_ok=True)
    torch.save(model.state_dict(), f"results/models/{exp}{args.tag}{cv}_seed{seed}.pt")
    if ext is not None:        # outside B-cell test set (never trained on), via the B head
        edf, et = ext
        score, delta = predict(model, et, np.arange(len(edf)), head_of, device)
        pd.DataFrame({"variant": edf.variant.values, "study": edf.study.values, "score": score,
                      "delta": delta}).to_csv(f"results/cnn/{exp}{args.tag}_seed{seed}_ext.tsv",
                                              sep="\t", index=False)
        for s in edf.study.unique():
            m = (edf.study == s).to_numpy()
            rows.append(dict(exp=exp, seed=seed, test_study=s, val_AP=best,
                             **evaluate(edf[m], score[m], delta[m])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["single_T", "single_B", "joint_shared", "joint_sep"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pre_epochs", type=int, default=15)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr2", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    # --- loss variants (all default to the original behaviour) ---
    ap.add_argument("--soft_active", type=int, default=0,
                    help="1 = skew loss sees every variant with a measured skew, inverse-variance "
                         "weighted, not only active ones. Affects T only (B skew is NaN when "
                         "inactive). Default 0 = the original active-only gate")
    ap.add_argument("--skew_loss", default="mse", choices=["mse", "huber"],
                    help="skew residual penalty: squared error (default) or scaled Huber, which "
                         "equals r**2 inside +/- --huber_delta and is linear outside")
    ap.add_argument("--huber_delta", type=float, default=1.0,
                    help="--skew_loss huber knee, in standardised skew units. Smaller = more "
                         "robust to the noisy tail; try 0.25-0.5 as well as the 1.0 default")
    ap.add_argument("--bce_norm", default="mask", choices=["mask", "weight"],
                    help="emVar BCE denominator: 'mask' (default, original) = number of labelled "
                         "rows, which lets the positive-class weight inflate term 3 by a "
                         "different factor for T and B; 'weight' = the weights actually applied")
    ap.add_argument("--rc", type=int, default=0, help="reverse-complement augmentation (0/1)")
    ap.add_argument("--extra", type=int, default=0, help="add LCL training rows to the B head (0/1)")
    ap.add_argument("--extra_only", nargs="*", default=None,
                    help="with --extra 1, use only these extra studies (e.g. LCL_Tewhey2016)")
    ap.add_argument("--init", default="", help="pretrained encoder weights (.pt) to start from")
    ap.add_argument("--tag", default="", help="suffix for the experiment name in results")
    ap.add_argument("--arch", default="cnn", choices=sorted(ARCHS),
                    help="encoder: cnn (milestone), attnpool (R2a), lstm (R2l), transformer (R2t), "
                         "cnnx / legnet (configurable, item 7; see --arch_cfg)")
    ap.add_argument("--arch_cfg", default="",
                    help="encoder kwargs as a JSON file or inline JSON (cnnx / legnet)")
    ap.add_argument("--init_cv", default="",
                    help="CV only: full-model checkpoint template with {fold} and {seed}, whose "
                         "encoder initialises this run (cross-library transfer)")
    ap.add_argument("--es", default="ap", choices=["ap", "rho"],
                    help="stage-2 early-stopping metric: val emVar AP (default) or val skew rho")
    ap.add_argument("--borzoi", default="",
                    help="npz of frozen Borzoi ref/alt embeddings to concatenate (see docstring)")
    ap.add_argument("--bz_key", default="3", help="embedding pooling in the npz: 3 or 11 bins")
    ap.add_argument("--bz_proj", type=int, default=32, help="projection size of the Borzoi input")
    ap.add_argument("--no_seq", action="store_true",
                    help="ablation: Borzoi embeddings only, no one-hot sequence branch (needs --borzoi)")
    ap.add_argument("--bz_permute", type=int, default=None,
                    help="control: shuffle Borzoi rows across variants within study (rng seed)")
    ap.add_argument("--cv", type=int, nargs="*", default=None,
                    help="outer CV folds to run (0-4); results go to results/cnn_cv_results.tsv")
    args = ap.parse_args()
    assert args.cv is not None or not args.borzoi, "--borzoi is implemented for --cv runs only"
    if args.cv is not None:
        assert not args.extra, "--extra rows are not checked against the CV folds"
        assert args.tag, "give CV runs a --tag"
        return main_cv(args)
    global USE_RC
    USE_RC = bool(args.rc)

    args.fold = None
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs("results/cnn", exist_ok=True)
    df, t = load(STUDIES, extra=bool(args.extra), extra_only=args.extra_only,
                 soft_active=bool(args.soft_active))
    # models trained on LCL rows (--extra 1) have seen part of the outside set: skip it
    ext = None if args.extra else load_external()
    rows = []
    for seed in args.seeds:
        rows += train_one(args.exp, seed, df, t, device, args, ext)
    res = pd.DataFrame(rows)
    name = args.exp + args.tag
    res["exp"] = name
    print(res[["exp", "seed", "test_study", "val_AP", "AP", "AP_lo", "AP_hi", "spearman", "sign_acc"]]
          .round(3).to_string())
    out = "results/cnn_results.tsv"
    if os.path.exists(out):
        old = pd.read_csv(out, sep="\t")
        res = pd.concat([old[old.exp != name], res], ignore_index=True)
    res.to_csv(out, sep="\t", index=False)


def main_cv(args):
    """Outer CV: for each fold k, retrain from scratch (or --init) and score fold k.
    Rows are upserted into results/cnn_cv_results.tsv keyed on (exp, fold, seed), under a
    file lock so several CV processes can run at once. The outside B set is not scored
    (it was filtered only against milestone training loci)."""
    import fcntl
    global USE_RC
    USE_RC = bool(args.rc)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs("results/cnn", exist_ok=True)
    name = args.exp + args.tag
    n_par = sum(p.numel() for p in make_encoder(args.arch, cfg=args.arch_cfg).parameters())
    print(f"{name}: arch {args.arch}, encoder params {n_par:,}, folds {args.cv}", flush=True)
    for k in args.cv:
        args.fold = k
        df, t = load(STUDIES, cv_fold=k, soft_active=bool(args.soft_active),
                     borzoi=args.borzoi, bz_key=args.bz_key, bz_permute=args.bz_permute)
        rows = []
        for seed in args.seeds:
            rows += train_one(args.exp, seed, df, t, device, args, None)
        res = pd.DataFrame(rows).assign(exp=name, fold=k, arch=args.arch, enc_params=n_par)
        print(res[["exp", "fold", "seed", "test_study", "val_AP", "AP", "matched_auroc",
                   "allelic_auroc", "activity_auroc", "skew_rho"]].round(3).to_string(), flush=True)
        out = "results/cnn_cv_results.tsv"
        with open(out + ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if os.path.exists(out):
                old = pd.read_csv(out, sep="\t")
                drop = (old.exp == name) & (old.fold == k) & old.seed.isin(args.seeds)
                res = pd.concat([old[~drop], res], ignore_index=True)
            res.to_csv(out, sep="\t", index=False)
            fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == "__main__":
    main()
