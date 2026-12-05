"""Plan v2 item 8 (cluster): pretrain our encoder on several sequence-level tracks at once
(immune ATAC-seq per cell type x condition, optionally together with lentiMPRA activity), then
fine-tune it on the T/B MPRA locally with cnn.py --cv ... --init <encoder.pt>.

  python code/pretrain_multitask.py --data atac_windows.tsv --arch cnnx --arch_cfg best_cnn.json \
      --lenti data/processed/lentimpra_cvsafe.tsv --out results/pretrain/encoder_atac_cvsafe_best.pt

--data: TSV with columns `seq` (A/C/G/T, <= 200 nt, window centred on its midpoint), `split`
(train / val; val = held-out chromosomes) and one column per target named `y_<name>` (float; NaN =
missing, masked out of the loss). Targets are standardised per column with train statistics.
--lenti (optional): data/processed/lentimpra_cvsafe.tsv rows are added as targets
y_lenti_<cell>, so lentiMPRA and ATAC are learned jointly (recommended).

Leakage: every window must lie > 50 kb from every T/B variant, lockbox included (filter with
exclusion_50kb_hg38.bed from the cluster bundle before writing --data). Model: the same encoder as
cnn.py (make_encoder + --arch_cfg), one linear head per target, masked MSE, AdamW + cosine LR,
early stopping on the mean val Pearson over targets.

Stability (added 2026-11-28): the first full-data ATAC run collapsed within ~100 steps (every
unit of the encoder's final ReLU layer died, so the output was constant: train MSE 1.000, val
r 0.003 for 4 epochs; see BAD_nonlearning_encoder_atac_k7_deep6.pt). Now: linear LR warmup
(--warmup steps) then per-step cosine decay, gradient-norm clipping (--clip), a log line every
--log_every steps with the prediction spread, and a collapse guard that stops the run if the
predictions stay constant (--collapse_tol) for 3 consecutive log lines.
Writes --out (encoder state_dict; load with cnn.py --init), <out>_history.tsv, <out>_targets.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, "code")
from cnn import ARCHS, encode, make_encoder, onehot  # noqa: E402


class MultiHead(nn.Module):
    def __init__(self, n_targets, arch, cfg, emb=128):
        super().__init__()
        self.enc = make_encoder(arch, emb, cfg)
        self.head = nn.Linear(emb, n_targets)

    def forward(self, x):
        return self.head(self.enc(onehot(x)))


def load_tables(a):
    df = pd.read_csv(a.data, sep="\t")
    assert {"seq", "split"} <= set(df.columns), "--data needs columns seq and split"
    ycols = [c for c in df.columns if c.startswith("y_")]
    if a.lenti:
        le = pd.read_csv(a.lenti, sep="\t")
        wide = le.pivot_table(index=["seq", "split"], columns="cell", values="act").reset_index()
        wide.columns = [c if c in ("seq", "split") else f"y_lenti_{c}" for c in wide.columns]
        df = pd.concat([df, wide], ignore_index=True, sort=False)
        ycols += [c for c in wide.columns if c.startswith("y_lenti_")]
    assert ycols, "no y_ target columns"
    return df, ycols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--lenti", default="")
    ap.add_argument("--arch", default="cnn", choices=sorted(ARCHS))
    ap.add_argument("--arch_cfg", default="")
    ap.add_argument("--init", default="", help="optional encoder to start from (e.g. lentiMPRA)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_rows", type=int, default=0, help="debug: subsample rows")
    ap.add_argument("--warmup", type=int, default=1000, help="linear LR warmup steps (0 = off)")
    ap.add_argument("--clip", type=float, default=1.0, help="grad-norm clip (0 = off)")
    ap.add_argument("--log_every", type=int, default=200, help="steps between progress lines")
    ap.add_argument("--collapse_tol", type=float, default=1e-3,
                    help="stop if the per-target prediction SD stays below this (0 = off)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")

    df, ycols = load_tables(a)
    if a.max_rows:
        df = df.sample(min(a.max_rows, len(df)), random_state=a.seed).reset_index(drop=True)
    assert df.seq.str.len().max() <= 200, "windows must be <= 200 nt"
    tr = (df.split == "train").to_numpy()
    Y = df[ycols].to_numpy(float)
    mu, sd = np.nanmean(Y[tr], 0), np.nanstd(Y[tr], 0) + 1e-8
    Y = (Y - mu) / sd
    M = ~np.isnan(Y)
    Y = np.nan_to_num(Y)
    centre = ((df.seq.str.len() - 1) // 2).to_numpy()
    X = np.concatenate([encode(df.seq[centre == c].tolist(), int(c)) for c in np.unique(centre)])
    order = np.concatenate([np.where(centre == c)[0] for c in np.unique(centre)])
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    X = torch.tensor(X[inv], dtype=torch.uint8)
    Y, M = torch.tensor(Y, dtype=torch.float32), torch.tensor(M)
    tr_idx, va_idx = np.where(tr)[0], np.where(df.split.to_numpy() == "val")[0]
    print(f"{len(tr_idx)} train / {len(va_idx)} val rows, {len(ycols)} targets, device {dev}", flush=True)

    model = MultiHead(len(ycols), a.arch, a.arch_cfg).to(dev)
    if a.init:
        model.enc.load_state_dict(torch.load(a.init, map_location=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * int(np.ceil(len(tr_idx) / a.bs))

    def lr_factor(step):                # linear warmup, then cosine decay to 0 over all steps
        warm = min(1.0, (step + 1) / a.warmup) if a.warmup else 1.0
        return warm * 0.5 * (1 + np.cos(np.pi * min(step, total) / total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    @torch.no_grad()
    def val_r():
        model.eval()
        P = torch.cat([model(X[va_idx[i:i + 4096]].long().to(dev)).cpu()
                       for i in range(0, len(va_idx), 4096)]).numpy()
        Yv, Mv = Y[va_idx].numpy(), M[va_idx].numpy()
        return {c: float(np.corrcoef(P[Mv[:, j], j], Yv[Mv[:, j], j])[0, 1])
                for j, c in enumerate(ycols) if Mv[:, j].sum() > 10}

    stem = a.out[:-3] if a.out.endswith(".pt") else a.out
    best, bad, hist, step, flat = -np.inf, 0, [], 0, 0
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        perm = tr_idx[np.random.permutation(len(tr_idx))]
        for i in range(0, len(perm), a.bs):
            j = perm[i:i + a.bs]
            x, y, m = X[j].long().to(dev), Y[j].to(dev), M[j].to(dev)
            pred = model(x)
            loss = (((pred - y) ** 2) * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip if a.clip else float("inf"))
            opt.step(); sched.step(); step += 1
            tot += loss.item() * len(j)
            if a.log_every and step % a.log_every == 0:
                psd = float(pred.detach().std(0).mean())
                print(f"  step {step} loss {loss.item():.3f} pred sd {psd:.4f} grad norm {float(gn):.2f} "
                      f"lr {sched.get_last_lr()[0]:.2e}", flush=True)
                flat = flat + 1 if psd < a.collapse_tol else 0
                if a.collapse_tol and flat >= 3:
                    sys.exit(f"[stop] collapsed: prediction SD < {a.collapse_tol} for 3 checks "
                             f"(step {step}). Try a lower --lr or a longer --warmup.")
        if dev.type == "mps":          # release cached GPU memory between epochs
            torch.mps.empty_cache()
        r = val_r()
        mr = float(np.nanmean(list(r.values())))
        hist.append(dict(epoch=ep, train_mse=tot / len(perm), mean_val_r=mr, **r))
        pd.DataFrame(hist).to_csv(stem + "_history.tsv", sep="\t", index=False)  # every epoch
        print(f"ep {ep:2d} train mse {tot / len(perm):.3f} mean val r {mr:.3f} ({time.time() - t0:.0f}s)",
              flush=True)
        if mr > best:
            best, bad = mr, 0
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            torch.save(model.enc.state_dict(), a.out)
        else:
            bad += 1
            if bad >= a.patience:
                break
    json.dump(dict(targets=ycols, mean=mu.tolist(), sd=sd.tolist(), arch=a.arch,
                   arch_cfg=a.arch_cfg, data=a.data, lenti=a.lenti), open(stem + "_targets.json", "w"))
    print(f"best mean val Pearson {best:.3f}; encoder saved to {a.out}")


if __name__ == "__main__":
    main()
