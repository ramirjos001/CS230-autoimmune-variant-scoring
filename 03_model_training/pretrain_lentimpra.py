"""Stage 0 (transfer learning): pretrain the CNN encoder on ENCODE lentiMPRA activity.

Same Encoder as code/cnn.py, plus one linear activity head per cell line (K562, HepG2,
WTC11). Loss: MSE on activity standardized per cell line. Early stopping on mean
validation Pearson (val = chr21/chr22). AdamW, cosine LR over --epochs; only the encoder is saved.
Leakage depends on --data: data/processed/lentimpra.tsv (default) is cleared only near milestone
val/test variants and is NOT safe for cnn.py --cv; data/processed/lentimpra_cvsafe.tsv
(build_lentimpra.py --exclude all) is cleared near every T/B variant and is the one to use with --cv.
  python code/pretrain_lentimpra.py --arch lstm --data data/processed/lentimpra_cvsafe.tsv \
      --out results/pretrain/encoder_lentimpra_cvsafe_lstm.pt
Writes --out (load with cnn.make_encoder(arch)) and <out minus .pt>_history.tsv.

Collapse detection (added 2026-11-28, detection only; the training recipe is unchanged, so runs
stay comparable with the laptop search): a log line every --log_every steps with the prediction SD
over the batch, and exit code 3 if that SD stays below --collapse_tol for 3 consecutive checks
(the failure seen in item 8 ATAC pretraining, HANDOFF 10.z6). Then no encoder is written.

--init (added 2026-11-29): start the encoder from a saved state_dict instead of random weights,
for staged pretraining, e.g. ATAC first, then lentiMPRA (HANDOFF 10.z6). Everything else unchanged.

  python code/pretrain_lentimpra.py            # writes results/pretrain/encoder_lentimpra.pt
Then fine-tune:  python code/cnn.py --exp single_T --init results/pretrain/encoder_lentimpra.pt
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, "code")
from cnn import ARCHS, encode, make_encoder, onehot  # noqa: E402

CELLS = ["K562", "HepG2", "WTC11"]


class Pretrainer(nn.Module):
    def __init__(self, emb=128, arch="cnn", cfg=None):
        super().__init__()
        self.enc = make_encoder(arch, emb, cfg)
        self.head = nn.Linear(emb, len(CELLS))

    def forward(self, x, cell):
        return self.head(self.enc(onehot(x))).gather(1, cell[:, None]).squeeze(1)


@torch.no_grad()
def val_pearson(model, x, y, c, device, bs=2048):
    model.eval()
    pred = torch.cat([model(x[i:i + bs].to(device), c[i:i + bs].to(device)).cpu()
                      for i in range(0, len(x), bs)]).numpy()
    return {cell: float(np.corrcoef(pred[c.numpy() == k], y.numpy()[c.numpy() == k])[0, 1])
            for k, cell in enumerate(CELLS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/pretrain/encoder_lentimpra.pt")
    ap.add_argument("--arch", default="cnn", choices=sorted(ARCHS))
    ap.add_argument("--arch_cfg", default="", help="encoder kwargs (JSON file or inline), cnnx / legnet")
    ap.add_argument("--data", default="data/processed/lentimpra.tsv",
                    help="use data/processed/lentimpra_cvsafe.tsv before CV fine-tuning")
    ap.add_argument("--init", default="", help="optional encoder state_dict to start from")
    ap.add_argument("--log_every", type=int, default=200, help="steps between progress lines")
    ap.add_argument("--collapse_tol", type=float, default=1e-3,
                    help="exit (code 3) if the batch prediction SD stays below this (0 = off)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    df = pd.read_csv(args.data, sep="\t")
    df["c"] = df.cell.map({c: i for i, c in enumerate(CELLS)})
    tr = (df.split == "train").to_numpy()
    y = df.act.to_numpy(float).copy()
    for k in range(len(CELLS)):                 # standardize per cell line, train statistics
        m = (df.c == k).to_numpy()
        y[m] = (y[m] - y[m & tr].mean()) / y[m & tr].std()
    x = torch.tensor(encode(df.seq.tolist(), 99))     # 200-nt elements fill the input exactly
    y = torch.tensor(y, dtype=torch.float32)
    c = torch.tensor(df.c.to_numpy())
    tr_idx = torch.tensor(np.where(tr)[0])
    va = torch.tensor(np.where(~tr)[0])
    print(f"train {len(tr_idx)}, val {len(va)}", flush=True)

    model = Pretrainer(arch=args.arch, cfg=args.arch_cfg).to(device)
    if args.init:                       # strict load: fails loudly on any architecture mismatch
        model.enc.load_state_dict(torch.load(args.init, map_location=device))
        print(f"encoder initialised from {args.init}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, bad, hist, step, flat = -np.inf, 0, [], 0, 0
    for epoch in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        perm = tr_idx[torch.randperm(len(tr_idx))]
        for i in range(0, len(perm), args.bs):
            j = perm[i:i + args.bs]
            pred = model(x[j].to(device), c[j].to(device))
            loss = ((pred - y[j].to(device)) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(j)
            step += 1
            if args.log_every and step % args.log_every == 0:
                psd = float(pred.detach().std())
                print(f"  step {step} loss {loss.item():.3f} pred sd {psd:.4f}", flush=True)
                flat = flat + 1 if psd < args.collapse_tol else 0
                if args.collapse_tol and flat >= 3:
                    print(f"[stop] collapsed: prediction SD < {args.collapse_tol} for 3 checks "
                          f"(step {step}); no encoder written", flush=True)
                    sys.exit(3)
        sched.step()
        if device.type == "mps":          # release cached GPU memory between epochs
            torch.mps.empty_cache()
        r = val_pearson(model, x[va], y[va], c[va], device)
        mean_r = float(np.mean(list(r.values())))
        hist.append(dict(epoch=epoch, train_mse=tot / len(perm), **r, mean=mean_r))
        print(f"ep {epoch:2d} train mse {tot / len(perm):.3f} val r "
              f"{', '.join(f'{k} {v:.3f}' for k, v in r.items())} ({time.time() - t0:.0f}s)",
              flush=True)
        if mean_r > best:
            best, bad = mean_r, 0
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save(model.enc.state_dict(), args.out)
        else:
            bad += 1
            if bad >= args.patience:
                break
    pd.DataFrame(hist).to_csv(args.out.replace(".pt", "_history.tsv"), sep="\t", index=False)
    print(f"best mean val Pearson {best:.3f}; encoder saved to {args.out}")


if __name__ == "__main__":
    main()
