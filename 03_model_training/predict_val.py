"""Write inner-validation predictions for CV checkpoints trained before cnn.py saved them
(plan v2 §3.3 model selection). For each results/models/<exp>_cv<k>_seed<s>.pt, scores the
early-stopping fold (k+1) % 5 of the training library and writes
results/cnn/<exp>_cv<k>_seed<s>_<study>_val.tsv (same format as cnn.py). CPU only, so it can run
next to GPU training. As a check it also re-scores fold k and compares with the saved test file.

  python code/predict_val.py single_T_lenti_cnn single_B_lenti_cnn [--arch cnn] [--arch_cfg cfg.json]
"""
import argparse
import glob
import re
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "code")
import cnn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--arch", default="cnn")
    ap.add_argument("--arch_cfg", default="")
    a = ap.parse_args()
    dev = torch.device("cpu")
    for exp in a.exps:
        st = re.match(r"single_([TB])_", exp).group(1)
        for f in sorted(glob.glob(f"results/models/{exp}_cv*_seed*.pt")):
            k, s = map(int, re.search(r"_cv(\d)_seed(\d+)\.pt$", f).groups())
            df, t = cnn.load(cnn.STUDIES, cv_fold=k)
            m = cnn.PairedCNN(1, arch=a.arch, cfg=a.arch_cfg)
            m.load_state_dict(torch.load(f, map_location=dev))
            m.to(dev)
            head = lambda x: torch.zeros_like(x)  # noqa: E731
            split = df.split.to_numpy()
            va = np.where((df.study == st).to_numpy() & (split == "val"))[0]
            score, delta = cnn.predict(m, t, va, head, dev)
            pd.DataFrame({"variant": df.variant[va].values, "study": st, "score": score,
                          "delta": delta}).to_csv(f"results/cnn/{exp}_cv{k}_seed{s}_{st}_val.tsv",
                                                  sep="\t", index=False)
            te = np.where((df.study == st).to_numpy() & (split == "test"))[0]
            _, d_te = cnn.predict(m, t, te, head, dev)
            saved = pd.read_csv(f"results/cnn/{exp}_cv{k}_seed{s}_{st}.tsv", sep="\t")
            err = np.abs(saved.delta.to_numpy() - d_te).max()
            print(f"{exp} cv{k} seed{s}: {len(va)} val rows; test re-score max |diff| {err:.2e}", flush=True)
            assert err < 1e-3, "checkpoint does not reproduce its saved test predictions"


if __name__ == "__main__":
    main()
