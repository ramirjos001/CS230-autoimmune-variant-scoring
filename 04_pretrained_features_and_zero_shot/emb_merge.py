import glob, sys, numpy as np
fs = sorted(glob.glob(sys.argv[1] + "/emb_*.npz"))
P = [np.load(f, allow_pickle=True) for f in fs]
out = {k: np.concatenate([p[k] for p in P]) for k in ("study", "variant", "ref3", "alt3", "ref11", "alt11")}
np.savez(sys.argv[2], **out)
print(len(fs), "files", out["ref3"].shape)
