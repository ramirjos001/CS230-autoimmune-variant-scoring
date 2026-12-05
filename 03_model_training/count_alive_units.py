"""Count live embedding units of saved encoders (HANDOFF 10.z6, dead-unit finding).
A unit is dead if its output is <= 0 for every sequence in the sample (eval mode).
  python code/count_alive_units.py --cfg configs/best_cnn.json --data data/processed/lentimpra_cvsafe.tsv \
      results/pretrain/a.pt results/pretrain/b.pt
"""
import argparse, sys
import pandas as pd, torch
sys.path.insert(0, "code")
from cnn import encode, make_encoder, onehot  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("encoders", nargs="+")
ap.add_argument("--cfg", default="configs/best_cnn.json")
ap.add_argument("--arch", default="cnnx")
ap.add_argument("--data", default="data/processed/lentimpra_cvsafe.tsv", help="TSV with a 200-nt seq column")
ap.add_argument("--n", type=int, default=4000)
a = ap.parse_args()
torch.set_num_threads(2)
s = pd.read_csv(a.data, sep="\t", usecols=["seq"]).seq.sample(a.n, random_state=0).tolist()
x = torch.tensor(encode(s, 99))
for p in a.encoders:
    e = make_encoder(a.arch, 128, a.cfg); e.load_state_dict(torch.load(p, map_location="cpu")); e.eval()
    with torch.no_grad():
        z = torch.cat([e(onehot(x[i:i + 500])) for i in range(0, len(x), 500)])
    dead = int((z.max(0).values <= 0).sum()); flat = int((z.std(0) < 0.01).sum())
    print(f"{p}\tlive {128 - dead}/128\tnear-constant (sd<0.01) {flat}", flush=True)
