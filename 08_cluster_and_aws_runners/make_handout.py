"""Build CS230_cluster_handout/ (+ .tar.gz): one folder to continue the project on the cluster.

  python code/make_handout.py

= cluster_bundle/ (code/make_cluster_bundle.py: data, configs, formats, cluster README)
+ all code, docs, plans, HANDOFF, CLAUDE.md
+ CV results: per-variant predictions and checkpoints of every COMPLETE (exp, seed) CV run, the
  CV-safe lentiMPRA encoders, search tables, CV summaries / paired tests, plan-v2 logs.
Left out: lockbox labels (asserted), data/raw, milestone-split results and models, partial runs,
the milestone LaTeX (author contact details). README.md = docs/handout_PICKUP.md.
"""
import collections
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile

import pandas as pd

H = "CS230_cluster_handout"
CVF = re.compile(r"^(?P<exp>.+)_cv(?P<k>[0-4])_seed(?P<s>\d+)_(?P<st>[TB])(?P<val>_val)?\.tsv$")
CVM = re.compile(r"^(?P<exp>.+)_cv(?P<k>[0-4])_seed(?P<s>\d+)\.pt$")
LOGS = re.compile(r"^(cv_|eval_|run_v2|run_cv|baseline_cv|predict_val|select_|freeze_|pretrain_cvsafe_)")
TOP = re.compile(r"^(cv_.*|cnn_cv_results|noise_ceiling|baseline_cv_log)\.tsv$")


def main():
    subprocess.run([sys.executable, "-W", "ignore", "code/make_cluster_bundle.py"], check=True)
    if os.path.exists(H):
        shutil.rmtree(H)                        # our own generated folder
    shutil.copytree("cluster_bundle", H)
    os.rename(f"{H}/README.md", f"{H}/CLUSTER_README.md")
    os.remove(f"{H}/MANIFEST_sha256.txt")
    shutil.copy("docs/handout_PICKUP.md", f"{H}/README.md")
    for f in ("HANDOFF.md", "final_report_plan_v2.md", "final_report_plan.md", "CLAUDE.md",
              "HANDOFF_PACKAGE_README.md", "requirements.txt"):
        shutil.copy(f, f"{H}/{f}")
    shutil.rmtree(f"{H}/code")
    shutil.copytree("code", f"{H}/code", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree("docs", f"{H}/docs")
    os.symlink("../lentimpra_cvsafe.tsv", f"{H}/data/processed/lentimpra_cvsafe.tsv")

    # ---- results: complete (exp, seed) CV runs only ----
    files = collections.defaultdict(list)
    for f in os.listdir("results/cnn"):
        m = CVF.match(f)
        if m:
            files[(m["exp"], int(m["s"]))].append((int(m["k"]), m["st"], bool(m["val"]), f))
    keep, partial = {}, []
    for key, fs in sorted(files.items()):
        main_ok = all(any(k == kk and st == ss and not v for kk, ss, v, _ in fs) for k in range(5) for st in "TB")
        (keep.__setitem__(key, fs) if main_ok else partial.append(key))
    for d in ("cnn", "models", "pretrain", "search", "logs", "lockbox"):
        os.makedirs(f"{H}/results/{d}", exist_ok=True)
    for fs in keep.values():
        for *_, f in fs:
            shutil.copy(f"results/cnn/{f}", f"{H}/results/cnn/{f}")
    nmod = 0
    for f in os.listdir("results/models"):
        m = CVM.match(f)
        if m and (m["exp"], int(m["s"])) in keep:
            shutil.copy(f"results/models/{f}", f"{H}/results/models/{f}"); nmod += 1
    if os.path.exists("results/models/MANIFEST_cv.tsv"):
        shutil.copy("results/models/MANIFEST_cv.tsv", f"{H}/results/models/MANIFEST_cv.tsv")
    for f in os.listdir("results/pretrain"):
        if "cvsafe" in f and "PARTIAL" not in f:
            shutil.copy(f"results/pretrain/{f}", f"{H}/results/pretrain/{f}")
    for f in os.listdir("results/search"):
        shutil.copy(f"results/search/{f}", f"{H}/results/search/{f}")
    for f in os.listdir("results/logs"):
        if LOGS.match(f):
            shutil.copy(f"results/logs/{f}", f"{H}/results/logs/{f}")
    for f in os.listdir("results"):
        if TOP.match(f):
            shutil.copy(f"results/{f}", f"{H}/results/{f}")
    inv = []
    for (exp, s), fs in sorted(keep.items()):
        inv.append(dict(exp=exp, seed=s, folds=len({k for k, *_ in fs}),
                        val_files=sum(v for _, _, v, _ in fs)))
    inv = pd.DataFrame(inv)
    inv.to_csv(f"{H}/results/INVENTORY.tsv", sep="\t", index=False)
    pd.DataFrame(partial, columns=["exp", "seed"]).to_csv(f"{H}/results/LEFT_OUT_partial_runs.tsv",
                                                          sep="\t", index=False)

    # ---- checks: no lockbox labels anywhere in the folder ----
    folds = pd.read_csv("data/processed/cv_folds.tsv", sep="\t")
    lock = set(zip(folds.study[folds.fold < 0], folds.variant[folds.fold < 0]))
    v = pd.read_csv(f"{H}/data/processed/variants.tsv", sep="\t", usecols=["study", "variant"])
    lab = pd.read_csv(f"{H}/data/labels_cvpool.tsv", sep="\t", usecols=["study", "variant"])
    assert not (set(zip(v.study, v.variant)) | set(zip(lab.study, lab.variant))) & lock, "lockbox rows with labels!"
    fc = pd.read_csv(f"{H}/data/processed/cv_folds.tsv", sep="\t")
    assert (fc.fold >= 0).all()
    seen = set()
    for f in glob.glob(f"{H}/results/cnn/*.tsv"):
        p = pd.read_csv(f, sep="\t", usecols=["variant", "study"])
        seen |= set(zip(p.study, p.variant))
    assert not seen & lock, "lockbox variants in results/cnn"
    assert not glob.glob(f"{H}/results/lockbox/*"), "lockbox predictions copied"

    with open(f"{H}/MANIFEST_sha256.txt", "w") as out:
        for root, _, fns in os.walk(H):
            for fn in sorted(fns):
                p = os.path.join(root, fn)
                if fn != "MANIFEST_sha256.txt" and not os.path.islink(p):
                    out.write(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, H)}\n")
    with tarfile.open(f"{H}.tar.gz", "w:gz") as t:
        t.add(H)
    print(f"{len(keep)} complete (exp, seed) CV runs, {nmod} checkpoints; left out partial: {partial}")
    print(f"checked: no lockbox labels; no lockbox variant in {len(glob.glob(f'{H}/results/cnn/*.tsv'))} prediction files")


if __name__ == "__main__":
    main()
