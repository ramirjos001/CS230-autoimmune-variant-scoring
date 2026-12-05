"""Build cluster_bundle/ for plan v2 items 8-10 (Arc Institute cluster). Unlike CS230_handoff it
DOES contain processed data (team OK, 2026-11-23): variant tables, oligo sequences, CV folds,
CV-pool labels (no lockbox labels), the 50-kb exclusion BED and the CV-safe lentiMPRA set.

  python code/make_cluster_bundle.py            # -> cluster_bundle/ and cluster_bundle.tar.gz
"""
import hashlib
import json
import os
import shutil
import tarfile

import pandas as pd

B = "cluster_bundle"
GAP = 50_000
CODE = ["cnn.py", "metrics.py", "pretrain_lentimpra.py", "pretrain_multitask.py", "eval_cv.py",
        "eval_cv_paired.py", "eval_cv_select.py", "make_cv_folds.py", "build_lentimpra.py", "twobit.py",
        "run_big_cnn.sh"]
CENTRE = {"T": 99, "B": 75}


def main():
    for d in ("", "code", "data", "formats", "configs"):
        os.makedirs(os.path.join(B, d), exist_ok=True)
    v = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str})
    f = pd.read_csv("data/processed/cv_folds.tsv", sep="\t")
    v = v.merge(f[["study", "variant", "fold"]], on=["study", "variant"], validate="one_to_one")
    v["chrom"] = "chr" + v.chrom.str.replace("^chr", "", regex=True)
    v["oligo_len"] = v.ref_seq.str.len()
    v["variant_index_in_oligo"] = v.study.map(CENTRE)
    score = v[["study", "variant", "chrom", "pos", "ref", "alt", "ref_seq", "alt_seq", "oligo_len",
               "variant_index_in_oligo", "fold", "group"]].rename(columns={"pos": "pos_hg38"})
    score.to_csv(f"{B}/data/variants_scoring.tsv", sep="\t", index=False)
    lab = v[v.fold >= 0][["study", "variant", "fold", "group", "label", "active", "skew", "skew_se",
                          "act_ref", "act_alt"]]
    lab.to_csv(f"{B}/data/labels_cvpool.tsv", sep="\t", index=False)
    assert (lab.fold >= 0).all()
    # merged +-50 kb windows around every T/B variant (lockbox included), BED (0-based, half-open)
    iv = v[["chrom", "pos"]].drop_duplicates().sort_values(["chrom", "pos"])
    rows = []
    for c, g in iv.groupby("chrom"):
        s0 = e0 = None
        for p in g.pos:
            s, e = max(0, p - 1 - GAP), p + GAP
            if s0 is None:
                s0, e0 = s, e
            elif s <= e0:
                e0 = max(e0, e)
            else:
                rows.append((c, s0, e0)); s0, e0 = s, e
        rows.append((c, s0, e0))
    bed = pd.DataFrame(rows, columns=["chrom", "start", "end"])
    bed.to_csv(f"{B}/data/exclusion_50kb_hg38.bed", sep="\t", index=False, header=False)
    shutil.copy("data/processed/lentimpra_cvsafe.tsv", f"{B}/data/lentimpra_cvsafe.tsv")
    # item 7b: cnn.py-format tables for the CV pool only (lockbox rows removed, so no lockbox
    # labels), so that code/cnn.py --cv and code/eval_cv_select.py run unchanged on the cluster
    os.makedirs(f"{B}/data/processed", exist_ok=True)
    vc = pd.read_csv("data/processed/variants.tsv", sep="\t", dtype={"chrom": str})
    fc = f[f.fold >= 0]
    vc = vc.merge(fc[["study", "variant"]], on=["study", "variant"], validate="one_to_one")
    assert len(vc) == len(lab) and set(vc.split) <= {"train", "val"}
    vc.to_csv(f"{B}/data/processed/variants.tsv", sep="\t", index=False)
    fc.to_csv(f"{B}/data/processed/cv_folds.tsv", sep="\t", index=False)
    for c in CODE:
        shutil.copy(f"code/{c}", f"{B}/code/{c}")
    shutil.copy("requirements.txt", f"{B}/requirements.txt")
    for c in os.listdir("results/search"):
        if c.startswith("cfg_") or c in ("configs.json", "configs_big.json", "best_cnn.json", "best_cnn_meta.json"):
            shutil.copy(f"results/search/{c}", f"{B}/configs/{c}")
    shutil.copy("results/pretrain/encoder_lentimpra_cvsafe_cnn.pt", f"{B}/configs/encoder_lentimpra_cvsafe_cnn.pt")
    if os.path.exists("results/search/best_cnn_meta.json"):   # frozen best CNN (code/freeze_best_cnn.py)
        meta = json.load(open("results/search/best_cnn_meta.json"))
        shutil.copy(meta["cvsafe_lenti_encoder"], f"{B}/configs/encoder_lentimpra_cvsafe_best.pt")
    # output templates
    pd.DataFrame(columns=["variant", "study", "score", "delta"]).to_csv(
        f"{B}/formats/<exp>_cv<k>_seed<s>_<study>.tsv", sep="\t", index=False)
    pd.DataFrame(columns=["study", "variant", "track_id", "ref_score", "alt_score", "delta",
                          "aggregation"]).to_csv(f"{B}/formats/zs_<model>_<mode>.tsv", sep="\t", index=False)
    pd.DataFrame(columns=["track_id", "assay", "cell_type", "condition", "strand", "description"]).to_csv(
        f"{B}/formats/zs_<model>_tracks.tsv", sep="\t", index=False)
    pd.DataFrame(columns=["seq", "split", "y_<celltype>_<condition>"]).to_csv(
        f"{B}/formats/atac_windows.tsv", sep="\t", index=False)
    shutil.copy("docs/cluster_bundle_README.md", f"{B}/README.md")
    with open(f"{B}/MANIFEST_sha256.txt", "w") as out:
        for root, _, files in os.walk(B):
            for fn in sorted(files):
                p = os.path.join(root, fn)
                if fn != "MANIFEST_sha256.txt":
                    out.write(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, B)}\n")
    with tarfile.open("cluster_bundle.tar.gz", "w:gz") as t:
        t.add(B)
    print(f"variants_scoring {len(score)} rows (lockbox {int((score.fold < 0).sum())}, unlabelled); "
          f"labels_cvpool {len(lab)}; exclusion BED {len(bed)} merged windows, "
          f"{(bed.end - bed.start).sum() / 1e6:.1f} Mb")


if __name__ == "__main__":
    main()
