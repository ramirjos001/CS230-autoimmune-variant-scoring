"""Score literature (non-MPRA) variants with the CV fold-model ensembles (added 2026-12-01).

  # 1) resolve rsIDs to GRCh38 and flag overlap with the MPRA set (no model needed)
  python code/score_external_variants.py resolve LIT.tsv OUT_PREFIX
  # 2) score with trained models (5 folds x seeds averaged, like score_lockbox.py)
  python code/score_external_variants.py score OUT_PREFIX_resolved.tsv OUT_PREFIX \
      --exps single_T_srch_k7_deep6 single_B_srch_k7_deep6 [--seeds 0 1 2] [--borzoi NPZ]

LIT.tsv needs at least: rsid, risk_allele, other_allele (other columns are carried through).
resolve: GRCh38 position and alleles from the Ensembl REST API (POST /variation/homo_sapiens;
public, sends only rsIDs). Keeps SNVs whose risk/other alleles match the Ensembl alleles on the
forward strand, or after complementing (then marked strand_flipped). Overlap flags against
data/variants_scoring.tsv (CV pool + lockbox; NO labels):
  in_mpra      same hg38 position as an MPRA variant (either library)
  near_mpra_kb distance to the nearest MPRA variant (kb); < 50 kb = same locus group in our CV
score: builds the oligo exactly like the MPRA libraries (hg38 forward strand; T: 200 bp,
variant at index 99; B: 150 bp, variant at index 75), uses the oligo of the library the model
was trained on, and reports delta = a(risk) - a(other) (risk allele as "alt"), averaged over
all fold models and seeds. Positive = the model predicts higher reporter activity for the
risk allele. Borzoi-input models need --borzoi with ref3/alt3 embeddings keyed by
(study, variant) where variant = rsid and ref/alt = other/risk.
"""
import argparse
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
COMP = str.maketrans("ACGT", "TGCA")
OLIGO = {"T": (200, 99), "B": (150, 75)}


def ensembl(rsids):
    out = {}
    for i in range(0, len(rsids), 150):
        body = json.dumps({"ids": rsids[i:i + 150]}).encode()
        req = urllib.request.Request("https://rest.ensembl.org/variation/homo_sapiens", data=body,
                                     headers={"Content-Type": "application/json",
                                              "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            out.update(json.load(r))
    return out


def allele(x):
    """'T' -> 'T'; 'A (T on GRCh38 + strand)' -> 'T' (the stated forward-strand base wins)."""
    import re
    m = re.search(r"\b([ACGT]) on (?:GRCh38 )?\+ strand", x, re.I)
    if m:
        return m.group(1).upper()
    m = re.match(r"\s*([ACGTacgt])\b", x)
    return m.group(1).upper() if m else x.strip().upper()


def resolve(a):
    lit = pd.read_csv(a.lit, sep="\t", dtype=str).fillna("")
    lit["rsid"] = lit.rsid.str.strip()
    E = ensembl(sorted(set(lit.rsid)))
    from twobit import TwoBit
    g = TwoBit(a.genome)
    rows = []
    for r in lit.to_dict("records"):
        e = E.get(r["rsid"])
        rec = dict(r, chrom="", pos_hg38="", ref="", alt="", ens_alleles="", strand_flipped="",
                   status="")
        maps = [m for m in (e or {}).get("mappings", [])
                if m.get("assembly_name") == "GRCh38" and str(m.get("seq_region_name", "")).isalnum()
                and len(str(m.get("seq_region_name"))) <= 2]
        if not maps:
            rec["status"] = "not found in Ensembl GRCh38"; rows.append(rec); continue
        m = maps[0]
        al = m["allele_string"].split("/")
        rec.update(chrom="chr" + str(m["seq_region_name"]), pos_hg38=int(m["start"]),
                   ens_alleles=m["allele_string"])
        if m["start"] != m["end"] or any(len(x) != 1 for x in al):
            rec["status"] = "not an SNV"; rows.append(rec); continue
        risk, oth = allele(r["risk_allele"]), allele(r["other_allele"])
        flip = False
        if not ({risk, oth} <= set(al)):
            if {risk.translate(COMP), oth.translate(COMP)} <= set(al) and len(risk) == len(oth) == 1:
                risk, oth, flip = risk.translate(COMP), oth.translate(COMP), True
            else:
                rec["status"] = f"alleles {r['risk_allele']}/{r['other_allele']} not in {m['allele_string']}"
                rows.append(rec); continue
        gref = g.fetch(rec["chrom"], rec["pos_hg38"] - 1, rec["pos_hg38"]).upper()
        if gref not in (risk, oth) and not flip and gref in (risk.translate(COMP), oth.translate(COMP)) \
                and {risk.translate(COMP), oth.translate(COMP)} <= set(al):
            risk, oth, flip = risk.translate(COMP), oth.translate(COMP), True   # alleles given on the gene's minus strand
        if gref not in (risk, oth):
            rec["status"] = f"hg38 base {gref} is neither allele"; rows.append(rec); continue
        rec.update(ref=oth, alt=risk, strand_flipped=flip, status="ok")   # alt = risk allele
        rows.append(rec)
    d = pd.DataFrame(rows)
    v = pd.read_csv("data/variants_scoring.tsv", sep="\t", usecols=["study", "variant", "chrom", "pos_hg38"])
    ok = d.status == "ok"
    d["in_mpra"] = ""; d["mpra_ids"] = ""; d["near_mpra_kb"] = ""
    for i in d.index[ok]:
        c, p = d.at[i, "chrom"], int(d.at[i, "pos_hg38"])
        vc = v[v.chrom == c]
        hit = vc[vc.pos_hg38 == p]
        d.at[i, "in_mpra"] = bool(len(hit)) or d.at[i, "rsid"] in set(v.variant)
        d.at[i, "mpra_ids"] = ";".join(f"{s}:{x}" for s, x in zip(hit.study, hit.variant))
        d.at[i, "near_mpra_kb"] = round(float(np.abs(vc.pos_hg38 - p).min()) / 1000, 1) if len(vc) else ""
    d.to_csv(a.out + "_resolved.tsv", sep="\t", index=False)
    print(d.status.value_counts().to_string())
    print(f"ok {int(ok.sum())}; in MPRA set {int((d.in_mpra == True).sum())}; "
          f"not in MPRA but < 50 kb {int(((d.in_mpra == False) & (pd.to_numeric(d.near_mpra_kb, errors='coerce') < 50)).sum())}")


def score(a):
    import torch
    from cnn import PairedCNN, encode, predict, load_borzoi, fill_missing_borzoi
    from score_lockbox import split_exp, lookup_arch, guess_cfg
    from twobit import TwoBit
    d = pd.read_csv(a.resolved, sep="\t", dtype={"chrom": str})
    keep = (d.status == "ok") & ((d.in_mpra.astype(str) != "True") | a.include_mpra)
    d = d[keep].reset_index(drop=True)
    assert len(d), "no variants left to score"

    g = TwoBit(a.genome)
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    res = d[["rsid", "chrom", "pos_hg38", "ref", "alt"]].copy()
    for exp in a.exps:
        base, tag = split_exp(exp)
        lib = base[-1]
        n, c = OLIGO[lib]
        R, A = [], []
        for r in d.itertuples():
            p0 = int(r.pos_hg38) - 1
            w = g.fetch(r.chrom, p0 - c, p0 - c + n).upper()
            assert w[c] in (r.ref, r.alt)
            R.append(w[:c] + r.ref + w[c + 1:]); A.append(w[:c] + r.alt + w[c + 1:])
        t = dict(xr=torch.tensor(encode(R, c)), xa=torch.tensor(encode(A, c)),
                 study=torch.zeros(len(d), dtype=torch.long))
        arch = lookup_arch(exp)[0] or "cnn"
        cfg = a.arch_cfg or guess_cfg(tag)
        D = []
        for s in a.seeds:
            for k in range(5):
                sd = torch.load(f"results/models/{exp}_cv{k}_seed{s}.pt", map_location="cpu")
                bz = dict(bz_dim=sd["bz_mu"].numel(), bz_proj=sd["bz_proj.weight"].shape[0],
                          no_seq="no_seq_flag" in sd) if "bz_proj.weight" in sd else {}
                if bz and "br" not in t:
                    assert a.borzoi, f"{exp} needs --borzoi"
                    t["br"], t["ba"] = load_borzoi(a.borzoi, d.assign(study=lib, variant=d.rsid), "3")
                    t["bz_ok"] = ~torch.isnan(t["br"]).any(1)
                m = PairedCNN(1, arch=arch, cfg=cfg, **bz)
                m.load_state_dict(sd); m.to(dev)
                if bz:
                    fill_missing_borzoi(m, t)
                D.append(predict(m, t, np.arange(len(d)), lambda x: torch.zeros_like(x), dev)[1])
        res[f"delta_{exp}"] = np.mean(D, 0)
        print(f"{exp}: {len(D)} fold models, oligo {lib} ({n} bp @ {c})", flush=True)
        for k in ("br", "ba", "bz_ok"):
            t.pop(k, None)
    res.to_csv(a.out + "_scores.tsv", sep="\t", index=False)
    print("wrote", a.out + "_scores.tsv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("resolve"); r.add_argument("lit"); r.add_argument("out")
    s = sp.add_parser("score"); s.add_argument("resolved"); s.add_argument("out")
    s.add_argument("--exps", nargs="+", required=True)
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument("--borzoi", default="")
    s.add_argument("--arch_cfg", default="")
    s.add_argument("--include_mpra", action="store_true", help="also score MPRA-set variants (testing only)")
    for p in (r, s):
        p.add_argument("--genome", default="data/raw_atac/hg38.2bit")
    a = ap.parse_args()
    resolve(a) if a.cmd == "resolve" else score(a)
