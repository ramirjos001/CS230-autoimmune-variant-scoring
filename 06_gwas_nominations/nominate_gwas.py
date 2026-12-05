"""Nominate candidate causal regulatory variants in autoimmune GWAS regions that our MPRA
libraries never covered (added 2026-12-02; user choice "option 2"; MODELS_AND_TRAINING.md).

Rules below were fixed before any variant was scored.

  # 1) lead SNPs from the GWAS Catalog (run where the catalog TSV is; prints counts)
  python code/nominate_gwas.py leads CATALOG_TSV OUT_DIR
  # 2) LD proxies (Ensembl REST, 1000 Genomes phase 3 EUR, r2 >= 0.8, +-500 kb) + allele/consequence
  #    checks against hg38 -> OUT_DIR/candidates.tsv (study, variant, chrom, pos_hg38, ref, alt, ...)
  python code/nominate_gwas.py proxies OUT_DIR --genome hg38.2bit
  # 3) Borzoi embeddings for the candidates (code/zs_borzoi.py, AWS), then score with the trained
  #    models, per fold model, plus calibration against the CV out-of-fold predictions
  python code/nominate_gwas.py score OUT_DIR --borzoi EMB.npz --exps single_T_k7_borzoi ...
  # 4) rank within locus and write the nomination table
  python code/nominate_gwas.py rank OUT_DIR

Selection rules
- Traits: an association qualifies if one of its MAPPED_TRAIT entries is in DISEASES (30 autoimmune
  diseases; measurement / age-of-onset / interaction traits excluded).
- Lead SNPs: p <= 5e-8, a single rsID, GRCh38 position on chr1-22 or X, outside the extended MHC
  (chr6:28,510,120-33,480,577), and > 250 kb from every variant in either MPRA library (CV pool and
  lockbox), i.e. regions the libraries never covered.
- Loci: leads merged by single linkage at 250 kb (per chromosome).
- Candidates: each lead plus its proxies with r2 >= 0.8 in 1000G phase 3 EUR (Ensembl /ld, window
  500 kb). Kept if: SNV on GRCh38, the hg38 base equals the Ensembl reference allele,
  > 250 kb from every MPRA variant, and not coding/splice (VEP most-severe consequence not in
  CODING). ref = hg38 base, alt = the other allele. Amended 2026-12-02 22:30 UTC, before any
  candidate was scored: dbSNP often lists extra rare alleles for a common SNP (e.g. C/A/T), and
  dropping those removed 446 of 839 leads. For such SNVs alt = the GWAS risk allele for a lead (if
  it is a non-reference allele), else the 1000 Genomes global minor allele (Ensembl minor_allele)
  if it is a non-reference allele, else the variant is dropped (column alt_rule records which). For lead SNPs the GWAS risk allele is recorded
  (risk_is_alt); for proxies the risk allele is unknown (no phase), so effects are alt vs ref.
- Only rsIDs are sent to Ensembl.

Scoring and ranking rules (fixed before scoring)
- Models: the Borzoi-embedding model `single_{T,B}_k7_borzoi` is the primary model (user choice;
  best pre-planned row). Checks: `single_{T,B}_k7bz_bzonly` (Borzoi only, no sequence branch) and
  `single_{T,B}_srch_k7_deep6` (sequence only); for T also the fixed 50/50 k7_deep6 + ChromBPNet
  average. Each model's library oligo is built from hg38 like the MPRA oligos (T 200 bp, variant at
  99; B 150 bp at 75); ref vs alt.
- Every fold model (mean over its 3 seeds) is scored separately. A new variant's value is placed
  in the distribution of that fold model's own out-of-fold CV predictions (same library):
  pct_abs = percentile of |delta|, pct_score = percentile of the emVar score, z = delta / sd;
  then averaged over the 5 fold models. So "pct_abs 99" means: larger than 99% of the predictions
  the same model made for held-out MPRA variants.
- Calibration (CV labels only, never the lockbox): among CV variants whose out-of-fold pct_abs is
  in the top 10 / 5 / 2 / 1 %, the fraction that are emVars, vs the base rate (calibration.tsv).
- Nomination score = max over the T and B Borzoi models of pct_abs. Per locus, candidates are
  ranked by it. A candidate is a "strong" nomination if its nomination score >= 99 AND, in the same
  library, the Borzoi-only model gives pct_abs >= 90 with the same sign of delta.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DISEASES = {
    "type 1 diabetes mellitus", "latent autoimmune diabetes in adults",
    "rheumatoid arthritis", "ACPA-positive rheumatoid arthritis", "ACPA-negative rheumatoid arthritis",
    "systemic lupus erythematosus", "lupus nephritis", "cutaneous lupus erythematosus",
    "multiple sclerosis", "inflammatory bowel disease", "Crohn disease", "ulcerative colitis",
    "celiac disease", "psoriasis", "psoriasis vulgaris", "psoriatic arthritis", "ankylosing spondylitis",
    "autoimmune thyroid disease", "Hashimoto thyroiditis", "Graves disease",
    "primary biliary cholangitis", "sclerosing cholangitis", "systemic sclerosis", "limited scleroderma",
    "diffuse scleroderma", "juvenile idiopathic arthritis", "systemic-onset juvenile idiopathic arthritis",
    "oligoarticular juvenile idiopathic arthritis", "rheumatoid factor-negative juvenile idiopathic arthritis",
    "Sjogren syndrome", "vitiligo", "alopecia areata", "myasthenia gravis", "adult-onset myasthenia gravis",
    "autoimmune hepatitis", "autoimmune thrombocytopenic purpura", "autoimmune disease",
}
EXCLUDE_RX = r"measurement|age of onset|interaction"
MHC = ("chr6", 28_510_120, 33_480_577)
GAP = 250_000
CODING = {"missense_variant", "synonymous_variant", "stop_gained", "stop_lost", "start_lost",
          "frameshift_variant", "inframe_insertion", "inframe_deletion", "splice_acceptor_variant",
          "splice_donor_variant", "splice_region_variant", "splice_donor_5th_base_variant",
          "splice_donor_region_variant", "splice_polypyrimidine_tract_variant", "coding_sequence_variant",
          "protein_altering_variant", "incomplete_terminal_codon_variant", "stop_retained_variant",
          "start_retained_variant"}
POP = "1000GENOMES:phase_3:EUR"
ENS = "https://rest.ensembl.org"


def mpra_positions():
    v = pd.read_csv("data/variants_scoring.tsv", sep="\t", usecols=["chrom", "pos_hg38"])
    return {c: np.sort(g.pos_hg38.to_numpy()) for c, g in v.groupby("chrom")}


def nearest(P, chrom, pos):
    a = P.get(chrom)
    if a is None or not len(a):
        return np.inf
    i = np.searchsorted(a, pos)
    return min(abs(a[j] - pos) for j in (i - 1, i) if 0 <= j < len(a))


def leads(a):
    cols = ["MAPPED_TRAIT", "SNPS", "CHR_ID", "CHR_POS", "P-VALUE", "STRONGEST SNP-RISK ALLELE",
            "CONTEXT", "PUBMEDID", "STUDY ACCESSION", "MAPPED_GENE", "OR or BETA", "DISEASE/TRAIT"]
    d = pd.read_csv(a.catalog, sep="\t", usecols=cols, dtype=str, low_memory=False)
    print(f"catalog rows {len(d):,}")
    tr = d.MAPPED_TRAIT.fillna("")
    hit = tr.apply(lambda s: any(x.strip() in DISEASES for x in re.split(r", (?=[A-Za-z])", s)))
    d = d[hit & ~tr.str.contains(EXCLUDE_RX, case=False)].copy()
    print(f"autoimmune associations {len(d):,}")
    os.makedirs(a.out, exist_ok=True)
    d.to_csv(os.path.join(a.out, "autoimmune_associations.tsv.gz"), sep="\t", index=False)
    d["p"] = pd.to_numeric(d["P-VALUE"], errors="coerce")
    d = d[(d.p <= 5e-8) & d.SNPS.str.fullmatch(r"rs\d+", na=False) & d.CHR_ID.isin([*map(str, range(1, 23)), "X"])
          & d.CHR_POS.str.fullmatch(r"\d+", na=False)]
    d["chrom"] = "chr" + d.CHR_ID
    d["pos_hg38"] = d.CHR_POS.astype(int)
    d["risk"] = d["STRONGEST SNP-RISK ALLELE"].str.extract(r"-([ACGT])$", expand=False)
    print(f"genome-wide significant single-SNP associations {len(d):,}, rsIDs {d.SNPS.nunique():,}")
    g = d.groupby("SNPS").agg(chrom=("chrom", "first"), pos_hg38=("pos_hg38", "first"), p_min=("p", "min"),
                              traits=("MAPPED_TRAIT", lambda x: "; ".join(sorted(set(x)))),
                              risk_alleles=("risk", lambda x: "/".join(sorted(set(x.dropna())))),
                              n_assoc=("p", "size"), pubmeds=("PUBMEDID", lambda x: ";".join(sorted(set(x)))),
                              gene=("MAPPED_GENE", "first"), context=("CONTEXT", "first")).reset_index()
    g = g.rename(columns={"SNPS": "rsid"})
    mhc = (g.chrom == MHC[0]) & g.pos_hg38.between(MHC[1], MHC[2])
    P = mpra_positions()
    g["dist_mpra_kb"] = [nearest(P, c, p) / 1000 for c, p in zip(g.chrom, g.pos_hg38)]
    far = g.dist_mpra_kb > GAP / 1000
    print(f"unique lead rsIDs {len(g):,}; in MHC {int(mhc.sum())}; within {GAP // 1000} kb of an MPRA "
          f"variant {int((~far & ~mhc).sum())}; kept (uncovered regions) {int((far & ~mhc).sum())}")
    g = g[far & ~mhc].sort_values(["chrom", "pos_hg38"]).reset_index(drop=True)
    loc, k = [], -1
    for i, r in g.iterrows():
        if i == 0 or r.chrom != g.chrom[i - 1] or r.pos_hg38 - g.pos_hg38[i - 1] > GAP:
            k += 1
        loc.append(k)
    g["locus"] = [f"L{x:04d}" for x in loc]
    g.to_csv(os.path.join(a.out, "leads.tsv"), sep="\t", index=False)
    print(f"loci {g.locus.nunique()}; leads per locus median {g.groupby('locus').size().median():.0f}")


def get(url, tries=6):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            time.sleep(2 + 3 * t)
        except Exception:
            time.sleep(2 + 3 * t)
    raise RuntimeError(f"failed: {url}")


def post_variation(ids, cache=None):
    """Ensembl /variation POST in batches of 200, 3 at a time; each batch is appended to `cache`
    (jsonl) as it arrives so an interrupted run resumes."""
    from concurrent.futures import ThreadPoolExecutor

    def one(chunk):
        body = json.dumps({"ids": chunk}).encode()
        for t in range(6):
            try:
                req = urllib.request.Request(f"{ENS}/variation/homo_sapiens", data=body,
                                             headers={"Content-Type": "application/json", "Accept": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    return json.load(r)
            except Exception:
                time.sleep(3 + 5 * t)
        raise RuntimeError("Ensembl /variation POST failed")

    out = {}
    chunks = [ids[i:i + 200] for i in range(0, len(ids), 200)]
    with ThreadPoolExecutor(3) as ex:
        for n, res in enumerate(ex.map(one, chunks)):
            out.update(res)
            if cache:
                with open(cache, "a") as f:
                    f.write(json.dumps(res) + "\n")
            print(f"  variation batch {n + 1}/{len(chunks)}", flush=True)
    return out


def proxies(a):
    L = pd.read_csv(os.path.join(a.out, "leads.tsv"), sep="\t")
    cache = os.path.join(a.out, "ld_cache.jsonl")
    done = {}
    if os.path.exists(cache):
        for line in open(cache):
            x = json.loads(line); done[x["rsid"]] = x["ld"]
    with open(cache, "a") as f:
        for n, rs in enumerate(L.rsid):
            if rs in done:
                continue
            ld = get(f"{ENS}/ld/human/{rs}/{POP}?r2=0.8;window_size=500;content-type=application/json") or []
            done[rs] = [(x["variation2"], float(x["r2"])) for x in ld if x.get("variation2")]
            f.write(json.dumps({"rsid": rs, "ld": done[rs]}) + "\n"); f.flush()
            time.sleep(0.07)
            if n % 100 == 0:
                print(f"  LD {n}/{len(L)}", flush=True)
    rows = []
    for r in L.itertuples():
        rows.append(dict(rsid=r.rsid, lead=r.rsid, locus=r.locus, r2=1.0, is_lead=True))
        for v, r2 in done.get(r.rsid, []):
            rows.append(dict(rsid=v, lead=r.rsid, locus=r.locus, r2=r2, is_lead=False))
    C = pd.DataFrame(rows).sort_values(["rsid", "is_lead", "r2"], ascending=[True, False, False])
    C = C.groupby("rsid").agg(locus=("locus", "first"), lead=("lead", "first"), r2=("r2", "max"),
                              is_lead=("is_lead", "max"), n_leads=("lead", "nunique")).reset_index()
    print(f"leads {len(L)}; leads with no LD data {sum(1 for x in L.rsid if not done.get(x))}; "
          f"candidate rsIDs {len(C):,}", flush=True)
    vc = os.path.join(a.out, "variation_cache.jsonl")
    E = {}
    if os.path.exists(vc):
        for line in open(vc):
            E.update(json.loads(line))
    miss = sorted(set(C.rsid) - set(E))
    if miss:
        E.update(post_variation(miss, vc))
    from twobit import TwoBit
    g = TwoBit(a.genome)
    P = mpra_positions()
    risk = dict(zip(L.rsid, L.risk_alleles.fillna("")))
    out, why = [], {}
    for r in C.itertuples():
        e = E.get(r.rsid)
        maps = [m for m in (e or {}).get("mappings", []) if m.get("assembly_name") == "GRCh38"
                and str(m.get("seq_region_name")) in [*map(str, range(1, 23)), "X"]]
        if not maps:
            why[r.rsid] = "no GRCh38 primary mapping"; continue
        m = maps[0]
        al = m["allele_string"].split("/")
        if len(al) < 2 or any(len(x) != 1 or x not in "ACGT" for x in al) or m["start"] != m["end"]:
            why[r.rsid] = "not an SNV (indel or other)"; continue
        rk = risk.get(r.rsid, "") if r.is_lead else ""
        if len(al) == 2:
            alt, rule = al[1], "biallelic"
        elif len(rk) == 1 and rk in al[1:]:
            alt, rule = rk, "risk_allele"
        elif e.get("minor_allele") in al[1:]:
            alt, rule = e["minor_allele"], "minor_allele"
        else:
            why[r.rsid] = "multi-allelic SNV, alt allele undetermined"; continue
        chrom, pos = "chr" + str(m["seq_region_name"]), int(m["start"])
        if g.fetch(chrom, pos - 1, pos).upper() != al[0]:
            why[r.rsid] = "hg38 base != Ensembl ref"; continue
        if nearest(P, chrom, pos) <= GAP:
            why[r.rsid] = f"within {GAP // 1000} kb of an MPRA variant"; continue
        if chrom == MHC[0] and MHC[1] <= pos <= MHC[2]:
            why[r.rsid] = "MHC"; continue
        csq = e.get("most_severe_consequence", "")
        if csq in CODING:
            why[r.rsid] = f"coding/splice ({csq})"; continue
        out.append(dict(study="N", variant=r.rsid, chrom=chrom, pos_hg38=pos, ref=al[0], alt=alt,
                        alt_rule=rule, n_alleles=len(al),
                        locus=r.locus, lead=r.lead, r2=r.r2, is_lead=r.is_lead, n_leads=r.n_leads,
                        consequence=csq, risk_allele=rk,
                        risk_is_alt=("" if len(rk) != 1 else rk == alt) if rk else ""))
    D = pd.DataFrame(out).sort_values(["chrom", "pos_hg38"]).reset_index(drop=True)
    D.to_csv(os.path.join(a.out, "candidates.tsv"), sep="\t", index=False)
    pd.Series(why, name="reason").rename_axis("rsid").reset_index().to_csv(
        os.path.join(a.out, "candidates_dropped.tsv"), sep="\t", index=False)
    print(pd.Series(why).value_counts().to_string())
    print(D.alt_rule.value_counts().to_string())
    print(f"candidates kept {len(D):,} in {D.locus.nunique()} loci ({int(D.is_lead.sum())} leads)")


OLIGO = {"T": (200, 99), "B": (150, 75)}
EXPS = ["single_T_k7_borzoi", "single_B_k7_borzoi", "single_T_k7bz_bzonly", "single_B_k7bz_bzonly",
        "single_T_srch_k7_deep6", "single_B_srch_k7_deep6"]


def cv_ref(exp, lib, k, seeds=(0, 1, 2)):
    """Out-of-fold CV predictions of fold model k (mean over seeds), own library."""
    fs = [pd.read_csv(f"results/cnn/{exp}_cv{k}_seed{s}_{lib}.tsv", sep="\t").set_index("variant")
          for s in seeds]
    # 2026-12-04 fix: align every seed to seed 0's row order by variant ID (bit-identical when the
    # files are already aligned), instead of averaging by row position.
    idx = fs[0].index
    for s, f in zip(seeds, fs):
        if not f.index.is_unique:
            raise ValueError(f"{exp} fold {k} seed {s}: duplicated variant IDs")
        if set(f.index) != set(idx):
            raise ValueError(f"{exp} fold {k} seed {s}: variant set differs from seed {seeds[0]}")
    fs = [f.loc[idx] for f in fs]
    return pd.DataFrame({"score": np.mean([f.score for f in fs], 0), "delta": np.mean([f.delta for f in fs], 0)},
                        index=idx)


def pct(ref, x):
    r = np.sort(np.asarray(ref))
    return 100.0 * np.searchsorted(r, x, side="right") / len(r)


def score(a):
    import torch
    from cnn import PairedCNN, encode, predict, load_borzoi, fill_missing_borzoi
    from twobit import TwoBit
    D = pd.read_csv(os.path.join(a.out, "candidates.tsv"), sep="\t")
    g = TwoBit(a.genome)
    cfg = json.load(open("configs/cfg_k7_deep6.json"))
    dev = torch.device(a.device)
    res = D[["variant", "chrom", "pos_hg38", "ref", "alt", "locus"]].copy()
    cal = []
    lab = pd.read_csv("data/labels_cvpool.tsv", sep="\t")
    for exp in a.exps:
        lib = exp.split("_")[1]
        n, c = OLIGO[lib]
        R, A = [], []
        for r in D.itertuples():
            p0 = int(r.pos_hg38) - 1
            w = g.fetch(r.chrom, p0 - c, p0 - c + n).upper()
            assert len(w) == n and w[c] == r.ref, (r.variant, w[c] if len(w) > c else "")
            R.append(w[:c] + r.ref + w[c + 1:]); A.append(w[:c] + r.alt + w[c + 1:])
        t = dict(xr=torch.tensor(encode(R, c)), xa=torch.tensor(encode(A, c)),
                 study=torch.zeros(len(D), dtype=torch.long))
        P = {m: [] for m in ("delta", "score", "z", "pct_abs", "pct_score")}
        oof = []
        for k in a.folds:
            Dk, Sk = [], []
            for s in a.seeds:
                sd = torch.load(f"results/models/{exp}_cv{k}_seed{s}.pt", map_location="cpu", weights_only=True)
                bz = dict(bz_dim=sd["bz_mu"].numel(), bz_proj=sd["bz_proj.weight"].shape[0],
                          no_seq="no_seq_flag" in sd) if "bz_mu" in sd else {}
                if bz and "br" not in t:
                    t["br"], t["ba"] = load_borzoi(a.borzoi, D.assign(study="N"), "3")
                    t["bz_ok"] = ~torch.isnan(t["br"]).any(1)
                    assert bool(t["bz_ok"].all()), "candidates without a Borzoi embedding"
                m = PairedCNN(1, arch="cnnx", cfg=cfg, **bz)
                m.load_state_dict(sd); m.eval(); m.to(dev)
                sc, dl = predict(m, t, np.arange(len(D)), lambda x: torch.zeros_like(x), dev)
                Dk.append(dl); Sk.append(sc)
            dk, sk = np.mean(Dk, 0), np.mean(Sk, 0)
            ref = cv_ref(exp, lib, k, a.seeds)
            P["delta"].append(dk); P["score"].append(sk)
            P["z"].append(dk / ref.delta.std())
            P["pct_abs"].append(pct(ref.delta.abs(), np.abs(dk)))
            P["pct_score"].append(pct(ref.score, sk))
            oof.append(ref.assign(pct_abs=pct(ref.delta.abs(), ref.delta.abs().to_numpy()), fold=k))
        for mname, v in P.items():
            res[f"{mname}_{exp}"] = np.mean(v, 0)
        res[f"fold_sd_delta_{exp}"] = np.std(P["delta"], 0)
        O = pd.concat(oof).join(lab[lab.study == lib].set_index("variant")[["label"]])
        base = O.label.mean()
        for top in (10, 5, 2, 1):
            x = O[O.pct_abs >= 100 - top]
            cal.append(dict(exp=exp, library=lib, top_pct=top, n=len(x), emvars=int(x.label.sum()),
                            emvar_rate=x.label.mean(), base_rate=base, enrichment=x.label.mean() / base))
        for k_ in ("br", "ba", "bz_ok"):
            t.pop(k_, None)
        print(f"{exp}: scored {len(D)} candidates with {len(a.folds)} fold models x {len(a.seeds)} seeds", flush=True)
    res.to_csv(os.path.join(a.out, "scores.tsv"), sep="\t", index=False)
    pd.DataFrame(cal).to_csv(os.path.join(a.out, "calibration.tsv"), sep="\t", index=False)
    print(pd.DataFrame(cal).round(3).to_string(index=False))


def enscheck(a):
    """Check model: the fixed 50/50 average of k7_deep6 and zero-shot ChromBPNet (ens_<L>_k7_cbpzs),
    computed for the candidates exactly as code/ensemble_zs.py does for held-out files (per fold
    and seed: delta_cnn / sd + ChromBPNet mean / sd, with the sds of that fold's CV file), then
    placed in that fold's CV distribution like score()."""
    import torch
    from cnn import PairedCNN, encode, predict
    from twobit import TwoBit
    D = pd.read_csv(os.path.join(a.out, "candidates.tsv"), sep="\t")
    G = pd.read_csv(a.cbp, sep="\t").pivot_table(index="variant", columns="track_id", values="delta")
    G = G.reindex(D.variant)
    assert G.notna().all().all(), "candidates without ChromBPNet scores"
    cv = pd.read_csv("results/zs_chrombpnet/zs_chrombpnet_genomic.tsv.gz", sep="\t")
    v = pd.read_csv("data/variants_scoring.tsv", sep="\t", usecols=["study", "variant", "fold"])
    W = cv.pivot_table(index=["study", "variant"], columns="track_id", values="delta").reset_index().merge(
        v, on=["study", "variant"])
    g = TwoBit(a.genome)
    cfg = json.load(open("configs/cfg_k7_deep6.json"))
    lab = pd.read_csv("data/labels_cvpool.tsv", sep="\t")
    out = D[["variant"]].copy()
    cal = []
    for lib in ("T", "B"):
        tr = ["cbp_cd4_logfc", "cbp_gm12878_logfc"]
        sd_tr = W[(W.study == lib) & (W.fold >= 0)][tr].std(ddof=0)
        zs_new = np.mean([G[t].to_numpy() / sd_tr[t] for t in tr], 0)
        n, c = OLIGO[lib]
        R, A = [], []
        for r in D.itertuples():
            p0 = int(r.pos_hg38) - 1
            w = g.fetch(r.chrom, p0 - c, p0 - c + n).upper()
            assert w[c] == r.ref
            R.append(w[:c] + r.ref + w[c + 1:]); A.append(w[:c] + r.alt + w[c + 1:])
        t = dict(xr=torch.tensor(encode(R, c)), xa=torch.tensor(encode(A, c)),
                 study=torch.zeros(len(D), dtype=torch.long))
        exp = f"single_{lib}_srch_k7_deep6"
        PA, oof, EM = [], [], []
        for k in a.folds:
            zsf = pd.read_csv(f"results/cnn/zs_chrombpnet_genomic_mean_cv{k}_seed0_{lib}.tsv", sep="\t")
            E, Rf = [], []
            for s in (0, 1, 2):
                sd = torch.load(f"results/models/{exp}_cv{k}_seed{s}.pt", map_location="cpu", weights_only=True)
                m = PairedCNN(1, arch="cnnx", cfg=cfg); m.load_state_dict(sd); m.eval(); m.to(a.device)
                dl = predict(m, t, np.arange(len(D)), lambda x: torch.zeros_like(x), torch.device(a.device))[1]
                cf = pd.read_csv(f"results/cnn/{exp}_cv{k}_seed{s}_{lib}.tsv", sep="\t")
                E.append(0.5 * dl / cf.delta.std() + 0.5 * zs_new / zsf.delta.std())
                Rf.append(pd.read_csv(f"results/cnn/ens_{lib}_k7_cbpzs_cv{k}_seed{s}_{lib}.tsv", sep="\t")
                          .set_index("variant").delta)
            e, ref = np.mean(E, 0), pd.concat(Rf, axis=1).mean(1)
            PA.append(pct(ref.abs(), np.abs(e))); EM.append(e)
            oof.append(pd.DataFrame({"pct_abs": pct(ref.abs(), ref.abs().to_numpy())}, index=ref.index))
        out[f"pct_abs_ens_{lib}_k7_cbpzs"] = np.mean(PA, 0)
        out[f"zs_chrombpnet_mean_{lib}"] = zs_new
        out[f"delta_ens_{lib}_k7_cbpzs"] = np.mean(EM, 0)
        O = pd.concat(oof).join(lab[lab.study == lib].set_index("variant")[["label"]])
        for top in (10, 5, 2, 1):
            x = O[O.pct_abs >= 100 - top]
            cal.append(dict(exp=f"ens_{lib}_k7_cbpzs", library=lib, top_pct=top, n=len(x), emvars=int(x.label.sum()),
                            emvar_rate=x.label.mean(), base_rate=O.label.mean(),
                            enrichment=x.label.mean() / O.label.mean()))
        print(f"ens_{lib}_k7_cbpzs: scored {len(D)} candidates", flush=True)
    out.to_csv(os.path.join(a.out, "scores_ens.tsv"), sep="\t", index=False)
    pd.DataFrame(cal).to_csv(os.path.join(a.out, "calibration_ens.tsv"), sep="\t", index=False)
    print(pd.DataFrame(cal).round(3).to_string(index=False))


def rank(a):
    D = pd.read_csv(os.path.join(a.out, "candidates.tsv"), sep="\t")
    S = pd.read_csv(os.path.join(a.out, "scores.tsv"), sep="\t")
    L = pd.read_csv(os.path.join(a.out, "leads.tsv"), sep="\t")
    X = D.merge(S.drop(columns=["chrom", "pos_hg38", "ref", "alt", "locus"]), on="variant")
    fe = os.path.join(a.out, "scores_ens.tsv")
    if os.path.exists(fe):
        X = X.merge(pd.read_csv(fe, sep="\t"), on="variant")
    bt, bb = X["pct_abs_single_T_k7_borzoi"], X["pct_abs_single_B_k7_borzoi"]
    X["nom_score"] = np.maximum(bt, bb)
    X["nom_library"] = np.where(bt >= bb, "T", "B")
    agree = []
    for r in X.itertuples():
        lib = r.nom_library
        d_main = getattr(r, f"delta_single_{lib}_k7_borzoi")
        d_bz = getattr(r, f"delta_single_{lib}_k7bz_bzonly")
        p_bz = getattr(r, f"pct_abs_single_{lib}_k7bz_bzonly")
        agree.append(bool(p_bz >= 90 and np.sign(d_bz) == np.sign(d_main)))
    X["bzonly_agrees"] = agree
    X["strong"] = (X.nom_score >= 99) & X.bzonly_agrees
    X["rank_in_locus"] = X.groupby("locus").nom_score.rank(ascending=False, method="first").astype(int)
    X["n_in_locus"] = X.groupby("locus").variant.transform("size")
    li = L.groupby("locus").agg(locus_traits=("traits", lambda x: "; ".join(sorted(set("; ".join(x).split("; "))))),
                                locus_gene=("gene", "first"), locus_p=("p_min", "min"),
                                locus_leads=("rsid", lambda x: ",".join(x))).reset_index()
    X = X.merge(li, on="locus").sort_values(["strong", "nom_score"], ascending=False)
    X.to_csv(os.path.join(a.out, "nominations_all.tsv"), sep="\t", index=False)
    top = X[X.rank_in_locus == 1].sort_values(["strong", "nom_score"], ascending=False)
    top.to_csv(os.path.join(a.out, "nominations_top_per_locus.tsv"), sep="\t", index=False)
    print(f"candidates {len(X)}, loci {X.locus.nunique()}; strong nominations {int(X.strong.sum())} "
          f"in {X[X.strong].locus.nunique()} loci")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("leads"); s.add_argument("catalog"); s.add_argument("out")
    s = sp.add_parser("proxies"); s.add_argument("out"); s.add_argument("--genome", default="data/raw_atac/hg38.2bit")
    s = sp.add_parser("score"); s.add_argument("out"); s.add_argument("--borzoi", required=True)
    s.add_argument("--exps", nargs="+", default=EXPS); s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="testing only")
    s.add_argument("--genome", default="data/raw_atac/hg38.2bit")
    s.add_argument("--device", default="cpu", help="cpu or mps (same deltas to ~1e-6, ~20x faster)")
    s = sp.add_parser("enscheck"); s.add_argument("out"); s.add_argument("--cbp", required=True)
    s.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="testing only")
    s.add_argument("--genome", default="data/raw_atac/hg38.2bit")
    s.add_argument("--device", default="cpu", help="cpu or mps")
    s = sp.add_parser("rank"); s.add_argument("out")
    a = ap.parse_args()
    {"leads": leads, "proxies": proxies, "score": score, "enscheck": enscheck, "rank": rank}[a.cmd](a)
