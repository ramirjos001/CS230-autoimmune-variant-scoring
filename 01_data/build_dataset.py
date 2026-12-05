"""Build harmonized SNV datasets for the T-cell (Ho et al. 2025) and B-cell
(Fu et al. 2024) MPRAs, plus locus-grouped train/val/test splits.

Outputs
  data/processed/variants.tsv   one row per (study, SNV) with sequences, labels, split
  data/processed/waterfall.tsv  record counts after each processing step
"""
import numpy as np
import pandas as pd

RNG_SEED = 0
GAP_BP = 50_000          # single-linkage gap for positional locus groups (hg38)
SPLIT_FRAC = {"test": 0.15, "val": 0.15}
ADAPTER = 15             # T-cell oligos carry 15-nt adapters on each side

waterfall = []


def log(study, step, n, pos=None):
    waterfall.append({"study": study, "step": step, "variants": n, "emVars": pos})
    print(f"[{study}] {step}: {n}" + (f" (emVars {pos})" if pos is not None else ""))


def is_snv(ref, alt):
    return ref.str.fullmatch("[ACGT]") & alt.str.fullmatch("[ACGT]")


# ---------------------------------------------------------------- T cells
def build_tcell():
    d = pd.read_csv("data/raw/tcell/OLJR.C_Tcell_emVAR_glm_20240310.out", sep="\t")
    log("T", "GLM output rows", d.SNP.nunique())

    conv = pd.read_csv("data/raw/tcell/231011_Mouri_hg19_to_hg38_conversion.txt", sep="\t")
    conv = conv.loc[:, ~conv.columns.str.startswith("Unnamed")]
    d = d[d.SNP.isin(conv.hg19_ld_snp)]          # drops 40 non-disease SNPs, as the authors do
    d = d[(d.A_Ctrl_Mean >= 20) & (d.B_Ctrl_Mean >= 20)]  # authors' plasmid filter
    act = ((d.A_log2FC.abs() > 1) & (d.A_logPadj_BF > 2)) | \
          ((d.B_log2FC.abs() > 1) & (d.B_logPadj_BF > 2))
    d = d.assign(active=act.astype(int), label=(act & (d.Skew_logFDR >= 1)).astype(int))
    log("T", "Disease SNPs passing plasmid QC", len(d), d.label.sum())

    d = d[is_snv(d.ref_allele, d.alt_allele)]
    log("T", "SNVs", len(d), d.label.sum())

    # some oligo names are listed several times, always with an identical sequence
    oligos = (pd.read_csv("data/interim/tcell_oligos.tsv", sep="\t")
              .drop_duplicates("oligo_name").set_index("oligo_name").sequence)
    ref_seq = d.SNP.map(lambda s: oligos.get(f"{s}:R:wC"))
    alt_seq = d.SNP.map(lambda s: oligos.get(f"{s}:A:wC"))
    d = d.assign(ref_seq=ref_seq.str[ADAPTER:-ADAPTER], alt_seq=alt_seq.str[ADAPTER:-ADAPTER])
    centre = 114 - ADAPTER
    ok = d.ref_seq.notna() & d.alt_seq.notna()
    ok &= d.ref_seq.str[centre] == d.ref_allele
    ok &= d.alt_seq.str[centre] == d.alt_allele
    ok &= d.ref_seq.str.len() == d.alt_seq.str.len()
    ok &= (d.ref_seq.str[:centre] == d.alt_seq.str[:centre]) & \
          (d.ref_seq.str[centre + 1:] == d.alt_seq.str[centre + 1:])
    d = d[ok]
    log("T", "Valid ref/alt sequence pair", len(d), d.label.sum())

    hg38 = pd.read_csv("data/raw/tcell/mpra_snps.hg38_liftover.txt", sep="\t")
    hg38 = hg38.drop_duplicates("snpid_hg19").set_index("snpid_hg19")
    d = d.assign(chrom=d.SNP.map(hg38.chr).str.replace("chr", ""), pos=d.SNP.map(hg38.pos_hg38))
    d = d[d.pos.notna()]
    log("T", "Lifted to hg38", len(d), d.label.sum())

    leads = conv.groupby("hg19_ld_snp").hg19_lead_snp.apply(list)
    return pd.DataFrame({
        "study": "T", "variant": d.SNP.values, "chrom": d.chrom.values,
        "pos": d.pos.astype(int).values, "ref": d.ref_allele.values, "alt": d.alt_allele.values,
        "ref_seq": d.ref_seq.values, "alt_seq": d.alt_seq.values,
        "label": d.label.values, "active": d.active.values,
        "skew": d.Log2Skew.values, "skew_se": d.Skew_SE.values,
        "act_ref": d.A_log2FC.values, "act_alt": d.B_log2FC.values,   # A = ref, B = alt
        "leads": d.SNP.map(leads).values,
    })


# ---------------------------------------------------------------- B cells
def build_bcell():
    s = pd.read_csv("data/interim/bcell_emseq.tsv", sep="\t", dtype=str).dropna(axis=1, how="all")
    e = pd.read_csv("data/interim/bcell_emvar.tsv", sep="\t", dtype=str).dropna(axis=1, how="all")
    log("B", "Variants in emSeq table", s.SNP.nunique())

    # keep variants with both a ref and an alt oligo measured
    both = s.groupby("SNP").allele.agg(lambda a: {"ref", "alt"} <= set(a))
    s = s[s.SNP.isin(both[both].index)]
    emvar_snps = set(e.loc[e.allelic_skew_FDR_05 == "yes", "SNP"])
    n_lab = lambda df: int(df.SNP.isin(emvar_snps).sum())
    v = s.drop_duplicates("SNP")
    log("B", "Both alleles measured", len(v), n_lab(v))

    v = v[is_snv(v.ref_allele, v.alt_allele)]
    log("B", "SNVs", len(v), n_lab(v))

    active = s[s.emSeq == "yes"].SNP.unique()
    oligos = pd.read_csv("data/interim/bcell_oligos.tsv", sep="\t").set_index("Oligo").Sequence
    v = v.assign(ref_seq=(v.SNP + ":" + v.ref_allele).map(oligos),
                 alt_seq=(v.SNP + ":" + v.alt_allele).map(oligos))
    centre = 75
    ok = v.ref_seq.notna() & v.alt_seq.notna()
    ok &= v.ref_seq.str[centre] == v.ref_allele
    ok &= v.alt_seq.str[centre] == v.alt_allele
    ok &= (v.ref_seq.str[:centre] == v.alt_seq.str[:centre]) & \
          (v.ref_seq.str[centre + 1:] == v.alt_seq.str[centre + 1:])
    v = v[ok]
    log("B", "Valid ref/alt sequence pair", len(v), n_lab(v))

    eb = e[e.variant_type == "biallelic"].drop_duplicates("SNP").set_index("SNP")
    lfc = pd.to_numeric(s.set_index("Oligo_ID").log2FoldChange, errors="coerce")
    lfc = lfc[~lfc.index.duplicated()]
    return pd.DataFrame({
        "study": "B", "variant": v.SNP.values, "chrom": v.chr.values,
        "pos": v["pos_(hg38)"].astype(int).values, "ref": v.ref_allele.values,
        "alt": v.alt_allele.values, "ref_seq": v.ref_seq.values, "alt_seq": v.alt_seq.values,
        "label": v.SNP.isin(emvar_snps).astype(int).values,
        "active": v.SNP.isin(active).astype(int).values,
        "skew": pd.to_numeric(v.SNP.map(eb.Log2Skew)).values,     # only defined for emSeq variants
        "skew_se": pd.to_numeric(v.SNP.map(eb.LogSkew_SE)).values,
        "act_ref": (v.SNP + ":" + v.ref_allele).map(lfc).values,
        "act_alt": (v.SNP + ":" + v.alt_allele).map(lfc).values,
        "leads": [[] for _ in range(len(v))],
    })


# ---------------------------------------------------------------- locus groups
class DSU:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def assign_groups(df):
    """Single-linkage on hg38 position across BOTH studies, plus shared T-cell lead SNPs."""
    df = df.reset_index(drop=True)
    dsu = DSU(len(df))
    order = df.sort_values(["chrom", "pos"]).index.to_numpy()
    for a, b in zip(order[:-1], order[1:]):
        if df.chrom[a] == df.chrom[b] and df.pos[b] - df.pos[a] <= GAP_BP:
            dsu.union(a, b)
    first_with_lead = {}
    for i, leads in enumerate(df.leads):
        for l in leads:
            if l in first_with_lead: dsu.union(i, first_with_lead[l])
            else: first_with_lead[l] = i
    roots = [dsu.find(i) for i in range(len(df))]
    df["group"] = pd.factorize(pd.Series(roots))[0]
    return df


def assign_splits(df):
    rng = np.random.default_rng(RNG_SEED)
    sizes = df.groupby("group").size()
    groups = rng.permutation(sizes.index.to_numpy())
    total, split, filled = len(df), {}, {"test": 0, "val": 0}
    for g in groups:
        for name in ("test", "val"):
            if filled[name] < SPLIT_FRAC[name] * total:
                split[g] = name; filled[name] += sizes[g]; break
        else:
            split[g] = "train"
    df["split"] = df.group.map(split)
    return df


def main():
    t, b = build_tcell(), build_bcell()
    overlap = t.merge(b, on=["chrom", "pos", "ref", "alt"])
    print(f"SNVs tested in both libraries: {len(overlap)}")
    df = assign_splits(assign_groups(pd.concat([t, b], ignore_index=True)))
    for st in ("T", "B"):
        sub = df[df.study == st]
        log(st, "Locus groups", sub.group.nunique())
        for sp in ("train", "val", "test"):
            x = sub[sub.split == sp]
            log(st, f"split={sp}", len(x), int(x.label.sum()))
    gs = df.groupby("group").size()
    print("group size: median", gs.median(), "max", gs.max(), "n groups", len(gs))
    df.drop(columns="leads").to_csv("data/processed/variants.tsv", sep="\t", index=False)
    w = pd.DataFrame(waterfall)
    w.loc[len(w)] = {"study": "both", "step": "SNVs tested in both libraries",
                     "variants": len(overlap), "emVars": None}
    w.to_csv("data/processed/waterfall.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
