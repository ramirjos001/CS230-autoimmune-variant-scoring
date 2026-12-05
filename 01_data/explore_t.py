import pandas as pd, numpy as np
d = pd.read_csv("data/raw/tcell/OLJR.C_Tcell_emVAR_glm_20240310.out", sep="\t")
print(d.shape); print(d[["window","strand","allele","haplotype"]].value_counts().head(10))
print("unique SNP", d.SNP.nunique())
conv = pd.read_csv("data/raw/tcell/231011_Mouri_hg19_to_hg38_conversion.txt", sep="\t")
conv = conv.loc[:, ~conv.columns.str.startswith("Unnamed")]
print(conv.shape, conv.hg19_ld_snp.nunique(), conv.hg19_lead_snp.nunique())
d = d[d.SNP.isin(conv.hg19_ld_snp)]
print("in Mouri table", len(d))
act = ((d.A_log2FC.abs()>1)&(d.A_logPadj_BF>2))|((d.B_log2FC.abs()>1)&(d.B_logPadj_BF>2))
em = act & (d.Skew_logFDR>=1)
print("emVar", em.sum(), "pCRE", (act&~em).sum())
f = (d.A_Ctrl_Mean>=20)&(d.B_Ctrl_Mean>=20)
print("after plasmid filter", f.sum(), "emVar", (em&f).sum(), "pCRE", (act&~em&f).sum())
snv = (d.ref_allele.str.len()==1)&(d.alt_allele.str.len()==1)
print("SNVs", snv.sum(), "SNV emVars after filter", (em&f&snv).sum())
print(d.Log2Skew.isna().sum(), d.Skew_logFDR.isna().sum())
