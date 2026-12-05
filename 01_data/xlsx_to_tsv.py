"""Convert the supplementary sheets we need into TSVs (one-time)."""
import pandas as pd
jobs = [
    ("data/raw/bcell/supp/files/mmc2.xlsx", "Table S1. Oligos", "bcell_oligos.tsv"),
    ("data/raw/bcell/supp/files/mmc2.xlsx", "Table S2. emSeqs", "bcell_emseq.tsv"),
    ("data/raw/bcell/supp/files/mmc2.xlsx", "Table S5.  emVars", "bcell_emvar.tsv"),
    ("data/raw/tcell/mouri_supp.xlsx", "S. Table 2 MPRA Oligos ", "tcell_oligos.tsv"),
]
for path, sheet, out in jobs:
    hdr = 0 if path.endswith("mouri_supp.xlsx") else 1
    df = pd.read_excel(path, sheet_name=sheet, header=hdr, dtype=str)
    df.to_csv(f"data/interim/{out}", sep="\t", index=False)
    print(out, df.shape, list(df.columns)[:8])
