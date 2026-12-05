"""Flatten the UCSC MPRAVarDB track (per-chromosome JSON from the UCSC REST API) to a TSV."""
import glob, json, re
import pandas as pd

rows = []
for f in sorted(glob.glob("data/raw/mpravardb/chr*.json")):
    txt = re.sub(r":\s*nan\b", ": null", open(f).read())
    d = json.loads(txt)
    assert not d.get("maxItemsLimit"), f"{f} truncated"
    rows += d["mpraVarDb"]
df = pd.DataFrame(rows)[["chrom", "chromStart", "chromEnd", "ref", "alt", "rsid", "cellLine",
                         "log2FC", "pvalue", "fdr", "mpraStudy", "description", "disease"]]
df.to_csv("data/interim/mpravardb.tsv", sep="\t", index=False)
print(df.shape)
print(df.groupby(["mpraStudy", "cellLine"]).size().sort_values(ascending=False).head(40).to_string())
