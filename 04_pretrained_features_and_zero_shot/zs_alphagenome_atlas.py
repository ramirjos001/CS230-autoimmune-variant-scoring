"""Item 9: AlphaGenome 1 zero-shot variant scores from the AlphaGenome Atlas (pre-computed; API).

  python code/zs_alphagenome_atlas.py VARIANTS KEY_FILE OUT_DIR            # query, resumable
  python code/zs_alphagenome_atlas.py VARIANTS KEY_FILE OUT_DIR --merge    # write outputs

VARIANTS: TSV study, variant, chrom, pos_hg38 (1-based), ref, alt (45,212 variants; same list as
code/zs_borzoi.py). KEY_FILE holds the API key (never printed or written to outputs).
Scorers: DNASE, ATAC, CAGE (Atlas = AlphaGenome 1, CenterMaskScorer width 501,
DIFF_LOG2_SUM: alt - ref of log2 summed signal over 501 bp centred on the variant; the Atlas
uses its own pre-tiled 1 Mb interval, recorded per variant). All tracks are kept (wide npz);
the long file gets every track too, so filtering happens at import (assay / cell_type columns).
The Atlas checks the reference base (1-based positions); variants it rejects go to the failed file.
AlphaGenome outputs: evaluation / comparison only, never training labels (licence, CLAUDE.md).
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd

SCORERS = ["DNASE", "ATAC", "CAGE"]
AGG = "AG1 Atlas CenterMask 501bp DIFF_LOG2_SUM"


def vid(r):
    return f"{r.chrom}:{int(r.pos_hg38)}:{r.ref.upper()}>{r.alt.upper()}"


def run(a):
    from alphagenome.atlas import atlas
    from alphagenome.data import genome
    c = atlas.create(open(os.path.expanduser(a.key)).read().strip(), timeout=60)
    v = pd.read_csv(a.variants, sep="\t")
    os.makedirs(a.out, exist_ok=True)
    md = c.scorer_metadata()
    for s in SCORERS:
        t = md[s].track_metadata.copy()
        t.to_csv(os.path.join(a.out, f"tracks_{s}.tsv"), sep="\t", index=False)
    t0 = time.time()
    for ci, lo in enumerate(range(0, len(v), a.chunk)):
        f = os.path.join(a.out, f"chunk_{ci:04d}.npz")
        if os.path.exists(f):
            continue
        sub = v.iloc[lo:lo + a.chunk]
        ids = [vid(r) for r in sub.itertuples()]
        objs = [genome.Variant(chromosome=r.chrom, position=int(r.pos_hg38),
                               reference_bases=r.ref.upper(), alternate_bases=r.alt.upper())
                for r in sub.itertuples()]
        try:
            res = {"ok": c.query_variants(objs, requested_scorers=SCORERS, progress_bar=False)}
            failed = []
        except Exception as e:                      # one bad variant fails the batch: go one by one
            print(f"  chunk {ci}: batch failed ({type(e).__name__}); querying singly", flush=True)
            good, failed = [], []
            for o, i in zip(objs, ids):
                try:
                    c.query_variant(o, requested_scorers=SCORERS[:1]); good.append(o)
                except Exception as e2:
                    failed.append((i, f"{type(e2).__name__}: {str(e2)[:150]}"))
            res = {"ok": c.query_variants(good, requested_scorers=SCORERS, progress_bar=False)} if good else {}
        out = {"ids": np.array(ids), "failed": np.array(failed, dtype=object).reshape(-1, 2)}
        if res:
            for s in SCORERS:
                ad = res["ok"][s]
                pos = {k: j for j, k in enumerate(ad.obs.variant.astype(str))}
                X = np.full((len(ids), ad.shape[1]), np.nan, np.float32)
                for j, i in enumerate(ids):
                    if i in pos:
                        X[j] = ad.X[pos[i]]
                out[s] = X
                if s == SCORERS[0]:
                    iv = dict(zip(ad.obs.variant.astype(str), ad.obs.interval.astype(str)))
                    out["interval"] = np.array([iv.get(i, "") for i in ids])
        np.savez(f, **out)
        print(f"  chunk {ci}: {lo + len(sub)}/{len(v)} variants, {len(failed)} failed, "
              f"{time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


def merge(a):
    v = pd.read_csv(a.variants, sep="\t")
    chunks = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(a.out, "chunk_*.npz")))]
    ids = np.concatenate([z["ids"] for z in chunks])
    # chunks hold the rows of VARIANTS in order; map back by position, NOT by genomic id
    # (the same SNV can be in both T and B, so a dict on the id would collapse them)
    vv = v.iloc[:len(ids)]
    assert (ids == np.array([vid(r) for r in vv.itertuples()])).all()
    st_all, va_all = vv.study.to_numpy(), vv.variant.to_numpy()
    pos_of = {}
    for j, i in enumerate(ids):
        pos_of.setdefault(i, []).append(j)
    key = {j: (st_all[j], va_all[j]) for j in range(len(ids))}
    failed = [(j, why) for z in chunks for i, why in z["failed"] for j in pos_of[i]]
    tracks, long = [], []
    for s in SCORERS:
        t = pd.read_csv(os.path.join(a.out, f"tracks_{s}.tsv"), sep="\t", dtype=str).fillna("")
        tid = [f"AG1_{s}_{k}" for k in range(len(t))]
        tracks.append(pd.DataFrame(dict(track_id=tid, assay=s, cell_type=t.biosample_name,
                                        condition=t.ontology_curie, strand=t.strand,
                                        description=t.name + " | " + t.get("Assay title", "") +
                                        " | " + t.data_source)))
        X = np.concatenate([z[s] for z in chunks])
        np.save(os.path.join(a.out, f"zs_alphagenome_atlas_{s}_wide.npy"), X)
        ok = ~np.isnan(X).all(1)
        st, va = st_all, va_all
        n, k = X[ok].shape
        long.append(pd.DataFrame(dict(study=np.repeat(st[ok], k), variant=np.repeat(va[ok], k),
                                      track_id=np.tile(tid, n), ref_score=np.nan, alt_score=np.nan,
                                      delta=X[ok].ravel(), aggregation=AGG)))
    pd.DataFrame(dict(id=ids, study=st_all, variant=va_all,
                      interval=np.concatenate([z["interval"] for z in chunks]))
                 ).to_csv(os.path.join(a.out, "zs_alphagenome_atlas_variants.tsv"), sep="\t", index=False)
    pd.concat(tracks).to_csv(os.path.join(a.out, "zs_alphagenome_atlas_tracks.tsv"), sep="\t", index=False)
    pd.concat(long).to_csv(os.path.join(a.out, "zs_alphagenome_atlas_genomic.tsv.gz"), sep="\t", index=False)
    pd.DataFrame([(key[j][0], key[j][1], why) for j, why in failed], columns=["study", "variant", "reason"]
                 ).to_csv(os.path.join(a.out, "zs_alphagenome_atlas_failed.tsv"), sep="\t", index=False)
    print(f"merged {len(ids)} variants, {len(failed)} failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("variants", "key", "out"):
        ap.add_argument(x)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    merge(a) if a.merge else run(a)
