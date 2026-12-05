# 01_data: build the datasets, folds and lockbox

Run order: `xlsx_to_tsv.py` → `build_dataset.py` → `make_cv_folds.py` → `build_lentimpra.py --exclude all`. The raw downloads are not included (see the top-level README).

- `xlsx_to_tsv.py`: converts the four supplement spreadsheets (T and B libraries) to TSV in `data/interim/`.
- `build_dataset.py`: builds the T and B variant tables: published labels, ref/alt oligo pairs, 50-kb locus groups, and the milestone split → `data/processed/variants.tsv`. The milestone test split later became the lockbox.
- `make_cv_folds.py`: makes the lockbox (fold −1) and deals the other locus groups into 5 balanced CV folds → `data/processed/cv_folds.tsv`.
- `build_lentimpra.py`: builds the ENCODE lentiMPRA pretraining set. With `--exclude all`, it drops everything within 50 kb of any T/B variant (`lentimpra_cvsafe.tsv`, used for all CV runs).
- `make_cluster_bundle.py`: packaging script. It also wrote the label-free `data/variants_scoring.tsv`, the CV-pool labels `data/labels_cvpool.tsv` and the 50-kb exclusion BED that all later stages read.
- `fetch.sh`: downloads the Calderon 2019 immune ATAC counts (GEO GSE118189), the hg19→hg38 chain, `liftOver` and `hg38.2bit` (copied from `data/raw_atac/`).
- `build_atac_windows.py`: turns the ATAC peak matrix into 200-bp windows plus GC-matched background, removes windows near MPRA variants, and computes 45 log-CPM targets → `data/atac_windows.tsv`.
- `twobit.py`: small `.2bit` genome reader (`TwoBit(path).fetch(chrom, start, end)`). Many scripts in other stages import it.
- `explore_t.py`, `explore_b.py`: print-only checks that the published T and B label rules reproduce.
