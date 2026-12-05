# 99_exploratory_and_superseded

These are kept for completeness. None of their outputs is in the final report's tables or figures.

**Milestone only** (the Nov 10 milestone single split, replaced by the CV protocol)
- `parse_mpravardb.py`: flattens the UCSC MPRAVarDB JSON track. Feeds only the two LCL builders below.
- `build_extra_lcl.py`: extra GM12878 training rows from MPRAVarDB. Not CV-safe; `cnn.py --cv` refuses `--extra`.
- `build_external_lcl.py`: the "outside B test set" of GM12878 variants. Not valid under CV.
- `eval_external_baseline.py`: k-mer baseline on that outside B set. It overwrites its output.
- `eval_activity_vs_allelic.py`: milestone error analysis (activity vs allelic AUROC), print only.

**Superseded**
- `borzoi_precompute.py`, `run_borzoi_precompute.sbatch`: an older plan for Borzoi embeddings in oligo mode. Replaced by the genomic-mode embeddings from `zs_borzoi.py`. No outputs exist.
- `run_v2_transfer.sh`: cross-library transfer for one encoder. Replaced by the queue (`run_v2_queue.sh` + `jobs_v2.txt`).

**Unclear whether it ran**
- `borzoi_delta_check.py`, `run_borzoi_check.sbatch`: the pre-registered go/no-go check that one base change moves the Borzoi embedding (ratio ≥ .05) and its SLURM wrapper. The threshold was used, but no output of this script exists. The delta-check file cited in the docs was made another way.

**Not run**
- `run_big_cnn.sh` and `configs_item7b_not_run/` (`cfg_big_*.json`, `configs_big.json`): larger CNNs (item 7b). Smoke-tested only; dropped on 2026-11-30.

**Exploratory**
- `score_external_variants.py`: resolves literature variants (rsID → GRCh38 via Ensembl) and scores them with the fold models (13 case studies). Not in the report. Imports `score_lockbox.py`, `cnn.py` and `twobit.py`.
