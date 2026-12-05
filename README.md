# CS230 final project: code

**Predicting allelic effects of autoimmune variants from MPRA data.** Tivadar Torok, Ren Aca, Josephine Ramirez.

## Project in one paragraph

Each variant has two alleles (ref and alt). Each allele is a short DNA sequence (200 bp for T, 150 bp for B) measured in a massively parallel reporter assay (MPRA). We train a paired model (`PairedCNN` in `03_model_training/cnn.py`). It runs one shared sequence encoder on each allele, predicts each allele's activity, and outputs the allelic skew `delta = a(alt) − a(ref)` plus an emVar (significant allelic effect) probability. There are two libraries: T cells (Ho et al. 2025) and B cells (Fu et al. 2024). The main metric is skew ρ, the Spearman correlation between predicted and measured skew on active variants. We compare k-mer baselines, four encoder types, lentiMPRA and ATAC pretraining, and frozen features from Borzoi and ChromBPNet. We also compare zero-shot scores from Borzoi, ChromBPNet, MPRALegNet and AlphaGenome. All models use 5-fold cross-validation grouped by 50-kb locus, and the milestone test set (called the lockbox in code): its loci were kept out of model selection, which used cross-validation on the remaining loci only, and the frozen models were evaluated on it together in one run (baseline results on these loci had already been reported at the milestone). Last, the Borzoi-feature model scores GWAS candidate variants for 30 autoimmune diseases, which gives a calibrated list of nominations.

## How the files are organised (read this before running anything)

- The scripts are **grouped by pipeline stage so they are easier to read**. In the project they all sat in one flat `code/` directory, and they import each other by name (for example `from metrics import allelic_metrics` or `from cnn import PairedCNN`). So **they will not run from these subfolders as they are.**
- Every file is a byte-for-byte copy of the original (`cp -p`), with these exceptions: the four laptop runners in `08_cluster_and_aws_runners/final_tables/` now `cd` to `$PROJECT_ROOT` instead of a personal laptop path; `05_evaluation/eval_cv.py`, `06_gwas_nominations/nominate_gwas.py` and `04_pretrained_features_and_zero_shot/import_external_scores.py` carry the fixes under "Fixed after review" (originals: `git show 3b4ae0a:<path>`); and `05_evaluation/make_paired_families.py` is new (see below). No `sys.path` changes were added.
- To run them, put them back into one flat folder. Set `SRC` to your clone of this repository and run
  this from a project root **outside the clone** that has (or will get) `data/` and `results/`. (Inside
  the clone, `find` also picks up the new `code/` folder, so a rerun copies every script onto itself and
  prints a "same file" warning for each.)
  ```bash
  SRC=/path/to/CS230-autoimmune-variant-scoring
  mkdir -p code configs data/interim data/processed results/logs
  find "$SRC" -name '*.py' -not -path '*/09_lockbox_package/*' -not -path '*/.git/*' -exec cp -p {} code/ \;
  cp -p "$SRC"/08_cluster_and_aws_runners/laptop/run_v2_*.sh "$SRC"/08_cluster_and_aws_runners/laptop/run_cv_*.sh code/
  cp -p "$SRC"/03_model_training/configs/*.json configs/
  export PROJECT_ROOT="$PWD"
  ```
  No two `.py` files share a name, so nothing is overwritten inside `code/`. In the original layout, `run_stage2_queue.sh` sat at the project root, `jobs_v2.txt` in `results/search/`, and the other job lists in the folders named in `08_cluster_and_aws_runners/README.md`. Run every command from the project root. The scripts use relative paths such as `data/processed/...`, `results/...` and `code/...`.
- Where each copied file came from: anything in `01`–`06` and `99`, unless noted otherwise, came from `code/`. `fetch.sh` came from `data/raw_atac/`. `emb_merge.py` came from `results/zs_borzoi/aws_scripts/` (on AWS it sat in `code/`). `make_figures.py` came from `final_report/`. The configs came from `configs/`. The runner sources are listed in `08_cluster_and_aws_runners/README.md`.

## Naming: "lockbox" = the milestone test set

In code and file names, the **lockbox** (fold −1) is the milestone test split: 2,072 T and 4,748 B
variants (70 and 89 emVars). Baseline results on these loci were reported at the milestone; the final
models were selected by cross-validation on the remaining loci only, and their frozen predictions were
evaluated together in one run. The report calls it the *milestone test set*.

## Result tables (`results_summary/`)

Compact outputs so the report's tables can be checked without retraining (no raw data, labels or
checkpoints):
- `cv/FINAL_summary_all.tsv`, `cv/FINAL_paired_all.tsv`: every CV row (per-seed mean metrics, CIs,
  activity- and SE-matched AUROC, sign accuracy) and the paired tests; `cv/fold_counts.tsv`: variants,
  locus groups, active variants and emVars per fold.
- `test_set/final_summary.tsv`, `final_paired.tsv`, `final_paired_families.tsv`, `final_exps.txt`, and
  `evaluation_record.txt` (the timestamped record of the single evaluation run, with checksums of every
  prediction file; the local path of the labels file is replaced by `<lockbox_package>`).
- `nominations/calibration.tsv`, `calibration_strong_rule.tsv` (numerators and denominators of the
  hit rates: T 29/122, B 76/230) and `strong_nominations_annotated.tsv` (the 51 candidates).

## Fixed after review (Dec 4)

Three bugs found in a code review of commit 9f0f2c9 are fixed. For complete, correctly aligned inputs
each fixed script gives byte-identical output to its version in commit `3b4ae0a`; this was tested on a
synthetic fixture (300 variants per study, 5 folds, fold −1 rows, 3 seeds), together with every failure
case below. None of the bugs affected the published results:
- **`05_evaluation/eval_cv.py`** used to judge completeness against whichever folds were present and
  silently dropped a seed missing a fold. It now validates every input against `cv_folds.tsv` before
  computing anything: every seed must have all CV folds, and each fold file must hold exactly that
  fold's variants, without duplicates. On any problem it prints every one (exp, study, seed, fold, and
  the missing, extra or duplicated variants) and exits without writing. `--seeds 0 1 2` requires
  exactly those seeds (**pass it for trained models**); `--skip_incomplete` leaves incomplete
  experiments out and lists them on stderr instead. *Published tables:* all 150 rows of
  `results_summary/cv/FINAL_summary_all.tsv` cover the full CV pool (n and emVars equal the totals in
  `cv/fold_counts.tsv`: T 14,088 / 415, B 24,355 / 425), and all 101 experiments in our `results/cnn/`
  pass the new check, so the bug did not affect them.
- **`06_gwas_nominations/nominate_gwas.py` (`cv_ref`)** averaged the three seeds by row position and
  attached seed 0's index, so a reordered file would mix different variants' predictions. It now checks
  that each seed's variant IDs are unique and the same set (a clear error names exp, fold and seed),
  then aligns every seed to seed 0's row order before the same `np.mean`. *Historical check:* on the
  original prediction files in `~/cs230_bz/results/cnn/` (AWS), the variant column is in the same order
  in all three seeds for every experiment in `EXPS` across folds 0–4 (30 of 30 sets), so the 51
  nominations and the hit rates are unaffected.
- **`04_pretrained_features_and_zero_shot/import_external_scores.py` (`load_truth`)** only worked with
  the cluster bundle's CV-only tables. It now keeps `fold >= 0` rows before joining labels, so fold −1
  labels never enter the table, and appends fold −1 once, label-free, from `data/variants_scoring.tsv`
  if it exists or else from the full tables (in `variants.tsv` order). The "lockbox in CV pool"
  assertion still fires if a fold −1 variant ends up among the CV rows. The old code failed loudly
  rather than giving wrong output, and the published runs used the bundle, so results are unaffected.

`09_lockbox_package/code/eval_cv.py` is the frozen Dec 1 copy, with the old completeness logic; it is
left unchanged on purpose, as a historical record.

## Folder map

| Folder | Files | What it holds |
|---|---|---|
| `01_data/` | 10 | Build the variant tables, oligo pairs, locus groups, CV folds and lockbox, the CV-safe lentiMPRA set and the ATAC windows |
| `02_baselines/` | 2 | k-mer, frozen-probe and GC-change baselines |
| `03_model_training/` | 8 + 15 configs | The paired model, encoder pretraining, model selection, the frozen best config, the checkpoint manifest |
| `04_pretrained_features_and_zero_shot/` | 7 | Borzoi / ChromBPNet / MPRALegNet / AlphaGenome scoring, the importer to CV files, the fixed 50/50 average |
| `05_evaluation/` | 8 | Metrics, pooled CV bootstrap, paired tests, the noise ceiling, lockbox scoring and the one-time lockbox evaluation, the final tables |
| `06_gwas_nominations/` | 1 | The GWAS nomination pipeline |
| `07_report_figures/` | 1 | Both report figures |
| `08_cluster_and_aws_runners/` | 33 | Shell launchers and job lists (laptop, AWS, final 20,000-resample tables) |
| `results_summary/` | 11 | Compact CV, test-set and nomination result tables (see above) |
| `09_lockbox_package/` | 5 | The lockbox scoring/evaluation code as shared on Dec 1 (earlier versions of the `03`/`05` scripts; no labels) |
| `99_exploratory_and_superseded/` | 12 + 8 configs | Milestone-only, superseded, unclear or never-run scripts, kept for completeness |
| `requirements.txt` | 1 | Pinned Python packages (copied from the project root) |

Each folder has its own `README.md` with one line per file.

## Pipeline order (inputs → outputs)

1. **Data** (`01_data`). Raw supplements, GEO, ENCODE and hg38 files → `xlsx_to_tsv.py` → `build_dataset.py` (`data/processed/variants.tsv`) → `make_cv_folds.py` (`data/processed/cv_folds.tsv`: folds 0–4 plus lockbox fold −1) → `build_lentimpra.py --exclude all` (`lentimpra_cvsafe.tsv`, for pretraining). `make_cluster_bundle.py` writes the label-free `data/variants_scoring.tsv`, `data/labels_cvpool.tsv` and the 50-kb exclusion BED that later stages read. `fetch.sh` + `build_atac_windows.py` → `data/atac_windows.tsv`.
2. **Baselines** (`02_baselines`). `variants.tsv` + `cv_folds.tsv` → per-fold prediction files `results/cnn/<exp>_cv<k>_seed0_{T,B}.tsv`.
3. **Training** (`03_model_training`). `pretrain_lentimpra.py` / `pretrain_multitask.py` → encoder weights in `results/pretrain/`. `cnn.py --cv ...` → per-fold predictions in `results/cnn/` and checkpoints in `results/models/`. `eval_cv_select.py` + `freeze_best_cnn.py` use inner-validation folds only → `best_cnn.json` (the `k7_deep6` encoder).
4. **Pretrained features and zero-shot** (`04_...`, run on AWS). `zs_*.py` → long-format scores and embeddings (`.tsv.gz`, `.npz`). The embeddings go into `cnn.py --borzoi ...`. `import_external_scores.py` turns the zero-shot scores into the same per-fold files as the CNNs. `ensemble_zs.py` makes the 50/50 CNN + ChromBPNet rows.
5. **Evaluation** (`05_evaluation`). Per-fold files → `eval_cv.py` / `eval_cv_paired.py` (20,000 locus-group bootstrap resamples, driven by the job lists in `08`) → `compile_final_tables.py` → `results/FINAL_summary_all.tsv`, `results/FINAL_paired_all.tsv`. Lockbox: `score_lockbox.py` (label-free predictions) → `eval_lockbox.py` (run once, 2026-12-03) → `results/lockbox_eval/final_summary.tsv`.
6. **Nominations** (`06_gwas_nominations`). GWAS Catalog leads → LD proxies → Borzoi/ChromBPNet scoring on AWS (`08/aws/run_nominate2.sh`) → `nominate_gwas.py score / enscheck / rank` → `results/nominate/*`.
7. **Figures** (`07_report_figures`). Final tables and the nomination calibration file → `final_report/figures/*.pdf`.

## Environment

- `pip install -r requirements.txt` (torch 2.8.0, numpy 2.0.2, pandas 2.3.3, scikit-learn 1.6.1, scipy 1.13.1, openpyxl).
- **Python version: verify.** The project docs (CLAUDE.md, code README) say Python 3.9.6. The project's `.venv` is Python 3.12.4 with the same pinned packages. The docs do not say which one the later laptop runs used.
- Hardware: an Apple-silicon laptop (`mps`) and one AWS g5.2xlarge (A10G GPU, `/opt/pytorch/bin/python3`, a different torch build).
- Packages that are **not** in `requirements.txt` but are needed by some scripts: `matplotlib` (figures); `borzoi_pytorch` (Borzoi); `bpnetlite` (ChromBPNet); `alphagenome` (AlphaGenome Atlas API); the MPRALegNet authors' `human_legnet` repo (run from inside it). These were installed separately on AWS.
- Run `cnn.py` with `-W ignore`, and never with `python -I`, because it imports sibling modules.

## How to reproduce the headline results

These commands are quoted from the project's `CODE_GUIDE.md` §9 and `MODELS_AND_TRAINING.md`. They assume the original flat layout (`code/`, `configs/`, `data/`, `results/`). **Almost every command writes into `results/` and overwrites files with the same exp/tag or `--out`. Work in a copy of the project, and use new tags and new `--out` prefixes.** Runs from scratch on MPS are not bit-reproducible. Expect values within the seed spread.

1. **Data** (needs the raw downloads, not included): `xlsx_to_tsv.py` → `build_dataset.py` → `parse_mpravardb.py` → `build_extra_lcl.py` → `build_external_lcl.py` → `build_lentimpra.py` → `make_cv_folds.py` → `build_lentimpra.py --exclude all`.
2. **Baselines:** `python code/baseline_cv.py`
3. **Scratch and lentiMPRA encoders:** `bash code/run_cv_arch.sh <arch>` for each of the 4 archs, and `bash code/run_cv_lenti.sh`
4. **Transfer and the item-7 search, stage 1:** `bash code/run_v2_queue.sh results/search/jobs_v2.txt 3`. **Stage 2:** `bash code/run_v2_stage2.sh k7_deep6:1 k7_deep6:2` and `bash run_stage2_queue.sh` (project root).
5. **Selection and freeze:** `eval_cv_select.py --lib {T,B} --cands single_<L>_lenti_cnn single_<L>_srch_<9 ids>`, then `python code/freeze_best_cnn.py`
6. **Any single checkpoint:** `.venv/bin/python -W ignore code/cnn.py --exp single_<T|B> --cv <k> --seeds <s> <flags> --tag <tag>`, with the flags taken from the `command` column of `results/models/MANIFEST_all.tsv`. Common recipe K7: `--arch cnnx --arch_cfg configs/cfg_k7_deep6.json --init results/pretrain/encoder_lentimpra_cvsafe_srch_k7_deep6.pt`
7. **ATAC test:** `data/raw_atac/fetch.sh`, then `build_atac_windows.py` (the command in its docstring), then `results/aws_scripts/run_atac_linemb.sh` (AWS paths).
8. **Zero-shot (AWS):** `zs_borzoi.py`, `zs_chrombpnet.py`, `zs_mpralegnet.py`, `zs_alphagenome_atlas.py` (the commands in their docstrings), then `import_external_scores.py zs --zs <file> --tracks <file> --filter "assay=DNASE|ATAC;cell_type=CD4|\bT[- ]cell|\bB cell|GM12878" --how select` (and `--how mean`).
9. **Feature models and controls (AWS):** `results/aws_scripts/run_bz.sh`, `run_cbp.sh`, `run_cbplc.sh`, and `jobs_abl.txt` / `jobs_abl2.txt`.
10. **Fixed 50/50 average:** `ensemble_zs.py --cnn <row> --zs zs_chrombpnet_genomic_mean --study <T|B> --out ens_<L>_k7_cbpzs`
11. **Final tables:** the job lists (`results/final/jobs.txt`, `aws_scripts/jobs_bz.txt`, `final_abl/jobs{1,2}.txt`, `final_cbp/jobs_*.txt`), then `.venv/bin/python code/compile_final_tables.py`
12. **Lockbox predictions:** `score_lockbox.py --exp <row> --seeds 0 1 2`, the importer (zero-shot rows) and `ensemble_zs.py --lockbox`. **Lockbox metrics** (one-time only, already done; it refuses to run twice):
    ```
    .venv/bin/python -W ignore code/eval_lockbox.py --labels <file> --exps <rows> \
        --ref_T single_T_srch_k7_deep6 --ref_B single_B_srch_k7_deep6 --n_boot 20000 \
        --out results/lockbox_eval/final --i_am_opening_the_lockbox
    ```
13. **Nominations:** `.venv/bin/python -W ignore code/nominate_gwas.py score results/nominate --borzoi results/nominate/borzoi_embeddings.npz --genome <hg38.2bit>`, then `nominate_gwas.py enscheck results/nominate --cbp <ChromBPNet tsv>`, then `.venv/bin/python code/nominate_gwas.py rank results/nominate`. (The `leads` and `proxies` subcommands come first; `proxies` ran on AWS through `run_nominate2.sh`.)
14. **Figures:** `.venv/bin/python final_report/make_figures.py`

## Report tables and figures → scripts

| Report item | What it shows | Produced by | Results file |
|---|---|---|---|
| Table `tab:cv` | CV skew ρ, matched AUROC, AP per model, 95% CI | `eval_cv.py --n_boot 20000` (job lists in `08`) → `compile_final_tables.py` | `results/FINAL_summary_all.tsv` (paired diffs: `FINAL_paired_all.tsv`) |
| Table `tab:cv_extra` (appendix) | GC change, transformer + lentiMPRA, Borzoi-only, MPRALegNet | same | `FINAL_summary_all.tsv` |
| Table `tab:lockbox` | Lockbox skew ρ, matched AUROC, AP | `score_lockbox.py`, `import_external_scores.py`, `ensemble_zs.py --lockbox` → `eval_lockbox.py` | `results/lockbox_eval/final_summary.tsv`, `final_paired.tsv` |
| Figure `fig:lockbox` | CV vs lockbox skew ρ | `07_report_figures/make_figures.py` | `FINAL_summary_all.tsv`, `lockbox_eval/final_summary.tsv` |
| Table `tab:noms` | Top GWAS nominations | `nominate_gwas.py rank` + an annotation step (no script for it in the project) | `results/nominate/strong_nominations_annotated.tsv`, `nominations_all.tsv` |
| Figure `fig:calib` | emVar rate in the top 10/5/2/1% of predicted \|Δ\| | `nominate_gwas.py score` → `make_figures.py` | `results/nominate/calibration.tsv` |
| Text: nested-selection row | Selection done inside CV | `eval_cv_select.py` → `eval_cv.py` | `results/final/summary_single_{T,B}_nested_srch_summary.tsv` |
| Text: platform check | Laptop vs AWS retrain of `k7_deep6` | `eval_cv_paired.py` (`08/aws/jobs_bz.txt`) | `results/final_bz/paired_{T,B}_k7aws_vs_k7_deep6.tsv` |

`final_paired_families.tsv` had no writer script; `05_evaluation/make_paired_families.py` was reconstructed after the fact (Dec 4) and reproduces the published file byte for byte from `final_paired.tsv`. Some result files still have no writer script in the project: `strong_nominations_annotated.tsv`, `calibration_strong_rule.tsv`, `zs_chrombpnet_logcounts.npz`, and the zero-shot variant lists `windows231.tsv` / `borzoi_variants.tsv`.

## Notes

- **AlphaGenome is used for evaluation only** (licence). Its scores are a comparison row. They are never a training input, label or teacher. Only Borzoi and ChromBPNet outputs were used as model inputs.
- **Not included:** data, model weights (`.pt`), feature files (`.npz`), result tables (`.tsv`) except the compact tables in `results_summary/`, logs, the virtual environment and caches.
  - MPRA data: T cells from the Ho et al. 2025 GitHub repo (`BenaroyaResearch/primary_T_MPRA`) and the Mouri et al. 2022 supplement. B cells from GEO GSE254502 and the Fu et al. 2024 supplement (PMC10943488).
  - Pretraining data: ENCODE lentiMPRA (ENCFF631LHA, ENCFF774DYO, ENCFF971UBA), Calderon 2019 immune ATAC (GEO GSE118189), the UCSC hg38 genome and liftOver chain, and MPRAVarDB (milestone only).
  - External model weights (public): Borzoi `johahi/borzoi-replicate-0`; ChromBPNet GM12878 ENCODE ENCSR389HIH / ENCFF142IOR and CD4⁺ T Zenodo 19898941; MPRALegNet Zenodo 10558183; AlphaGenome via its API only.
  - The full download commands are in the project's `HANDOFF.md` §4.5.
  - Our 1,070 fine-tuned checkpoints and 19 pretrained encoders are listed with their exact commands and sha256 in `results/models/MANIFEST_all.tsv` and `results/pretrain/MANIFEST_pretrain.tsv` (built by `03_model_training/make_weights_manifest.py`).
- **Left out on purpose** (packaging only, not part of the method): `code/make_handout.py` (built the hand-off folder) and `code/README.md` (out of date; this README replaces it). Also left out: two encoder `.pt` files in `configs/` (weights), `__pycache__/`, and the duplicate copies of `run_bz.sh` / `jobs_bz.txt` in `results/zs_borzoi/aws_scripts/` (byte-identical to the ones in `08/aws/`). `make_cluster_bundle.py` **is** included, in `01_data`, because it wrote the label-free scoring table, the CV-pool labels and the exclusion BED.
- Some runner scripts contain hard-coded AWS paths (`/home/ubuntu/...`), left unchanged so they show what actually ran. The laptop runners read the project root from `$PROJECT_ROOT`.
