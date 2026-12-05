# 08_cluster_and_aws_runners

Shell launchers and job lists, copied unchanged. Each line of a `jobs*.txt` file is one command. The paths inside them are relative to the project root (`code/...`, `results/...`), or are the hard-coded machine paths where they actually ran.

## laptop/ (sources: `code/`, the project root, `results/search/`)
- `run_cv_arch.sh`: 5-fold CV from scratch, 3 seeds, T then B, for one encoder type.
- `run_cv_lenti.sh`: CV-safe lentiMPRA pretraining of 4 encoders, then lentiMPRA-initialised CV for each.
- `run_v2_queue.sh`: 3-slot priority queue that runs the lines of `jobs_v2.txt`.
- `jobs_v2.txt`: the plan-v2 job list (cross-library transfer, then the search configs). Originally `results/search/jobs_v2.txt`.
- `run_v2_search.sh`: search stage 1. For each config, pretrain its encoder if needed, then 5-fold CV on T and B, seed 0.
- `run_v2_stage2.sh`: search stage 2. Extra seeds for chosen configs.
- `run_stage2_queue.sh`: finishes the stage-2 runs that were stopped at hand-over (originally at the project root).
- `run_v2_eval_transfer.sh`: quick evaluation and paired tests for the transfer rows (2,000 resamples; the final tables use 20,000).

## aws/ (source: `results/aws_scripts/`; ran on one AWS g5.2xlarge)
- `run_q1.sh`: GELU-embedding `k7` model, seeds 1–2.
- `run_q2.sh`: staged ATAC → lentiMPRA (old ReLU encoder) fine-tune, seed 0.
- `run_q3.sh`: linear-embedding `k7` model, seeds 1–2.
- `run_atac_gelu.sh`: lentiMPRA stage from the GELU ATAC encoder, then MPRA CV, 3 seeds.
- `run_atac_linemb.sh`: the fair ATAC test: ATAC-only → lentiMPRA → MPRA with a linear embedding, 3 seeds, plus live-unit counts.
- `run_bz.sh`: Borzoi-feature model, shuffled-feature control and platform control, 3 seeds.
- `jobs_bz.txt`: the evaluation jobs for the Borzoi rows and controls.
- `jobs_abl.txt`: loss and architecture ablations on the Borzoi model.
- `jobs_abl2.txt`, `run_abl2.sh`: the same loss ablations on plain `k7_deep6`.
- `run_cbp.sh`: ChromBPNet 1,024-d embedding model plus shuffled control.
- `run_cbplc.sh`: ChromBPNet 2-number (log-counts) model plus shuffled control.
- `run_nominate2.sh`: GWAS `proxies` step, then calls `run_nominate.sh`.
- `run_nominate.sh`: Borzoi (tracks + embeddings + `emb_merge.py`) and ChromBPNet scoring of the GWAS candidates, in parallel.

## final_tables/ (the 20,000-resample evaluation jobs behind `FINAL_summary_all.tsv`)
- `final/jobs.txt`: 56 `eval_cv.py` / `eval_cv_paired.py` jobs: baselines, encoders, transfer, ATAC and zero-shot (source `results/final/`; run with `xargs -0 -P 6`).
- `final_abl/jobs1.txt`, `jobs2.txt`: ablation evaluation jobs (source `results/final_abl/`).
- `final_abl/run2.sh`: runs `jobs2.txt` 4 at a time.
- `final_cbp/jobs_zs.txt`, `jobs_ens.txt`, `jobs_lc.txt`: ChromBPNet zero-shot, 50/50 average and low-capacity evaluation jobs (source `results/final_cbp/`).
- `final_cbp/run_zs.sh` → `run_ens.sh` → `run_lc.sh`: run those job lists in order; each waits for the previous one's `DONE` stamp.

## Packaging
- `make_handout.py` (from `code/`): builds the `CS230_cluster_handout/` folder used to continue the project on the cluster and AWS; it asserts that the lockbox labels are left out.

## Not here
- `run_v2_transfer.sh`, `run_big_cnn.sh` and the two SLURM `.sbatch` files are in `99_exploratory_and_superseded/` (superseded, not run, or not known to have run).
- `results/zs_borzoi/aws_scripts/run_bz.sh` and `jobs_bz.txt` are byte-identical to the copies in `aws/`, so they were not copied twice.
