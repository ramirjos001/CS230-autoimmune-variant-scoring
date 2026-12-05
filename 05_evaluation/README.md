# 05_evaluation

- `metrics.py`: shared metric functions (activity AUROC, allelic AUROC, matched AUROC, skew ρ, and others). Many scripts import it.
- `eval_cv.py`: pools out-of-fold predictions and reports seed-mean metrics with a 95% locus-group bootstrap CI (20,000 resamples for the final tables). Always name the experiments and pass `--out`.
- `eval_cv_paired.py`: paired locus-group bootstrap between models, with Holm correction.
- `noise_ceiling.py`: the noise ceiling of skew ρ, from published SEs and B replicate counts (needs raw data).
- `score_lockbox.py`: label-free lockbox predictions. It averages the 5 fold models per seed and checks the parameter count.
- `eval_lockbox.py`: the one-time lockbox evaluation. It needs `--i_am_opening_the_lockbox`, refuses to run twice and logs checksums. It was run once, on 2026-12-03. Do not rerun it.
- `compile_final_tables.py`: collects all 20,000-resample summary and paired files into `results/FINAL_summary_all.tsv` and `FINAL_paired_all.tsv`. It recomputes nothing.
