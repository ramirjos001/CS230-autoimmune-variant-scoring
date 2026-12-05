# 04_pretrained_features_and_zero_shot

All four models score each variant in its hg38 genomic context as alt − ref. These ran on AWS (A10G).

- `zs_borzoi.py`: Borzoi zero-shot track scores plus 1,920-d embeddings around the variant. Chunked and resumable; `--merge` combines the chunks.
- `emb_merge.py`: concatenates the Borzoi `emb_*.npz` chunks into one embeddings file (copied from `results/zs_borzoi/aws_scripts/`).
- `zs_chrombpnet.py`: ChromBPNet (GM12878 and CD4⁺ T models) zero-shot log fold-change and profile scores, plus 1,024-d trunk embeddings.
- `zs_mpralegnet.py`: MPRALegNet zero-shot scores. Runs inside the authors' `human_legnet` repo. Comparison row only.
- `zs_alphagenome_atlas.py`: AlphaGenome pre-computed scores from the Atlas API. **Evaluation only** (licence). It reads the API key from a file passed on the command line; no key is included here.
- `import_external_scores.py`: turns zero-shot long-format scores into per-fold CV files (`--how select` picks the best track on inner-val per fold; `--how mean` is a label-free mean), and writes the matching lockbox files.
- `ensemble_zs.py`: fixed 50/50 average of a CNN row and a zero-shot row (each scaled by its SD; no labels used). `--lockbox` does the same for the lockbox.
