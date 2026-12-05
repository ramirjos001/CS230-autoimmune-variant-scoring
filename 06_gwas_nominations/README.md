# 06_gwas_nominations

- `nominate_gwas.py`: the GWAS nomination pipeline. Its docstring holds the rules, which were fixed before any scoring. Subcommands:
  - `leads`: GWAS Catalog lead SNPs for 30 autoimmune diseases.
  - `proxies`: LD proxies (r² ≥ 0.8, 1000G EUR, via Ensembl REST), with allele and consequence checks.
  - `score`: scores the candidates with the Borzoi-feature models, as percentiles against each fold model's own out-of-fold predictions, plus calibration on held-out CV-pool variants.
  - `enscheck`: the T ensemble check with ChromBPNet.
  - `rank`: the final ranking.

  The Borzoi/ChromBPNet features for the candidates were computed on AWS by `08_cluster_and_aws_runners/aws/run_nominate2.sh` → `run_nominate.sh`.
