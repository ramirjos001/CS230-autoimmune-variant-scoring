#!/bin/bash
# Nominations v2 (2026-12-02, amended allele rule): candidates, then Borzoi + ChromBPNet. From ~/cs230_bz.
cd /home/ubuntu/cs230_bz
N=results/nominate
/opt/pytorch/bin/python3 -u code/nominate_gwas.py proxies $N --genome /home/ubuntu/borzoi/hg38.2bit > $N/proxies.log 2>&1 \
  || { echo "PROXIES FAIL" > $N/run_nominate.status; exit 1; }
exec ./run_nominate.sh
