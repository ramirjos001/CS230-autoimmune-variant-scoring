#!/bin/bash
# Nominations (2026-12-02): Borzoi (tracks + embeddings) and ChromBPNet for the GWAS candidates.
# Waits for code/nominate_gwas.py proxies to finish. Run from ~/cs230_bz.
cd /home/ubuntu/cs230_bz
N=results/nominate
while pgrep -f "nominate_gwas.py proxies" > /dev/null; do sleep 20; done
[ -s $N/candidates.tsv ] || { echo "no candidates" > $N/run_nominate.status; exit 1; }
echo "START $(date -u)" > $N/run_nominate.status
( HF_HOME=/home/ubuntu/borzoi/hf HF_HUB_OFFLINE=1 /home/ubuntu/mpralegnet/venv/bin/python code/zs_borzoi.py \
    $N/candidates.tsv /home/ubuntu/borzoi/targets_human.txt /home/ubuntu/borzoi/hg38.2bit $N/borzoi_out > $N/borzoi.log 2>&1 \
  && HF_HOME=/home/ubuntu/borzoi/hf HF_HUB_OFFLINE=1 /home/ubuntu/mpralegnet/venv/bin/python code/zs_borzoi.py \
    $N/candidates.tsv /home/ubuntu/borzoi/targets_human.txt /home/ubuntu/borzoi/hg38.2bit $N/borzoi_out --merge >> $N/borzoi.log 2>&1 \
  && /opt/pytorch/bin/python3 code/emb_merge.py $N/borzoi_out $N/borzoi_embeddings.npz >> $N/borzoi.log 2>&1 \
  && echo "BORZOI DONE $(date -u)" >> $N/run_nominate.status || echo "BORZOI FAIL" >> $N/run_nominate.status ) &
( PYTHONPATH=/home/ubuntu/cbp_pkgs /opt/pytorch/bin/python3 code/zs_chrombpnet.py $N/candidates.tsv /home/ubuntu/borzoi/hg38.2bit $N/cbp_out > $N/cbp.log 2>&1 \
  && PYTHONPATH=/home/ubuntu/cbp_pkgs /opt/pytorch/bin/python3 code/zs_chrombpnet.py $N/candidates.tsv /home/ubuntu/borzoi/hg38.2bit $N/cbp_out --merge >> $N/cbp.log 2>&1 \
  && echo "CBP DONE $(date -u)" >> $N/run_nominate.status || echo "CBP FAIL" >> $N/run_nominate.status ) &
wait
echo "ALL DONE $(date -u)" >> $N/run_nominate.status
