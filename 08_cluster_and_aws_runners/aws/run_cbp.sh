#!/bin/bash
# ChromBPNet-embedding row (2026-12-02): k7_deep6 recipe + frozen ChromBPNet trunk embeddings
# (GM12878 + CD4 T, 3 bp around the variant, 1,024-d), same input design as _k7_borzoi.
#   _k7_cbp      real embeddings
#   _k7_cbpperm  control: embeddings shuffled across variants within study
cd /home/ubuntu/cs230_bz
P=/opt/pytorch/bin/python3
BASE="--cv 0 1 2 3 4 --arch cnnx --arch_cfg results/search/cfg_k7_deep6.json --init results/pretrain/encoder_lentimpra_cvsafe_srch_k7_deep6.pt"
CB="--borzoi results/zs_chrombpnet/zs_chrombpnet_embeddings.npz --bz_key C --bz_proj 32"
echo "START $(date)" > results/logs/run_cbp.status
pids=()
for seed in 0 1 2; do
  for v in cbp cbpperm; do
    case $v in cbp) X="$CB";; cbpperm) X="$CB --bz_permute 0";; esac
    ( for exp in single_T single_B; do
        $P -W ignore code/cnn.py --exp $exp --seeds $seed $BASE $X --tag _k7_$v >> results/logs/cv_k7_${v}_s$seed.log 2>&1 || echo "FAIL $v $exp s$seed" >> results/logs/run_cbp.status
      done ) &
    pids+=($!)
  done
done
wait "${pids[@]}"
echo "DONE $(date)" >> results/logs/run_cbp.status
