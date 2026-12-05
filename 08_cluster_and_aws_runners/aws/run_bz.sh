#!/bin/bash
# Borzoi-embedding row (2026-12-01): k7_deep6 recipe + frozen Borzoi ref/alt embeddings.
#   _k7_borzoi  real embeddings (the planned row)
#   _k7_bzperm  control: embeddings shuffled across variants within study
#   _k7_aws     control: k7_deep6 retrained on this machine without Borzoi (platform match)
cd /home/ubuntu/cs230_bz
P=/opt/pytorch/bin/python3
BASE="--cv 0 1 2 3 4 --arch cnnx --arch_cfg results/search/cfg_k7_deep6.json --init results/pretrain/encoder_lentimpra_cvsafe_srch_k7_deep6.pt"
BZ="--borzoi results/zs_borzoi/zs_borzoi_embeddings.npz --bz_key 3 --bz_proj 32"
echo "START $(date)" > results/logs/run_bz.status
pids=()
for seed in 0 1 2; do
  for v in borzoi bzperm aws; do
    case $v in borzoi) X="$BZ";; bzperm) X="$BZ --bz_permute 0";; aws) X="";; esac
    ( for exp in single_T single_B; do
        $P -W ignore code/cnn.py --exp $exp --seeds $seed $BASE $X --tag _k7_$v >> results/logs/cv_k7_${v}_s$seed.log 2>&1 || echo "FAIL $v $exp s$seed" >> results/logs/run_bz.status
      done ) &
    pids+=($!)
  done
done
wait "${pids[@]}"
echo "DONE $(date)" >> results/logs/run_bz.status
