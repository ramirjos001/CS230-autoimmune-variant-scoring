cd ~/cs230_q1
L=results/logs/atac_then_lenti_k7_gelu_aws.log
/opt/pytorch/bin/python3 -W ignore code/pretrain_lentimpra.py --arch cnnx --arch_cfg configs/cfg_k7_deep6_gelu.json --data data/processed/lentimpra_cvsafe.tsv --init results/pretrain/encoder_atac_only_k7_gelu.pt --out results/pretrain/encoder_atac_then_lenti_k7_gelu.pt > results/logs/pretrain_atac_then_lenti_k7_gelu.log 2>&1 || { echo "lenti stage FAILED" >> $L; exit 1; }
echo "$(date -u +%H:%M) lenti stage done" >> $L
for q in q2 q3; do cp results/pretrain/encoder_atac_then_lenti_k7_gelu.pt ~/cs230_$q/results/pretrain/; done
i=0; for q in q1 q2 q3; do ( cd ~/cs230_$q; for exp in single_T single_B; do /opt/pytorch/bin/python3 -W ignore code/cnn.py --exp $exp --cv 0 1 2 3 4 --seeds $i --arch cnnx --arch_cfg configs/cfg_k7_deep6_gelu.json --init results/pretrain/encoder_atac_then_lenti_k7_gelu.pt --tag _atac_then_lenti_k7_gelu >> results/logs/cv_atac_then_lenti_k7_gelu_s$i.log 2>&1; done; echo "$(date -u +%H:%M) seed $i ALLDONE" >> ~/cs230_q1/$L ) & i=$((i+1)); done; wait
