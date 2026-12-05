cd ~/cs230_q1
L=results/logs/atac_then_lenti_k7_linemb_aws.log
echo "$(date -u +%H:%M) start ATAC stage" >> $L
/opt/pytorch/bin/python3 -W ignore code/pretrain_multitask.py --data data/atac_windows.tsv --arch cnnx --arch_cfg configs/cfg_k7_deep6_linemb.json --out results/pretrain/encoder_atac_only_k7_linemb.pt > results/logs/pretrain_atac_only_k7_linemb.log 2>&1 || { echo "ATAC stage FAILED" >> $L; exit 1; }
echo "$(date -u +%H:%M) ATAC stage done" >> $L
/opt/pytorch/bin/python3 -W ignore code/pretrain_lentimpra.py --arch cnnx --arch_cfg configs/cfg_k7_deep6_linemb.json --data data/processed/lentimpra_cvsafe.tsv --init results/pretrain/encoder_atac_only_k7_linemb.pt --out results/pretrain/encoder_atac_then_lenti_k7_linemb.pt > results/logs/pretrain_atac_then_lenti_k7_linemb.log 2>&1 || { echo "lenti stage FAILED" >> $L; exit 1; }
echo "$(date -u +%H:%M) lenti stage done" >> $L
/opt/pytorch/bin/python3 -W ignore code/count_alive_units.py --cfg configs/cfg_k7_deep6_linemb.json --n 2000 results/pretrain/encoder_lentimpra_cvsafe_k7_linemb.pt results/pretrain/encoder_atac_only_k7_linemb.pt results/pretrain/encoder_atac_then_lenti_k7_linemb.pt >> $L 2>&1
for q in q2 q3; do cp results/pretrain/encoder_atac_then_lenti_k7_linemb.pt ~/cs230_$q/results/pretrain/; done
i=0; for q in q1 q2 q3; do ( cd ~/cs230_$q; for exp in single_T single_B; do /opt/pytorch/bin/python3 -W ignore code/cnn.py --exp $exp --cv 0 1 2 3 4 --seeds $i --arch cnnx --arch_cfg configs/cfg_k7_deep6_linemb.json --init results/pretrain/encoder_atac_then_lenti_k7_linemb.pt --tag _atac_then_lenti_k7_linemb >> results/logs/cv_atac_then_lenti_k7_linemb_s$i.log 2>&1; done; echo "$(date -u +%H:%M) seed $i ALLDONE" >> ~/cs230_q1/$L ) & i=$((i+1)); done; wait
