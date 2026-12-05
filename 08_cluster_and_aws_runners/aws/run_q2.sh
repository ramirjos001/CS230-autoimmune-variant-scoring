cd ~/cs230_q2
for exp in single_T single_B; do /opt/pytorch/bin/python3 -W ignore code/cnn.py --exp $exp --cv 0 1 2 3 4 --seeds 0 --arch cnnx --arch_cfg configs/best_cnn.json --init results/pretrain/encoder_atac_then_lenti_k7_deep6.pt --tag _atac_then_lenti_k7 >> results/logs/cv_atac_then_lenti_k7_s0.log 2>&1; echo "$(date -u +%H:%M) done $exp" >> results/logs/cv_atac_then_lenti_k7_s0.log; done
echo ALLDONE >> results/logs/cv_atac_then_lenti_k7_s0.log
