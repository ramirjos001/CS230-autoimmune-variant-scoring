cd ~/cs230_q3
for exp in single_T single_B; do /opt/pytorch/bin/python3 -W ignore code/cnn.py --exp $exp --cv 0 1 2 3 4 --seeds 1 2 --arch cnnx --arch_cfg configs/cfg_k7_deep6_linemb.json --init results/pretrain/encoder_lentimpra_cvsafe_k7_linemb.pt --tag _k7_linemb >> results/logs/cv_k7_linemb_s12.log 2>&1; echo "$(date -u +%H:%M) done $exp" >> results/logs/cv_k7_linemb_s12.log; done
echo ALLDONE >> results/logs/cv_k7_linemb_s12.log
