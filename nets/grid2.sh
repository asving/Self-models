#!/bin/bash
# Follow-up wave, 2026-11-27: the cell the first grid lacked (pretrained starts at entropy 0.3), higher entropy, and a longer run.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run() { name=$1; steps=$2; shift 2; mkdir -p runs/$name; python "$@" --steps $steps --out runs/$name > runs/$name/log.txt 2>&1 & }
for k in 0 1 4; do run rew_from_k${k}_e0.3 20000 train_reward.py --ent 0.3 --init runs/pred_k$k/net.pt; done
run rew_scratch_e0.5_s0 20000 train_reward.py --ent 0.5
run rew_scratch_e1.0_s0 20000 train_reward.py --ent 1.0
run rew_scratch_e0.3_long 60000 train_reward.py --ent 0.3 --seed 2
wait
echo ALL DONE 2
