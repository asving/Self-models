#!/bin/bash
# All runs for 2026-11-27.  On the pod:  (setsid nohup bash ./grid.sh > grid.out 2>&1 < /dev/null & disown)
# At most 6 small jobs at once on one GPU and 3 CPUs.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
S=${STEPS:-20000}
run() { name=$1; shift; mkdir -p runs/$name; python "$@" --steps $S --out runs/$name > runs/$name/log.txt 2>&1 & }

# wave 1: three predictors ("purely reading") and the reward net from scratch at three entropy bonuses
run pred_k0 train_predictor.py --kappa 0        # drivers with no aim (uniform wheel): world dynamics only
run pred_k1 train_predictor.py --kappa 1        # the actor of THEORY.md
run pred_k4 train_predictor.py --kappa 4        # a sharper actor
for e in 0.02 0.1 0.3; do run rew_scratch_e${e}_s0 train_reward.py --ent $e --seed 0; done
wait
# wave 2: second seed; milder penalty; larger batch (is the collapse a variance effect?)
for e in 0.02 0.1 0.3; do run rew_scratch_e${e}_s1 train_reward.py --ent $e --seed 1; done
run rew_scratch_bad1.5_e0.1 train_reward.py --ent 0.1 --bad 1.5
run rew_scratch_b2048_e0.1 train_reward.py --ent 0.1 --batch 2048
wait
# wave 3: reward net started from each predictor's trunk
for k in 0 1 4; do for e in 0.02 0.1; do run rew_from_k${k}_e${e} train_reward.py --ent $e --init runs/pred_k$k/net.pt; done; done
wait
# wave 4: second seed for the two aim-holding predictors
for k in 1 4; do run rew_from_k${k}_e0.1_s1 train_reward.py --ent 0.1 --seed 1 --init runs/pred_k$k/net.pt; done
wait
echo ALL DONE
