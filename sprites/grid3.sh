#!/bin/bash
# Cycle 3.  Weights go to /home/dev/ckpt (outside the synced folder).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CKPT_DIR=/home/dev/ckpt
run() { name=$1; steps=$2; shift 2; mkdir -p runs/$name; python train.py "$@" --steps $steps --out runs/$name > runs/$name/log.txt 2>&1 & }
for s in 0 1; do run c3_q0.9_r0.95_s$s 120000 --q 0.9 --r 0.95 --seed $s; run c3_q0.5_r0.8_s$s 120000 --q 0.5 --r 0.8 --seed $s; done
run c3_q0.7_r0.95_s0 150000 --q 0.7 --r 0.95 --seed 0
run c3_N5_r0.0_s0 20000 --N 5 --r 0.0; run c3_N5_r0.8_s0 40000 --N 5 --r 0.8; run c3_N9_r0.5_s0 20000 --N 9 --r 0.5
wait; echo ALL DONE 3
