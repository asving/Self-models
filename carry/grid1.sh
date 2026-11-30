#!/bin/bash
# Cycle 1: predictors.  Outputs outside the synced folder.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; O=/home/dev/out
run() { name=$1; shift; mkdir -p $O/$name; python train_pred.py "$@" --out $O/$name > $O/$name/log.txt 2>&1 & }
for s in 0 1 2; do run p_s$s --seed $s; done
run p_drop0.25 --p_drop 0.25; run p_random --eps 1.0; run p_2layer --layers 2
wait; echo ALL DONE 1
