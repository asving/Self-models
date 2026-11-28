#!/bin/bash
# Cycle 1.  On the pod: (setsid nohup bash ./grid1.sh > grid1.out 2>&1 < /dev/null & disown)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
S=${STEPS:-20000}; J=${JOBS:-7}; n=0
run() { name=$1; shift; mkdir -p runs/$name; python train.py "$@" --steps $S --out runs/$name > runs/$name/log.txt 2>&1 & n=$((n+1)); if [ $n -ge $J ]; then wait; n=0; fi; }
for s in 0 1 2; do for r in 0.0 0.5 0.8 0.95 1.0; do run r${r}_s$s --r $r --seed $s; done; done
for s in 0 1; do for r in 0.0 0.8; do run r${r}_noval_s$s --r $r --seed $s --no_value; done; done
run r0.0_ent0.05_s0 --r 0.0 --seed 0 --ent 0.05
wait; echo ALL DONE 1
