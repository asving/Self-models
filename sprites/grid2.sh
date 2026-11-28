#!/bin/bash
# Cycle 2.  On the pod: (setsid nohup bash ./grid2.sh > grid2.out 2>&1 < /dev/null & disown)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=${JOBS:-7}
run() { name=$1; steps=$2; shift 2; while [ $(jobs -rp | wc -l) -ge $J ]; do wait -n; done; mkdir -p runs/$name; python train.py "$@" --steps $steps --out runs/$name > runs/$name/log.txt 2>&1 & }
python analyze.py /home/dev/runs_cycle1_backup/* > reanalysis1.jsonl 2> reanalysis1.err &
run q0.7_r0.8_steps50k_s0 50000 --q 0.7 --r 0.8 --seed 0
for s in 0 1; do for q in 0.5 0.9; do for r in 0.0 0.5 0.8 0.95; do run q${q}_r${r}_s$s 20000 --q $q --r $r --seed $s; done; done; done
for s in 0 1; do for r in 0.5 0.8 0.95; do run q0.7_r${r}_ent0.05_s$s 20000 --q 0.7 --r $r --seed $s --ent 0.05; done; done
run q0.7_r0.0_ent0.05_s1 20000 --q 0.7 --r 0.0 --seed 1 --ent 0.05
run q0.7_r0.8_steps5k_s0 5000 --q 0.7 --r 0.8 --seed 0
wait; echo ALL DONE 2
