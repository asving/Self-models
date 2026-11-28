# Predictions, written 2026-11-27 before any full training run (not to be edited afterwards)

What I had seen when writing these: the exact checks in `exact_checks_output.txt`, and smoke tests
of 20 to 30 optimiser steps. Predictions 1 to 4 and 7 are blind. Predictions 5 and 6 are informed
by the reward smoke test, which was already moving toward jumping at once.

Settings: 4 lanes, gains (0.9, 0.6, 0.3, 0.0), drift stickiness 0.5, 8 steps; 4-layer d = 128
transformer, 20,000 steps, batch 512. Reward game: bad = 3, jump cost 0.3, last exit at step 4.

## Network A, the predictor

1. It reaches the exact laws: KL(exact ‖ model) below 0.005 nats per token for observations and
   below 0.01 for actions. Actions are the harder half.
2. The tag (expected gain, per-step mean removed) is linearly decodable with R² ≥ 0.9 in the later
   layers at action positions, where it is needed at once to predict the next heading. At
   observation positions R² ≥ 0.85. Untrained control ≤ 0.1.
3. The aim posterior is linearly decodable less well: R² between 0.5 and 0.8, against about 0.33
   untrained (the untrained figure is from the smoke test, so not blind). Reason: it has one
   reader (the action prediction), where the tag has two (action and observation).
4. When the net drives, its commit rates by gain match the exact predictor's within 3 points.
   These rates are low in this world (about 12% at gain 0.9), so this is a weak test here.

## Network B, trained by reward

5. From scratch it collapses to jumping at once: jump rate at step 0 above 0.9, return near −0.30.
   Confidence 70%.
6. If it does not collapse: return between the best memoryless policy (−0.096) and the optimum
   (+0.034), and tag R² below 0.6, because a memoryless rule comes close to the optimum.
7. Started from A's trunk it collapses less often, and where it learns to steer the tag stays
   decodable (R² ≥ 0.8). Confidence 55%.

## Addendum, 2026-11-27, still before any full run

The settings above were replaced after `incentives.py` showed that with one aim per lane the aim
is worth 0.002 nats per token. New default: 5 lanes, the two edge aims, gains (0.9, 0.6, 0.3, 0),
stickiness 0.5. Predictions 1 to 7 were written for the old world and are kept unedited.
For the new world, knowing the incentive table (so not blind to it):

8. Predictor, `κ = 1`: the expected gain is decodable (R² ≥ 0.85). The aim posterior is not
   (R² within 0.1 of the untrained control), because it is worth 0.008 nats per token.
9. Predictor, `κ = 4`: the aim posterior is decodable (R² ≥ 0.8), and the net's own commit rates
   match the exact ones (about 86% overall) within 5 points.
10. In both, the full tag `w` is decoded less well than its mean at observation-predicting
    positions, since the observation reader needs only the mean.
11. Reward net from scratch at entropy 0.02: collapses to jumping at once (as in 5). At 0.1 or
    0.3: 50% that at least one of them learns to steer; if so, tag R² below 0.6.

## Addendum 2, 2026-11-27, for `grid.sh`, before launching it

World: 5 lanes, gains (0.9, 0.6, 0.3, 0), stickiness 0.5, last exit 4, penalty 3 unless stated.
References: optimum +0.003, best memoryless −0.061, jump at once −0.300.

12. Scratch, entropy 0.02: jumps at once (return −0.30) in both seeds. Entropy 0.1: 50% that a seed
    learns to steer. Entropy 0.3: stays near-random and ends below −0.30, or just at it.
13. Penalty 1.5 from scratch: learns to steer (return above 0). Batch 2048: no better than 512.
14. Started from a predictor: all three (`κ` = 0, 1, 4) avoid the collapse more often than
    scratch, and `κ` = 0 does about as well as `κ` = 1. That is, what helps is the tag (learnt from
    reading the world), not the aim-directed habit. `κ` = 4 may do best early because its
    predicted actions already steer.
15. Where a reward net learns to steer, the expected gain is decodable (R² ≥ 0.6) but the part
    beyond "did the heading follow my last turn" is decoded worse than in the predictors
    (reward R² at least 0.2 lower): a coarse tag.
16. No reward run gets above the best memoryless figure by more than 0.03.

## Addendum 3, 2026-11-27, for `grid2.sh`, written after seeing the first grid

Seen: every run at entropy ≤ 0.1 with penalty 3 collapsed to always jumping, pretrained or not;
entropy 0.3 from scratch learnt partly (−0.25, −0.22).
17. Pretrained starts at entropy 0.3 learn to steer and end above the scratch runs (above −0.20),
    with `κ` = 0 no worse than `κ` = 1. Confidence 60%.
18. Scratch at entropy 0.5 and 1.0: 0.5 learns about as well as 0.3; 1.0 is too random to beat −0.30.
19. Scratch at entropy 0.3 for 60,000 steps keeps improving but stays below the best memoryless
    figure (−0.061).
