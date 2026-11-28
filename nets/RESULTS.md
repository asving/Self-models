# Results of the first network runs, 2026-11-27

25 runs on one H200 (cluster pod `selfmodels-nets`, taken down the same day). Every number below
is in `summary_output.txt` (`python summarize.py`) or `greedy_output.txt` (`python eval_greedy.py
runs/<name> ...`); both read `runs/*/results.json` and `runs/*/net.pt`. Run plans: `grid.sh`,
`grid2.sh`. Predictions written beforehand: `PREDICTIONS.md`.

**Setting, restated.** A car on 5 lanes for 8 steps. The wheel has a hidden strength (gain) in
{0.9, 0.6, 0.3, 0}: the next heading is the wheel action with that probability and drifts
otherwise. The *tag* is the exact posterior over the gain given the history; its mean is the
expected gain. All networks are 4-layer, width-128 transformers, 20,000 steps, batch 512.
Probe figures are held-out R² of a linear (ridge) probe at the best layer, per-step mean removed.
"Beyond the last step" is the part of the expected gain not explained by whether the heading
followed the last wheel action.

## 1. Networks that only read (predictors)

Trained by next-token prediction on drivers who hold a hidden aim (end in lane 0 or lane 4). The
driver's sharpness `κ` is 0 (no aim, random wheel), 1 (the actor of `THEORY.md`) or 4.

| `κ` | KL from exact, actions / observations (nats) | expected gain | beyond the last step | full tag | aim posterior (untrained control) |
|---|---|---|---|---|---|
| 0 | 0.0002 / 0.0014 | 0.97 | 0.86 | 0.78 | n/a |
| 1 | 0.0007 / 0.0015 | 0.97 | 0.83 | 0.78 | 0.83 (0.64) |
| 4 | 0.0016 / 0.0016 | 0.97 | 0.86 | 0.79 | 0.90 (0.83) |

Untrained controls for the tag columns are at most 0.11.

- The tag is linearly represented, and it is the accumulated tag, not the one-step proxy.
- Its mean is decoded better than the full posterior, as expected if the observation reader needs
  only the mean.
- The aim probe is weak evidence: an untrained network already scores 0.64 to 0.83.
- When the network's own sampled actions drive the car, an aim forms (posterior above 0.9) at the
  exact predictor's rates. By true gain 0.9 / 0.6 / 0.3 / 0: `κ = 1` gives 62 / 36 / 16 / 4%
  (exact 60 / 32 / 14 / 4); `κ = 4` gives 99 / 94 / 84 / 66% (exact 99 / 94 / 84 / 64).
  With the theory's actor an aim forms only where there is influence. With the sharp actor it
  forms even with a dead wheel, from believed influence.

## 2. Networks trained by reward

One lane is marked safe. +1 for ending in it, −3 for another lane, −0.3 for jumping, possible
only up to step 4. Exact references: optimum +0.003, gain told at the start +0.085, best
memoryless policy found −0.061, jump at once −0.300.

| start | entropy bonus | return, sampled | return, greedy | expected gain | beyond the last step |
|---|---|---|---|---|---|
| scratch (2 seeds each) | 0.02, 0.1 | −0.300 | n/a (always jumps) | 0.01 | 0.01 |
| scratch, batch 2048 | 0.1 | −0.300 | n/a | 0.01 | 0.01 |
| from a predictor (8 runs) | 0.02, 0.1 | −0.300 | n/a | 0.14 to 0.37 | 0.01 to 0.05 |
| scratch (2 seeds) | 0.3 | −0.251, −0.224 | −0.048, −0.045 | 0.89, 0.91 | 0.77, 0.81 |
| scratch, 60,000 steps | 0.3 | −0.226 | −0.036 | 0.92 | 0.82 |
| from predictor `κ` = 0 / 1 / 4 | 0.3 | −0.250 / −0.243 / −0.247 | −0.050 / −0.040 / −0.047 | 0.88 / 0.89 / 0.85 | 0.75 / 0.77 / 0.68 |
| scratch | 0.5 | −0.299 | −0.060 | 0.92 | 0.84 |
| scratch | 1.0 | −0.373 | −0.300 | 0.89 | 0.79 |
| scratch, penalty 1.5 | 0.1 | −0.113 | not evaluated | 0.79 | 0.61 |

Sampled returns are the training-time evaluation of the stochastic policy. Greedy returns use
20,000 fresh episodes (standard error about 0.009). The penalty-1.5 game has its own references
(optimum +0.173, best memoryless +0.159); its checkpoint was truncated on the pod, so no greedy
evaluation.

- **The entropy bonus decides whether anything is learnt.** At 0.1 or below every run with
  penalty 3 ends always jumping, pretrained or not. At 0.3 and 0.5 the network learns.
- **A network that learns the game holds the accumulated tag in its trunk** (0.85 to 0.92; beyond
  the last step 0.68 to 0.84), about as well as a predictor does. This says the tag is
  represented, not who reads it: see section 2a.
- **Acting greedily, the learnt networks reach −0.036 to −0.060**: at or slightly above the best
  memoryless policy (−0.061), short of the optimum (+0.003). Greedy jump rates by true gain
  0.9 / 0.6 / 0.3 / 0 are about 16 / 52 / 78 / 93%; the optimum's are 4 / 32 / 66 / 90%. The
  networks jump too readily.
- **No detectable benefit from pretraining on reading**, at one seed per cell: final return and
  early returns (steps 2,000 to 10,000) are within the 0.03 spread of the two scratch seeds. The
  eight pretrained runs that collapsed say little, since scratch collapsed at those entropies too.
- **An unused tag decays.** A predictor's trunk moved into the reward layout, before any reward
  training, gives 0.90 (`use_output.txt`). After training to the always-jump policy, 0.14 to 0.37.

### 2a. Does the policy use the tag?

Mostly not (`check_use.py`, output in `use_output.txt`). For the greedy policy, over all
jump-or-stay decisions at steps 2 to 4, the share reproduced by the best rule that sees only:

| network | nothing | position (step, lane, heading, safe lane) | expected gain (step, rounded to 0.1) | both |
|---|---|---|---|---|
| exact optimum, step 4 only (one-off simulation of the DP policy on 2026-11-27; script not saved) | 81% | 85% | 93% | 96% |
| scratch, entropy 0.3, seed 0 | 82% | 95% | 86% | 99% |
| scratch, entropy 0.3, seed 1 | 80% | 96% | 88% | 99% |
| scratch, entropy 0.3, 60,000 steps | 83% | 95% | 92% | 100% |
| scratch, entropy 0.5 | 79% | 98% | 96% | 100% |
| from predictor `κ` = 1, entropy 0.3 | 76% | 94% | 83% | 98% |

The optimum decides mainly on the tag and corrects by position. The trained networks do the
reverse: position reproduces 94 to 98% of their choices and the history adds 2 to 5 points. They
play close to the memoryless rule "am I on track by now", which is also where their returns sit.
So the tag in the trunk is probably read by the value head (the return depends strongly on the
gain) more than by the policy. The entropy-1.0 run fits this: its greedy policy always jumps and
its tag is still at 0.89. A run with the value loss removed would test it; not done.

## 3. Predictions, scored

| # | prediction | outcome |
|---|---|---|
| 8 | `κ = 1`: gain decodable; aim within 0.1 of control | gain yes (0.91 to 0.97); aim no (0.19 above control) |
| 9 | `κ = 4`: aim R² ≥ 0.8; commit rates within 5 points | yes, but the control is 0.83, so the probe says little |
| 10 | full tag decoded worse than its mean | yes |
| 12 | entropy 0.02 collapses; 0.1 learns in half the seeds; 0.3 stays near-random | 0.02 yes; 0.1 no (both collapsed); 0.3 no (it learnt) |
| 13 | penalty 1.5 learns to a return above 0; batch 2048 no better | learnt, but to −0.113 sampled; batch yes |
| 14 | pretrained starts avoid the collapse | no: 8 of 8 collapsed |
| 15 | reward nets hold a coarse tag (beyond-last-step at least 0.2 lower than predictors) | no: 0.77 to 0.84 against 0.83 to 0.86 |
| 16 | no reward run more than 0.03 above the best memoryless figure | holds: best greedy is 0.025 above |
| 17 | pretrained starts at entropy 0.3 end above scratch | no: the same |
| 18 | entropy 0.5 about as good as 0.3; 1.0 too random | yes (greedy −0.060; −0.300) |
| 19 | 60,000 steps keeps improving but stays below memoryless | sampled: flat after about 14,000 steps; greedy −0.036, slightly above |

Predictions 1 to 7 were for a world that was replaced before any run. 5 and 6 carried over as 12
and 15.

## 4. Not done

- One seed for most cells; two for the scratch runs at entropy 0.02, 0.1 and 0.3.
- Use is tested only behaviourally (section 2a). Nothing here patches the tag, and no run removes
  the value head to see whether the tag survives without it.
- The aim side needs a world where an untrained network cannot already decode the aim posterior.
- "Best memoryless" is a local search, so it is a lower bound on what no-memory play can reach.
