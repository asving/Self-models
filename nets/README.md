# Two networks on the car

Question (Asvin, 2026-11-27): does a trained network have an incentive to learn, or to represent
linearly, the quantities of `../THEORY.md`? His heuristic: a quantity is represented linearly when
several downstream readers reuse it.

We train two networks on one world and compare each with an exact reference.

## The world (`world.py`)

The car of `../EXAMPLE.md`, with two changes.
- **Five lanes and the two edge aims**, as in the example. (One aim per lane was tried and
  dropped: see "What each quantity is worth".)
- **The wheel has a gain** `q ∈ {0.9, 0.6, 0.3, 0}`, hidden and fixed per episode: the next heading
  is the action with probability `q`, and drifts otherwise. Gain 0 is a disconnected wheel. The
  tag is now the posterior `w` over gains, with mean `w · gains`. With two gains the tag was
  near-binary after one step (71% of episodes outside (0.1, 0.9) at step 1); with four the
  expected gain takes intermediate values throughout (about 70% of episodes inside that band at
  step 8, partly because half the episodes have a true gain of 0.3 or 0.6), so a probe has
  something continuous to find.
- Drift stickiness is 0.5 (was 0.8), which makes the road matter without the wheel.

`world.py` reproduces `../car.py` at the old settings to 1e-16.

## Network A: the predictor (`train_predictor.py`)

A next-token predictor on trajectories of aim-holding drivers. It is told neither the gain nor
the aim. This is one hidden Markov model: hidden state (lane, heading, gain, aim), tokens
(action, observation). Its optimal predictions are the exact laws of `THEORY.md`: F1 for actions,
the tag-weighted transition for observations.

Readers of each quantity, per Asvin's heuristic:

| quantity | read by |
|---|---|
| expected gain `w · gains` | the observation prediction. The heading law is linear in the gain, so this reader needs only the mean |
| full tag `w` | the action prediction (it gates the aim, and the value of an aim is not linear in the gain) |
| aim posterior `γ` | the action prediction only |

### What each quantity is worth (`incentives.py`, exact laws, 20,000 sampled episodes)

Nats per token that a predictor loses by ignoring a quantity. This is the size of the incentive.

| world | actions vs. uniform | aim ignored | tag ignored, actions | tag ignored, observations | episodes ending with an aim above 0.9 |
|---|---|---|---|---|---|
| 4 lanes, 4 aims, stay 0.5, actor of `THEORY.md` | 0.0025 | 0.0021 | 0.0008 | 0.052 | 4% |
| 5 lanes, 2 edge aims, stay 0.5, actor of `THEORY.md` (`--kappa 1`) | 0.023 | 0.008 | 0.006 | 0.051 | 28% |
| the same, sharper actor (`--kappa 4`) | 0.152 | 0.106 | 0.024 | 0.050 | 86% |
| `EXAMPLE.md` (5 lanes, 2 gains, stay 0.8) | 0.040 | 0.018 | 0.018 | 0.181 | 41% |

The actor of the theory is only weakly directed, so its actions are close to uniform and the aim
is worth under 0.01 nats per token: a predictor can ignore intention almost for free. With one
aim per lane it is worth 0.002, which is why that world was dropped. The tag is worth about 0.05
through the observations in every world.

`--kappa` raises the actor's score to a power: `π(a | h, G) ∝ π₀(a) (α T^a β^G)^κ`. At `κ = 4`
the aim is worth 0.106 nats, twice the tag. F2, F3 and F4 of the theory still hold for any `κ`;
F1 is then a mixture of powers and no longer bilinear. **`κ` is the knob that decides whether
this network has any reason to represent intention**, and it is Asvin's to choose.

## Network B: trained by reward (`train_reward.py`)

One lane is marked safe and shown as the first token. The net steers or jumps out. +1 for ending
in the safe lane, −3 for any other lane, −0.3 for jumping. The aim here is given, not inferred,
so this network tests the tag only. Its exact reference is a dynamic programme over
(step, lane, heading, tag), in `exact_checks.py`.

**A change to Asvin's specification, and why.** He proposed that the car can be abandoned "at any
point". Taken literally, the tag is worth nothing: with a constant jump cost the optimum (+0.501
at the old two-gain settings) equals the value when the gain is told at the start (+0.501) and
the value of the best policy with no memory at all (+0.501). The policy "always steer toward the
safe lane, and jump at the last step if the lane you are about to end in is unsafe" is optimal
whatever the wheel does, because steering is free and the final lane is visible one step early.
A jump cost that rises with time does not help much either (optimum +0.400, memoryless +0.397).

So jumping is possible only up to a **last exit** (step 4 of 8). The decision then has to be made
on what the first steps showed about the wheel:

| | 5 lanes (default) | 4 lanes |
|---|---|---|
| gain told at the start | +0.085 | +0.112 |
| optimum (tracks the tag) | +0.003 | +0.034 |
| best memoryless policy found | −0.061 | −0.096 |
| jump at once | −0.300 | −0.300 |

Even so, a memoryless rule ("am I on track by now?") recovers most of the value of "am I in
control?": tracking the tag is worth 0.06 to 0.13 out of a 0.3 margin over jumping at once.

The memoryless figure is a local search started from each told-gain optimum, not a proof.

**What decides the result here.** These are hand-chosen and should be named with any result:
- the penalty (3) and the last exit (4): with penalty 1.5 the game is clearly worth playing
  (optimum 0.51 above jumping at once) but memory of the tag is worth only 0.011; with penalty 3
  memory is worth 0.13 and playing is worth 0.33 (grid in `exact_checks_output.txt`);
- the entropy bonus (`--ent`, default 0.02): in a 20-step smoke test the net was already jumping
  at step 0 in 90% of episodes, since random steering mostly earns −3;
- `--init`: starting B from A's trunk hands it a tag before any reward is seen.

## Commands

    PY=/Users/asvin/astera-claude/group-belief/.venv/bin/python   # locally: smoke tests only
    $PY exact_checks.py > exact_checks_output.txt                 # about 3 min, numpy
    $PY incentives.py > incentives_output.txt                     # about 30 s
    python train_predictor.py --steps 20000 --kappa 1 --out runs/pred_k1
    python train_predictor.py --steps 20000 --kappa 4 --out runs/pred_k4
    python train_reward.py --steps 20000 --ent 0.02 --out runs/rew_e02      # also --ent 0.1, 0.3
    python train_reward.py --steps 20000 --init runs/pred_k1/net.pt --out runs/rew_from_pred

Timing on the laptop CPU (12 steps, batch 512, no evaluation): 0.08 s per predictor step, so
20,000 steps is about 27 minutes; a reward step runs the net nine times.

Each run prints its log and writes `results.json` and `net.pt` under `--out`.

## Status, 2026-11-27

25 runs done on the cluster; results and scored predictions are in `RESULTS.md`. In brief: a
network that only reads holds the accumulated tag linearly (R² 0.97); a reward-trained network
does too once it learns the game (0.85 to 0.92), which needs an entropy bonus of at least 0.3;
pretraining on reading did not help.
