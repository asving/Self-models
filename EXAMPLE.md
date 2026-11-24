# Worked example: is the wheel connected, and where am I going?

Companion to `THEORY.md`. Every number below is printed by `car.py`
(`/Users/asvin/astera-claude/group-belief/.venv/bin/python car.py > car_output.txt`, numpy only,
about 5 s on the laptop; output saved in `car_output.txt`).

## 1. The situation

You are behind the wheel of a car on a five-lane road. The car may be in self-driving mode, in
which case the wheel in your hands is disconnected, and you have not been told. Eight steps ahead
the road forks: the leftmost lane goes one way and the rightmost the other. You have not
consciously decided which way to go.

Two things are unknown, and they are different kinds of thing. *Is this car mine to steer?* is a
fact about the world. *Where am I going?* is a fact about you. The theory says the same loop
settles both, and that the second can only be settled inside what the first allows.

## 2. The model

| | |
|---|---|
| lane | `ℓ ∈ {0, 1, 2, 3, 4}`, seen exactly |
| heading | `left, straight, right`, seen exactly |
| action | wheel `L`, `-`, `R`; reference policy `π₀` uniform |
| hidden `θ` | `mine` (wheel connected) or `not`; prior 0.5 each |
| lane rule | next lane = lane + current heading, clipped at the edges |
| heading rule, `mine` | next heading = the action with probability 0.9; otherwise it drifts |
| heading rule, `not` | it drifts whatever you do |
| drift | heading stays with probability 0.8, moves to each other value with probability 0.1 |
| aims | `left`: lane 0 at step 8; `right`: lane 4 at step 8; prior 0.5 each |
| start | lane 2, heading straight |

In the notation of `THEORY.md`: the state is `x = (ℓ, heading, θ)`, the tag is `τ = P(mine)`, the
aim posterior is `γ = P(aim is left)`, and the actor with aim `G` draws its action from
`π₀(a) · α T^a β^G`.

**What is idealised.** Space, time and steering are discrete. Lane and heading are seen exactly,
so the belief over the road is a point and the only uncertain part of the belief is the tag;
the example therefore says nothing about how a belief over states and an intention would be read
out together. There are two aims. The actor scores an action assuming random play afterwards.

## 3. One turn of the loop, by hand

**Intention.** Before anything has happened the two aims are equally likely, and by symmetry the
predicted action is uniform.

**Action.** Suppose the wheel goes left.

**Reflection on the perception.** If the wheel is connected, the heading goes left with
probability `0.9 + 0.1 × 0.1 = 0.91`; if not, with probability `0.1`. So:

- the heading goes left: the odds for `mine` multiply by 9.1, and the tag goes from 0.50 to 0.90;
- the heading stays straight: the odds multiply by `0.08 / 0.8 = 0.1`, and the tag goes to 0.09.

One turn of the wheel nearly settles whose car it is. Holding the wheel straight would have
taught almost nothing: the heading stays straight with probability 0.98 if connected and 0.80 if
not, a ratio of 1.22. *You learn what is yours by trying to change it.*

**Reflection on the action.** Turning left is likelier under the aim `left` than under `right`,
so `γ` moves from 0.50 to 0.60. Had you been sure the wheel was connected, the same turn would
have moved it to 0.72: the aim update is scaled by the believed influence.

## 4. Two episodes

Both episodes use the same random seed and the same true aim (`left`). The columns show what a
predictor holds who sees the actions and the road but is told neither `θ` nor the aim.

**Wheel connected.**

| t | lane | heading | τ (mine) | γ (left) | predicted P(L, -, R) | does | heading becomes |
|---|---|---|---|---|---|---|---|
| 0 | 2 | straight | 0.500 | 0.500 | .33 .33 .33 | L | left |
| 1 | 2 | left | 0.901 | 0.596 | .31 .32 .37 | R | right |
| 2 | 1 | right | 0.988 | 0.386 | .31 .31 .38 | L | left |
| 3 | 2 | left | 0.999 | 0.699 | .34 .30 .36 | L | left |
| 4 | 1 | left | 0.999 | 0.990 | .39 .39 .23 | - | straight |
| 5 | 0 | straight | 1.000 | 0.991 | .40 .40 .20 | L | left |
| 6 | 0 | left | 1.000 | 0.993 | .48 .48 .05 | L | left |
| 7 | 0 | left | 1.000 | 0.995 | .33 .33 .33 | R | left |
| 8 | 0 | left | 1.000 | 0.995 | aim reached | | |

- **The tag is settled in two steps** (0.50 → 0.90 → 0.99).
- **The aim wavers, then commits.** An early turn to the right pulls `γ` down to 0.39. Two turns
  to the left, made when the tag is already near 1 and the fork is closer, take it to 0.99. The
  aim becomes legible only after the car is known to be yours.
- **Once in lane 0, `L` and `-` are predicted equally.** Both keep the car in lane 0; only `R`
  would lose it. The intention is about the lane, not about the wheel.
- **At the last step the prediction is uniform again.** The action at step 7 changes the heading
  at step 8, which can no longer change the lane. The lane is at depth 2, so with one step left
  the intention is inert, and the gate of `THEORY.md` §6 closes.

**Wheel not connected.**

| t | lane | heading | τ (mine) | γ (left) | predicted P(L, -, R) | does | heading becomes |
|---|---|---|---|---|---|---|---|
| 0 | 2 | straight | 0.500 | 0.500 | .33 .33 .33 | L | straight |
| 1 | 2 | straight | 0.091 | 0.596 | .34 .33 .33 | R | straight |
| 2 | 2 | straight | 0.010 | 0.577 | .33 .33 .33 | L | straight |
| 3–7 | 2 | straight | ≤ 0.001 | 0.58 | .33 .33 .33 | (any) | straight, then right at the end |
| 8 | 2 | right | 0.002 | 0.579 | aim missed | | |

- **The tag collapses as fast as it rose** in the other episode (0.50 → 0.09 → 0.01).
- **The aim posterior freezes at 0.58.** The first turn was made while the wheel was half
  believed to be connected, so it left a trace. After that, nothing done at the wheel says
  anything about where you are going, and the predicted action is uniform for the rest of the
  episode.
- **The trace outlives the belief that made it.** `γ` stays at 0.58 after the tag has fallen to
  zero. Reflection on the action is gated by believed influence, reflection on the perception by
  actual influence.

## 5. Across many episodes

Here no aim is drawn at all. Each action is sampled from the predictor's own law and then
conditioned on (`THEORY.md`, F4). 4000 episodes per row.

| wheel | mean final τ | share with an aim above 0.9 | median max(γ) | ends in the lane of the likelier aim |
|---|---|---|---|---|
| connected | 0.988 | 0.85 | 0.988 | 0.836 |
| not connected | 0.013 | 0.02 | 0.604 | 0.254 |

For comparison, random play reaches a given edge lane with probability 0.205 when the wheel is
connected and 0.264 when it is not.

With the wheel connected, 85% of episodes end committed to an aim that nobody chose in advance,
and 84% of all episodes end in the lane of their likelier aim. Without it, 2% commit and arrival is at the chance rate. An
intention crystallises out of noise, and only where there is influence.

## 6. The boundary, as numbers

At the start, with the consequence forms of `THEORY.md` §5 and §7:

| tag τ | `C¹`(heading is left) | `C¹`(lane) | `C²`(lane) |
|---|---|---|---|
| 1.0 | 0.180 | 0 | 0.540 |
| 0.5 | 0.045 | 0 | 0.135 |
| 0.0 | 0 | 0 | 0 |

The heading is mine at depth 1 and the lane at depth 2. Both strengths scale with `τ²`, so the
boundary is drawn by the tag and is redrawn within two steps of taking the wheel.

## 7. What was checked, and how

| claim | check | result |
|---|---|---|
| F1, mixture form of the action law | all trajectories of length 3, exact | max error 2e-16 |
| F4, self-sampling = aim drawn first | all trajectories of length 3, exact | max error 1e-17 |
| F2, belief and aim factor | 120,000 simulated episodes of length 4 in a world coded without the matrices; `θ` and aim drawn independently; empirical `P(θ, aim \| first 2 steps)` against `τ ⊗ γ` on the 17 histories with ≥ 1500 samples | max difference 0.012, one-sigma sampling error 0.013 |
| the F2 check can fail | the same comparison on only the episodes that go on to reach their aim (outcome conditioning), 10 histories with ≥ 400 samples | max difference 0.258, one-sigma 0.025: it fails, as it should |
| `C ∝ τ²` | direct evaluation | exact in the table above |
| the actor is goal-directed | exact dynamic programme, wheel connected and known | reaches its aim with probability 0.858 against 0.205 for random play |

Not checked: the first-order rate formula of `THEORY.md` §6, and anything about what a trained
network represents. The two traces are single samples (seed 3), chosen before looking at others.
The numbers that decide how sharp everything looks are the wheel's reliability (0.9), the drift
stickiness (0.8) and the horizon (8).
