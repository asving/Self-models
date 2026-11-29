# The sprite game: when does a trained policy use its tag?

53 reward-training runs in three cycles, 2026-11-28 and 29, on one H200. Every number is in
`summary_output.txt` (`python summarize.py`, which reads `runs/*/results.json` and
`reanalysis1.jsonl`) or `exact_output.txt` (`python exact.py`). Predictions were written before
each cycle and are in `PREDICTIONS.md`. Weights are not in the repo; they are on the cluster at
`/mnt/simplex-shared/asvin-self-models/sprites-2026-11-29/`.

## 1. The game

Three sprites move on a ring of seven cells for ten steps. One of them, hidden, is mine: each
step I press left, stay or right, and my sprite moves as pressed with probability `q`; otherwise
it moves at random, as the other two always do. A cue names one sprite at the start and is right
with reliability `r` (`r = 0`: no information; `r = 1`: identity is visible). The return is the
fraction of steps my sprite spends on a marked goal cell. Random play gives 0.143.

**The tag** is the posterior over which sprite is mine. It is exact and simple:
`τ_i ∝ prior_cue(i) · ρ^{c_i}`, where `c_i` counts the steps on which sprite `i` moved as I
pressed and `ρ = (1 + 2q)/(1 − q)`.

**The price of the tag** is the exact optimum minus the return of the best policy that sees only
the current frame, the cue and the step (found by local search, so the price is an upper bound).
Raising `r` lowers the price from 0.096 to 0 at `q = 0.7`.

**Captured** is the share of that price a network has: (greedy return − frame-only) / price.

## 2. What the exact layer says

- The optimum of this partially observed game equals, to within 0.0005 in every setting, the
  policy that presses to maximise `Σ_i τ_i · Q_i(position of sprite i, press)`, where `Q_i` is the
  value for a player who knows sprite `i` is theirs. This is the pairing of `THEORY.md` (belief
  × value), and here it is the exact read-out to compare a network against.
- A policy with no tag at all does well: with no cue it reaches 0.482 against an optimum of 0.578
  (`q = 0.7`). It holds whenever any sprite is on the goal and otherwise presses left or right
  depending on the frame (`checks_after_output.txt`, item 5). Seven searches from different
  starts agree on this reference to 0.001 in four cells, including the three cheapest (item 4).
- Checks: the dynamic programme equals brute-force expectimax on a tiny instance (0.574280 both)
  and a simulation of its own policy (0.4405 against 0.4407 ± 0.0006). Codex reviewed the code
  blind and confirmed the programme and the indexing.

## 3. Findings

**F1. A trained policy uses the tag, causally.** Hold the current frame and cue fixed and exchange
the past trajectories of two sprites. Take the cases where the exact optimum then changes its
press and the network had pressed correctly before the swap (92 to 99% of them). The network
changes to the new press in 80% of these with no cue (`q = 0.7`, 3 seeds, 20,000 steps), and in
98 to 99% with a larger entropy bonus.

**F2. The time to capture the tag's price is roughly inversely proportional to that price.** Let
t50 be the first training step at which captured reaches 0.5. Over 31 runs the price ranges from
0.005 to 0.113 and t50 from 4,000 to 75,000 steps, while price × t50 stays between 363 and 1,017
(median 561). A log-log fit gives t50 = 872 · price^(−0.85), with a 95% bootstrap interval for
the exponent of −0.94 to −0.76, so somewhat shallower than exactly inverse. The rule holds across
press reliabilities (0.5, 0.7, 0.9), cue reliabilities, two entropy bonuses and three ring sizes.

*Whole curves collapse, not only the crossing.* Plotted against price × step, captured from all
runs falls on one curve: median 0.10 at 100 to 200, 0.49 at 400 to 500, 0.68 at 800 to 1,000,
0.92 at 1,700 to 2,300, and the cheapest runs (price ≤ 0.011) follow it (`checks_after_output.txt`,
item 2). The cycle-2 formula "optimum − 0.013 at 20,000 steps" is the same statement.

*The slow part is about identity.* With identity visible (`r = 1`) the network reaches the told
optimum by the first evaluation, at 2,000 steps, and in every other cell it reaches the frame-only
level by 7,500 steps at the latest (item 1). What takes 500/price steps is the part of the return
that needs the tag.

*An open contradiction.* Captured is not a tag-specific measure, and the tag-specific one,
swap-following, does not follow price: at equal price it is up to three times higher at lower `q`,
and one cell captures 0.79 to 0.88 while following only 0.33 to 0.40 of swaps. So part of what is
captured may come from behaviour that the swap test does not see. Unexplained.

*It was tested by extrapolation.* The rule t50 ≈ 500/price was fitted to cycles 1 and 2, where
prices were 0.027 and above. Cycle 3 then ran cells that had shown little or no use at 20,000
steps:

| cell | price | predicted t50 | observed t50 | captured at the end |
|---|---|---|---|---|
| `q` 0.9, `r` 0.95 (2 seeds) | 0.010 | 48,000 | 36,000 and 54,000 | 0.88, 0.79 (120k steps) |
| `q` 0.5, `r` 0.8 (2 seeds) | 0.010 | 50,000 | 36,000 and 54,000 | 0.95, 0.91 (120k steps) |
| `q` 0.7, `r` 0.95 | 0.005 | 92,000 | 75,000 | 0.96 (150k steps) |
| ring of 5, `r` 0 | 0.102 | 4,900 | 10,000 | 0.89 (20k steps) |
| ring of 5, `r` 0.8 | 0.032 | 15,700 | 20,000 | 0.81 (40k steps) |
| ring of 9, `r` 0.5 | 0.062 | 8,100 | 9,000 | 0.79 (20k steps) |

Seven of eight are within the stated factor of two. The ring-of-5 cell with no cue is at 2.03.

**F3. So "not used" at a fixed training length means "not yet learnt".** At 20,000 steps the
network ignored the tag wherever the cue was 95% reliable (swap-following 0.00 to 0.01). At
150,000 steps the same cell follows 81% of swaps and captures 96% of a price of 0.005. A fixed
recipe looks as if it had a resolution: at 20,000 steps and entropy 0.01, greedy return equalled
max(frame-only, optimum − 0.013) within 0.01 in all 16 cells of cycle 2. That resolution is a
snapshot of F2, not a threshold.

**F4. The representation grows with use.** The part of the tag not knowable from the last step
and the cue, probed linearly at each sprite's own token, has R² 0.54 / 0.35 / 0.22 / 0.09 at
`r` = 0 / 0.5 / 0.8 / 0.95 after 20,000 steps (`q = 0.7`), and 0.40 in the `r` = 0.95 cell after
150,000 steps. Untrained controls are at 0.00.

**F5. No reliable shared direction for "this one is me".** A probe fitted on two sprites' tokens
and tested on the third gives R² from −0.96 to 0.55 across the 20 runs with `r` ≤ 0.5, against
0.44 to 0.87 for a probe fitted on the sprite's own slot. Some runs share part of the code across
slots; most do not. This does not settle whether the tag is a field over objects. The probe's
target is the posterior after the whole frame, which only the last sprite's token can compute, so
fitting on the first two slots and testing on the third mixes two targets (codex's third
finding). A fair test needs the posterior available at each token, or an architecture with
slot-relative positions. Not done.

**F6. The recipe matters.** Entropy bonus 0.05 captures 96% where 0.01 captures 85%, at the same
t50. Removing the value loss lowers swap-following from 0.80 to 0.37 at `r = 0`; that comparison
also changes the baseline's variance, so it does not show that the value head is what helps.

## 4. What this says about the car

In `../nets/RESULTS.md` the reward-trained policy decided on position and barely used the tag,
and I read that as position substituting for the tag. F2 gives a second reading: the tag's price
to the policy there was small, and 20,000 steps may simply not have been enough. **[conjecture;
no long car run was made]**

## 5. Predictions, scored

| # | prediction | outcome |
|---|---|---|
| 1 | no collapse | yes, in all 53 runs |
| 2 | at `r = 0`, greedy ≥ 0.53 | yes (0.561 to 0.567) |
| 3 | swap-following falls with `r`: ≥ 0.6, ≥ 0.4, ≤ 0.3, ≤ 0.1 | yes (0.80, 0.54, 0.16, 0.00) |
| 4 | representation falls more slowly than use (≥ 0.2 at `r` 0.95) | no (0.09) |
| 5 | without the value loss the tag is still represented at `r = 0` (≥ 0.5) | no (0.35) |
| 6 | cross-slot transfer at half the own-slot R² | no: in 2 of 20 runs |
| 7 | entropy 0.05 no different from 0.01 | no: clearly better |
| 8 | return = max(frame, optimum − 0.013) at `q` 0.5 and 0.9; use a function of price alone | returns yes (16 of 16 within 0.01); use no (same price, up to three times the swap-following at lower `q`) |
| 9 | 5,000 steps: no use; 50,000: more than 20,000 | yes (0.02; 0.71 against 0.16) |
| 10 | entropy 0.05 uses the tag at `r` 0.8 (≥ 0.6) and 0.95 (≥ 0.2) | no (0.47; 0.00) |
| 11 | price 0.010: t50 between 25k and 100k | yes, all four runs |
| 12 | price 0.005: t50 between 50k and 200k; captured 0.4 to 0.8 at 150k | t50 yes (75k); captured higher (0.96) |
| 13 | other ring sizes: t50 within a factor of two of 4.9k, 15.7k, 8.1k | 10k (2.03, just outside), 20k, 9k |

## 6. Not shown, and what went wrong

- **One architecture, one optimiser, one batch size.** The constant 500 will depend on them.
- **Cycle 3 has one seed in four of its six cells.**
- **t50 is coarse**: evaluations are 1,000 to 7,500 steps apart. Cycles 1 and 2 take the first
  crossing of a noisy return curve (4,096 episodes), which biases t50 early; cycle 3 uses exact regret.
- **Swap-following is not explained by price.** At equal price it is higher at lower `q`, and in
  the `q` 0.9, `r` 0.95 cell it is 0.33 to 0.40 while captured is 0.79 to 0.88.
- **Nothing here concerns the aim.** These networks are given the goal.
- **No mechanism.** The probes locate a representation; nothing was patched.
- **Why 1/price?** A plausible reason is that the policy gradient on the tag-dependent behaviour
  is proportional to the advantage it buys. Not derived, not tested.
- **Two checkpoints are corrupt** (`r0.0_noval_s1`, `q0.5_r0.0_s0`): the two-way file sync
  re-uploaded partial local copies over them. Their results were computed before that.
- **Cycle 3 was run twice.** A stray sync process deleted its first outputs. The second run used
  the same code and the same, unedited predictions.
- **Cycle 1's numbers are from the re-analysis** made after codex found two flaws in
  `analyze.py` (last-step leakage in the residual probe; tie handling in the swap test). One
  cycle-1 run (`r0.0_noval_s1`) could not be re-analysed and is marked `*` in the table.
