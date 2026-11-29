# Sprite game: predictions

Each block is written before the runs it concerns and is not edited afterwards.

## Cycle 1, written 2026-11-28 before launch

Seen so far: `exact_output.txt`, and a 20-step smoke test in which the net began to learn.
World: ring of 7, 3 sprites, 10 steps, press followed with probability q = 0.7, cue reliability r.
Exact references at r = 0 / 0.5 / 0.8 / 0.95 / 1: optimum 0.578 / 0.611 / 0.646 / 0.673 / 0.684;
best frame-only policy 0.482 / 0.540 / 0.620 / 0.667 / 0.684. So the tag is worth
0.096 / 0.071 / 0.027 / 0.005 / 0.

The claim under test: **the policy uses the tag in proportion to what the tag is worth beyond the
visible substitutes.** It fails if use is flat in r, or if use is high where the tag is worthless.

1. No collapse: every run ends with greedy return at or above its frame-only reference.
2. At r = 0 the nets end above the frame-only figure by at least half the gap (greedy ≥ 0.53).
3. Use falls with r. History-swap "follows" rate (same frame, two sprites' pasts exchanged, cases
   where the exact optimum flips): ≥ 0.6 at r = 0, ≥ 0.4 at r = 0.5, ≤ 0.3 at r = 0.8, ≤ 0.1 at
   r = 0.95. The use index on contested states is ordered the same way.
4. Representation falls more slowly than use. Tag at the sprite's own token, part beyond the last
   step and the cue: R² ≥ 0.6 at r = 0 and still ≥ 0.2 at r = 0.95, because the value head needs to
   know whether the cue was wrong even when the policy does not.
5. Without the value loss: at r = 0 the tag is still represented (beyond-last-step R² ≥ 0.5),
   since the policy needs it; at r = 0.8 it is at least 0.2 lower than with the value loss.
6. Cross-slot: a probe fitted on two sprites' tokens transfers to the third with at least half the
   own-slot R² at r = 0. Confidence 50%. This would mean one shared direction for "this one is me".
7. Entropy bonus 0.05 against 0.01 at r = 0: no qualitative difference.

## Cycle 2, written 2026-11-28 after cycle 1 and before launch

**What cycle 1 showed** (20 runs, q = 0.7, entropy 0.01 unless stated): use falls with the cue's
reliability. History-swap "follows" by r = 0 / 0.5 / 0.8 / 0.95: 0.80 / 0.54 / 0.16 / 0.00 (means
of 3 seeds). The representation beyond the last step fell with it (0.60 / 0.40 / 0.25 / 0.10),
against prediction 4. Entropy 0.05 was much better than 0.01 (follows 0.99, return 0.574 against
an optimum of 0.578), against prediction 7. No shared direction across slots, against prediction 6.

**The hypothesis this suggested, fitted to cycle 1 and so not yet tested.** The net's regret per
decision was about the same at every r: 0.0010 to 0.0023, mean 0.0013, wherever the frame-only
policy's regret was larger than that; at r = 0.95 it sat at the frame-only level (0.0005 against
0.0006). So: *a training recipe has a resolution ε, a return it cannot resolve, and a variable is
used to the extent its exact price exceeds ε.* For entropy 0.01 and 20,000 steps, ε ≈ 0.013 in
return. Predicted return = max(frame-only, optimum − ε).

**Tests.** All with the 20,000-step, entropy-0.01 recipe unless stated.

8. Other press reliabilities. Predicted greedy return, from the exact tables and ε = 0.013:

   | q | r | optimum | frame-only | price | predicted return | predicted swap "follows" |
   |---|---|---|---|---|---|---|
   | 0.5 | 0 | 0.411 | 0.355 | 0.057 | 0.398 | 0.40 |
   | 0.5 | 0.5 | 0.441 | 0.408 | 0.032 | 0.428 | 0.20 |
   | 0.5 | 0.8 | 0.480 | 0.470 | 0.010 | 0.470 | ≤ 0.05 |
   | 0.5 | 0.95 | 0.507 | 0.505 | 0.001 | 0.505 | 0 |
   | 0.9 | 0 | 0.751 | 0.638 | 0.113 | 0.738 | 0.85 |
   | 0.9 | 0.5 | 0.785 | 0.702 | 0.082 | 0.772 | 0.65 |
   | 0.9 | 0.8 | 0.813 | 0.770 | 0.043 | 0.800 | 0.28 |
   | 0.9 | 0.95 | 0.832 | 0.821 | 0.010 | 0.821 | ≤ 0.05 |

   The swap column assumes use is a function of price alone, read off cycle 1's four points.
   The hypothesis fails if returns miss by more than 0.01 in most cells, or if the same price
   gives clearly different use at different q. A rival: ε is relative (about 2.3% of the optimum),
   which predicts slightly more use at q = 0.5 and less at q = 0.9; the cells at price 0.010
   separate the two only weakly.
9. Resolution moves with the recipe. At q = 0.7, r = 0.8 (price 0.027): 5,000 steps gives no use
   (follows ≤ 0.05); 50,000 steps gives more than 20,000 did (follows ≥ 0.3).
10. Entropy 0.05 has a finer resolution (one run: regret 0.0002 per decision). At q = 0.7 it gives
    follows ≥ 0.9 at r = 0.5, ≥ 0.6 at r = 0.8, and some use even at r = 0.95 (≥ 0.2).

## Cycle 3, written 2026-11-29 after cycle 2 and before launch

**What cycle 2 showed.** The return formula max(frame-only, optimum − 0.013) held in all 16 new
cells (q = 0.5 and 0.9), with errors from −0.007 to +0.009. But three things did not fit a fixed
resolution: the threshold is soft (cells with price 0.010 captured 30 to 45% of it, not 0);
history-swap following is not a function of price alone (it tracks the cue's reliability more
closely); and 50,000 steps took the price-0.027 cell from 0.16 to 0.71 swap-following. The
training curves show why: every cell was still rising at 20,000 steps.

**The hypothesis now, fitted to cycles 1 and 2.** *Using the tag is learnt in a time inversely
proportional to its price.* Let "captured" be the share of the price the net has (greedy return
above frame-only, over optimum above frame-only). The step at which captured first reaches 0.5:

| price | 0.113 | 0.096 | 0.082 | 0.071 | 0.057 | 0.043 | 0.032 | 0.027 |
|---|---|---|---|---|---|---|---|---|
| t50 (steps, entropy 0.01) | 4k | 7k | 6k | 7.5k | 7.5k | 10k | 12k | 27k |
| price × t50 | 450 | 670 | 490 | 530 | 430 | 430 | 380 | 730 |

and at entropy 0.05: 4.5k, 6k, 18k for prices 0.096, 0.071, 0.027 (products 430, 430, 490).
So t50 ≈ 500 / price, at batch 512 and learning rate 3e-4, for either entropy.

**Tests: extrapolation, never observed.** Captured is now measured by exact regret (1 − net regret
/ frame-only regret on the net's own states), logged 20 times per run. The hypothesis fails if a
t50 falls outside a factor of two of the prediction.

11. Price 0.010 (q = 0.9, r = 0.95, and q = 0.5, r = 0.8; neither used the tag much at 20k):
    t50 = 50,000 steps, so between 25k and 100k. Runs of 120,000 steps, 2 seeds each.
12. Price 0.005 (q = 0.7, r = 0.95; no use at 20k at either entropy): t50 = 100,000, so between
    50k and 200k; by 150,000 steps captured is between 0.4 and 0.8. One run of 150,000 steps.
13. Other ring sizes, q = 0.7: N = 5, r = 0 (price 0.102): t50 = 4.9k. N = 5, r = 0.8 (price
    0.032): t50 = 15.7k. N = 9, r = 0.5 (price 0.062): t50 = 8.1k.
