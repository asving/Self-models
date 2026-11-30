# The carry game: tags that change and propagate (cycle 1, 2026-11-30)

Six predictor networks, one H200, 30,000 steps each. Numbers are in `runs1/decode1.jsonl`
(`python decode.py <run dirs>`) and `runs1/out/*/log.txt`; exact references in `exact_output.txt`.
Predictions written beforehand: `PREDICTIONS.md`. Weights: on the cluster at
`/mnt/simplex-shared/asvin-self-models/carry-2026-11-30/`. **One cycle only**; see "Not done".

## 1. The game

Three sprites on a ring of seven cells for twenty steps. One is marked as the cargo. My body is one
of the other two, hidden; it follows my press with probability 0.8. A free sprite sharing a cell
with my body, or with anything my body carries, attaches with probability 0.8; a carried sprite
copies its carrier's realised move with probability 0.9; each link breaks with probability 0.1 per
step. Chains reach depth 2. The hidden state is (which sprite is my body, who is carried by whom),
18 states, with an exact filter.

**The tag of a sprite** is its expected influence under that belief: 0.8 at the body, 0.72 at depth
1, 0.648 at depth 2, 0 if free. It is one number per belief factor (per sprite), it changes within
an episode, and it passes along links.

## 2. What the exact layer says

- The filter is calibrated (predicted 0.00 to 0.98 against observed 0.01 to 0.98).
- To a policy the tags are cheap: random play 0.143, hidden state told 0.492, the pairing policy
  0.454, best frame-only policy found 0.425. Price 0.027.
- To a predictor they are dear: a predictor that ignores them loses 0.38 nats per predicted token.
  So this cycle trains predictors of every sprite's next position. Presses come from a player that
  follows the pairing policy with 30% random presses.

## 3. Findings (three seeds of the default 4-layer network unless stated)

**C1. The predictor reaches the exact law.** KL 0.0025 to 0.0038 nats per token, against 0.38 for a
tag-blind predictor. This also checks the exact law against sampled data.

**C2. Each sprite's tag is linearly decodable at that sprite's own token.** R² 0.85 to 0.90
(untrained 0.15), with "this sprite is my body" at 0.87 to 0.93 and "this sprite is carried" at
0.76 to 0.85. With everything knowable from the last step removed (press-match bits, co-move bits,
co-location pattern), the tag is still decoded at 0.58 to 0.65 (untrained 0.06).

**C3. The structure is decodable at the press token.** Body beliefs 0.90 to 0.97; link beliefs
"sprite i is carried by sprite j" 0.64 to 0.81; all three tags 0.78 to 0.88. Depth 2 is not
(0.07 to 0.18): it is rare, and its tag differs little from depth 1.

**C4. The tag propagates in step with the exact filter.** Around 3,337 true attachments, the exact
tag of the attached sprite goes 0.18 → 0.57 at the step of attachment; the decoded tag goes
0.22 → 0.49 (best seed) and tracks it afterwards. Around 2,070 drops, exact 0.59 → 0.40 and decoded
0.54 → 0.38. Event-aligned correlations between decoded and exact curves: 0.975 to 0.995.

**C5. There is a partly shared code for "this one is mine".** A probe fitted on two sprites' tokens
and tested on the third gives R² 0.51 to 0.55 at the last layer, against 0.85 to 0.90 for the
sprite's own slot and 0.05 untrained. In the earlier layers it does not transfer (negative R²).
So with slot + time embeddings and a target computable at each token, about 60% of the own-slot
score carries across slots: a field over objects in part, not wholly.

**C6. The tags come from the dynamics, not from purpose.** With purely random presses the tag is
decoded as well (0.88) and the KL is as low (0.0030).

**C7. The probe direction is not the direction the network reads.** Adding the "sprite 0 is my
body" direction at the press token, scaled to raise the decoded belief by 0.3, changed the
predicted probability that sprite 0 moves as pressed with a slope of 0.01 to 0.04, against an exact
slope of 0.53, at every layer. The network's predictions do depend on the tag (C1), so it uses the
information; it does not use it along the direction a linear probe finds.

**Depth and drop rate.** A 2-layer network is worse on everything (KL 0.014, tag 0.70, no
cross-slot transfer). A drop rate of 0.25 gives similar results (tag 0.83, cross-slot 0.52).

## 4. Predictions, scored

| # | prediction | outcome |
|---|---|---|
| 1 | KL < 0.01 | yes (0.0025 to 0.0038) |
| 2 | own-token tag R² ≥ 0.9; untrained ≤ 0.1 | just short (0.85 to 0.90; untrained 0.15) |
| 3 | cross-slot ≥ 0.7 of own-slot | short: about 0.6 |
| 4 | body ≥ 0.9; links ≥ 0.7 | body yes; links mixed (0.64 to 0.81) |
| 5 | event-aligned correlation ≥ 0.9 | yes (0.975 to 0.995) |
| 6 | patch slope within a factor of two of 0.53 | no: 0.01 to 0.04 |
| 7 | depth 2 decoded at ≥ 0.5 | no: 0.07 to 0.18 |
| 8 | random presses: tags as well represented | yes |

## 5. Not done

- **Only one of the planned three cycles.** This session ran out of working context after it.
- **No reward-trained network** on this game. By the sprite game's timing rule the tags, worth
  0.027 in return, would take on the order of 20,000 steps to half-use.
- **No working causal handle.** C7 shows the probe direction is not it. Candidates: patch
  activations from a matched episode instead of adding a direction; fit the direction on the output
  side; or the input-side swap test used in the sprite game.
- **The hierarchy is only shown one level deep.** Depth 2 occurs too rarely here to decode.
- **No codex review of this code** (the sprite code was reviewed; this was not).
- The untrained control for the own-token tag is 0.15, not near zero: position and co-location
  already carry some of it.
