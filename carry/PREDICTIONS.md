# Carry game: predictions

## Cycle 1, written 2026-11-30 before any full run

Seen: `exact_output.txt` (the tags are worth 0.027 in return to a policy, so by the sprite game's
timing rule a reward-trained net would need on the order of 20,000 steps to half-use them), and a
30-step smoke test of the predictor. To a predictor the tags are worth 0.38 nats per predicted
token, so cycle 1 trains predictors.

1. KL from the exact law below 0.01 nats per token at 30,000 steps (a tag-blind predictor: 0.38).
2. Each sprite's tag (expected influence under the belief available at that token) is linearly
   decodable at the sprite's own token: R² ≥ 0.9; untrained ≤ 0.1.
3. A probe fitted on two slots transfers to the third at ≥ 0.7 of the own-slot R², now that
   positions are slot + time embeddings and the target is computable at every token. Confidence 50%.
4. Structure: "sprite i is my body" R² ≥ 0.9; "sprite i is carried by sprite j" R² ≥ 0.7.
5. Propagation: around a true attachment, the decoded tag of the attached sprite follows the exact
   tag step for step (event-aligned correlation ≥ 0.9), and likewise falls after a drop.
6. Causal: adding the body-belief direction for slot 0 at the press token, scaled to raise the
   decoded belief by Δ, raises the predicted probability that sprite 0 moves as pressed by
   (2/3)·q·Δ within a factor of two. Confidence 50%.
7. Depth 2 is rare; its tag is decoded worse than depth 1 (R² ≥ 0.5).
8. With purely random presses (`--eps 1`) the tags are represented just as well: they come from
   the dynamics, not from the player's purpose.
