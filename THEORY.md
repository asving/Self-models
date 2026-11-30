# The self as the region where the loop has traction

Asvin and Claude, 2026-11-24. This is the reference statement of the theory. It is meant to be
rewritten, not appended to. A worked example is in `EXAMPLE.md`; every number there comes from
`car.py`. Status tags: **[exact]** proved here in a line or two and confirmed by enumeration,
**[sim]** confirmed by simulation, **[first-order]** valid for a weak tilt and not checked,
**[conjecture]**.

## 1. What we want

When we play a videogame we identify with the character, and when we drive, our boundary extends
to the car. We learn this in seconds, by a loop of three steps: we intend, we act, and we reflect
on what followed. We want to define, from the agent's side only (its internal states, its
actions, its perceptions), what that loop updates and what the boundary is.

The answer in one sentence: the loop is Bayesian conditioning on one's own action and on its
perceived consequence, and the self is the part of the world on which that conditioning can move
anything.

## 2. Setting

**World.** A controlled hidden Markov model. Hidden state `x ∈ X`, action `a ∈ A`, observation
`o ∈ O`, and matrices

`T^{(o|a)}(x, x') = P(o, x' | x, a)`,   `T^a = Σ_o T^{(o|a)}`  (the next-state law under `a`).

The state has the form `x = (s, θ)`. Here `θ` is fixed within an episode and never observed, and
only it decides how `T^a` depends on `a`. It stands for "which things respond to me".

**Reference policy.** `π₀(a)`, which ignores history. Write `T̄ = Σ_a π₀(a) T^a`.

**Aims.** A finite set of aims. Each aim `G` is an event about the final state, with indicator
function `1_G` on `X`. One aim is drawn per episode from a prior `γ₀`.

**Actor.** Holding aim `G`, at time `t` it acts by

`π(a | h_t, G) ∝ π₀(a) · α_t T^a β^G_{t+1}`,

with `α` and `β` defined below and `h_t` the history of actions and observations. The world is
*not* tilted: the actor aims at `G` and may fail.

## 3. The three internal states

**Belief.** `α_t(x) = P(x_t = x | h_t)`, a measure on states, pushed forward:
`α_{t+1} ∝ α_t T^{(o|a)}`.

**Value of an aim.** `β^G_t(x) = P(G | x_t = x, future actions from π₀)`, a function on states,
pulled backward: `β^G_T = 1_G`, `β^G_t = T̄ β^G_{t+1}`. The pairing `⟨α_t, β^G_t⟩` is the chance of
reaching `G` from here under reference play: "how well am I placed".

**Aim posterior.** `γ_t(G) = P(G | h_t)`, held by anyone who sees the actions but is not told the
aim. For the actor the aim is in the conditional; for this predictor it is on the left, inferred.
A network that predicts its own next action without a goal token is this predictor, of itself.

**Intention.** The single effective value function

`β̄_t = Σ_G γ_t(G) · β^G_{t+1} / ⟨α_t, β^G_t⟩`.

It depends on the history through `γ_t` and `α_t`. This is the state the loop conditions.

## 4. Four facts

**F1. Action law [exact].** `P(a_t = a | h_t) = π₀(a) · α_t T^a β̄_t`.
The predicted action is a bilinear pairing of belief and intention. (Mix the actor's law over
`γ_t`; the normaliser of each term is `α_t T̄ β^G_{t+1} = ⟨α_t, β^G_t⟩`.)

**F2. Factorisation [exact; sim].** `P(x_t, G | h_t) = α_t(x) · γ_t(G)`.
The joint law of a history is `γ₀(G) Π π(a_k | h_k, G)` times a factor that involves only the
world, because the actor's law depends on the history and the aim, never on the hidden state.
Belief and aim are tracked separately and meet only in F1.

**F3. Reflection on the action [exact].** `γ_{t+1}(G) ∝ γ_t(G) · π(a_t | h_t, G)`.

**F4. No aim need come first [exact].** Draw each action from the predictor's own law F1, then
update by F3. The resulting law over whole trajectories equals the law obtained by drawing `G`
from `γ₀` first and acting on it. Nothing observable separates "I had an aim and acted on it" from
"I acted, and inferred an aim from what I did". Under self-sampling `γ_t` is a martingale.
(This is a remark about the model. Whether intention should also have a source outside the loop
is not settled between us.)

## 5. Influence

**Influence operator.** `D^a = T^a − T̄`.

**Consequence form.** For functions `f, f'` on states,

`C_α(f, f') = Cov_{a∼π₀}(α T^a f, α T^a f') = Σ_a π₀(a) (α D^a f)(α D^a f')`.

It is symmetric and positive semi-definite. `C_α(f, f)` is the variance, across actions, of the
forecast of `f`. Its kernel is the set of *inert* functions: those whose forecast no action
changes.

**Tag.** `τ_t(θ) = Σ_s α_t(s, θ)`, the belief's marginal on `θ`. It is an ordinary belief
coordinate about an unusual latent. Because `D^a` depends on `θ`, the form `C_{α_t}` depends on the
tag: where only one value `θ₁` of `θ` gives the action any effect, `C_α = τ(θ₁)² · C_{θ₁}`
**[exact]**.

## 6. The loop

One turn of intention → action → reflection performs two updates.

| step | what happens | formula |
|---|---|---|
| intention | the current `β̄_t` is paired with the belief | F1 |
| action | `a_t` is drawn | F1 |
| reflection on the action | the aim posterior is conditioned on what I did | F3 |
| reflection on the perception | the belief, and with it the tag, is conditioned on what followed | `α_{t+1} ∝ α_t T^{(o\|a)}` |

**Gate on the first reflection [exact].** If `α_t T^a β^G_{t+1}` does not depend on `a` for the
aims `G, G'`, then `γ_{t+1}(G)/γ_{t+1}(G') = γ_t(G)/γ_t(G')`. An aim about something I cannot move,
or cannot move in the time left, is not sharpened by anything I do.

**The two reflections have different gates.** The reflection on the action is gated by *believed*
influence: `α_t`, hence `τ_t`, enters the actor's law. The reflection on the perception is gated
by *actual* influence: the tag moves only when the perception that arrives is better explained
with the action than without it. An agent that wrongly believes it has control forms an aim from
its actions, and keeps what it formed after the perception corrects the tag (`EXAMPLE.md`, §4).

**Rates [first-order].** Write `β^G = 1 + ε f_G` and `Δf = f_G − f_{G'}`. One action shifts the
log-odds of `G` against `G'` by `ε · α D^a Δf`, and the expected information per step is
`(ε²/2) · C_α(Δf, Δf)`. So `C` is the speed at which an aim forms, and by §5 that speed scales with
the square of the tag. The tag itself is fast when the no-action forecast is sharp, since the
log-odds shift is `log P(o | a, θ₁) − log P(o | θ₀)`.

## 7. The boundary

**Definition.** At time `t`, a function `f` of the world's state is *mine at depth `k`*, with
strength `C^{(k)}_{α_t}(f, f)`, where

`C^{(k)}_α(f, f') = Cov_{a∼π₀}(α T^a T̄^{k−1} f, α T^a T̄^{k−1} f')`

and `k` is the least index at which this is nonzero. Depth is the number of pull-backs before an
action can touch `f`. It belongs to a function *at a belief*: from lane 2 of the example, "lane
number" has depth 2, while "is in lane 0" has `C¹ = C² = 0` because lane 0 is more than two steps
away. The self is this graded family of forms, not a set, and it is learnt in context because it
depends on `α_t` through the tag.

**What the boundary gates [exact].** Since `β^G_{t+1} = T̄^{T−t−1} 1_G`, the gate of §6 on an aim
`G` is closed at time `t` exactly when `C^{(T−t)}_{α_t}(1_G, 1_G) = 0`. The index is the time
remaining, not the depth: an aim sharpens only while there is still time for an action to reach
it. So `C` is the region where *intentions* can form.

**What it does not gate.** `C_α` is built from the belief, so it measures believed influence.
Evidence about the tag is governed by the true `θ`. With `τ` small and the wheel in fact
connected, `C_α` is small and one turn of the wheel still carries a likelihood ratio of 9.1. The
boundary an agent holds and the boundary it could discover are different objects; the loop is
what brings the first toward the second.

Depth depends on how finely the chain is modelled. With hand and wheel as separate variables a
car's heading is at depth 3; in `EXAMPLE.md` the wheel sets the heading directly, so heading is
at depth 1 and lane at depth 2.

## 8. Edges

- **The actor is neither optimal nor self-consistent.** `β^G` assumes reference play in the
  future. This keeps F1 bilinear and the backward recursion linear. A sharpness exponent on the
  actor's law would make it more decisive and would break F1.
- **Finite horizon.** `γ_t` need not commit to one aim. `EXAMPLE.md` reports how often it does.
- **Outcome labels are not aims.** Conditioning on the realised outcome instead of the aim tilts
  the world's noise as well and breaks F2 **[sim]**: restricted to episodes that reach their aim,
  the factorisation check fails by 0.26 against a sampling error of 0.025. It should also inflate
  the tag, an illusion of control (Ortega et al. 2021 [abs]); that part is argued, and the one
  simulation run did not show it clearly (excess +0.011), so treat it as unchecked.
- **Unreachable aims.** When `⟨α_t, β^G_t⟩ = 0` the actor's law is undefined; `car.py` falls back
  to `π₀`, and the corresponding term of `β̄` is the constant function 1.
- **Representation is an open empirical question.** F1 says what an optimal predictor must
  output. A network could hold `α` and `β̄` separately or some other sufficient statistic.
- **Not included.** Spatial extent (which points of a segmented body carry the tag) and the
  conjecture relating efferent influence to afferent contact are in
  `archive/notes/INFLUENCE_PAIRING.md` §7, in older notation, and are not restated here. Agency
  and ownership dissociate in people (Kalckert & Ehrsson 2012 [abs]), so that conjecture cannot be a
  definition.

## 9. Extensions under way

- **Networks on the car** (`nets/RESULTS.md`). A network that only reads holds the accumulated
  tag linearly; a reward-trained one does too once it learns the game, but its policy decides
  mostly on position.
- **Networks on the sprite game** (`sprites/RESULTS.md`): which of three sprites is mine? The
  exact optimum is the pairing `Σ_i τ_i Q_i` to within 0.0005. A trained policy uses the tag,
  shown by swapping two sprites' pasts with the frame held fixed. The time to learn to use it is
  inversely proportional to its exact price beyond what the visible frame gives (t50 ≈ 500/price
  for that recipe, checked by extrapolation over a twentyfold range of price). So a tag that looks
  unused after a fixed amount of training may only be cheap.
- **Tags that change and propagate** (`carry/RESULTS.md`). In the carry game a sprite you touch
  becomes yours and what it touches becomes yours at one remove. The tag is then one number per
  belief factor: the expected influence of that sprite, `Σ_h b(h) · gain_i(h)`, where `h` is the
  hidden (body, who-carries-whom) state. A predictor holds each sprite's tag at that sprite's token
  (R² 0.85 to 0.90), holds the body and link beliefs, and updates the tag in step with the exact
  filter when something is picked up or dropped. About 60% of the code is shared across sprites.
  The direction a linear probe finds is not the one the network reads. One level of hierarchy is
  shown; depth 2 was too rare to decode.
- **Influence through another agent.** `notes/tessel-consent-through-meaning.md` (Tessel,
  conjecture): a second agent that infers my aim from my actions carries my influence through
  what an action reveals, not through what it does, and consent is the weight it gives my
  inferred aim. Asvin, 2026-11-27: to be folded in "for further adaptations". One point to settle
  first: `C` is defined under the reference policy, under which actions reveal nothing, so the
  form that measures influence through a reader has to be taken under the policy the reader
  attributes to me.

## 10. Prior work

From a literature search by an Opus 5.5 agent, 2026-11-24. Tags: [full] it read the relevant
section, [abs] abstract only, [mem] from memory. Neither of us has opened these, except that the
existence, title and authors of Ehrlich et al. were confirmed against the arXiv listing.

- **F1 for a known aim is standard:** the forward-backward two-slice posterior with the action as
  a latent input. Toussaint, Harmeling & Storkey 2006, eq. 39 [full], for POMDPs; Levine 2018 §2.3
  [full], for MDPs, with the optimism defect of outcome conditioning.
- **`β` is the desirability function** of Todorov and the `h` of a Doob transform [mem]. This is
  the log-transform duality of Fleming-Mitter and Todorov. It is distinct from Kalman's
  minimum-variance duality, which Kim & Mehta 2024 (arXiv:2405.07650) [full] treat separately;
  they also state that the state of an HMM is a measure and its dual a function.
- **The aim-free intention state** (the agent as a transducer from observations to actions) is
  the ε-transducer causal state of Barnett & Crutchfield 2015, eq. 9 [full].
- **`C`** is a fluctuation-response covariance. For linear systems it is the one-step
  controllability Gramian weighted by the reference policy (the agent's derivation, unchecked),
  the matrix inside linearised empowerment (Tiomkin, Polani & Tishby 2017 [full]). Causal action
  influence (Seitzer et al. 2021 [abs]) is its information-theoretic relative. The inert kernel is
  the exogenous part of an Ex-BMDP (Efroni et al. 2022 [abs]).
- **Closest network result:** Ehrlich, Baltieri, Rosas & Boyd 2026, "Beliefs in feedback: Factored
  representations of interacting agents in transformers", arXiv:2611.02047 [full]:
  factored per-agent beliefs found linearly in transformers; no aims and no self/world notion.
- **Not found by the search:** `β̄` as an intention dual to the belief; `C` as the grade of self;
  the tag as the belief marginal on `θ`; depth by pull-backs; a probe for an exact `β`. The search
  did not cover O'Regan & Noë, Maravita & Iriki, Friston/Seth or the comparator model.
