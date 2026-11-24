# Influence as a pairing between intention and belief

Asvin and Claude, 2026-11-23. A synthesis of one conversation, written to be rewritten.
Status of each claim is marked: **[checked]** numerically, **[derived]** on paper, **[conjecture]**.

## 1. The question

When we play a videogame we identify with the character, and when we drive, the boundary of
self extends to the car. Both identifications are learnt in seconds, by acting and watching what
changes. We want a precise object, defined from the network's side only (activations, action,
perception; no "real world"), that a network could compute in context and that marks which parts
of what it perceives are *its own*.

The answer proposed here: the object is a pairing between two kinds of internal state, the
belief and the intention, and "influence" is how that pairing varies with the action.

## 2. The loop

A recurrent agent emits an action `a_t` and receives a perception `o_{t+1}`. Everything between
the two is opaque to it:

```
 intention ──(weights)──> a_t ──[ opaque, varies per episode ]──> o_{t+1} ──(weights)──> belief
```

Only the bracketed leg can differ between episodes. "World" is the name for the part of the loop
whose response is not stored in the weights and has to be inferred each time.

## 3. Belief and intention, exactly

**Setting.** A controlled HMM: hidden states `S`, actions `A`, observations `O`, and matrices
`T^{(o|a)}(s,s') = P(o, s' | s, a)`. Write `T^a = Σ_o T^{(o|a)}`. Actions are drawn from a prior
policy `π₀(a)` that ignores history (say uniform). A goal `G` is an event about the future, for
example `s_T ∈ g`.

**Belief** (computational mechanics, unchanged). The row vector

`α_t(s) = P(s_t = s | o_{≤t}, a_{<t})`,   `α_{t+1} ∝ α_t T^{(o|a)}`.

It is the sufficient statistic of the past for the future, and it is pushed *forward* by `T`.

**Intention** (the proposed dual). The column vector

`β_t(s) = P(G | s_t = s)`,   `β_t = Σ_a π₀(a) T^a β_{t+1}`,   `β_T = 1_g`.

It is the sufficient statistic of the goal for the present, and it is pulled *backward* by the
same `T`. Belief is a measure on hidden states; intention is a function on them. They live in dual
spaces.

**The pairing.** `⟨α_t, β_t⟩ = P(G | past)`, and with the action inserted,

`Φ_t(α, a, β) = α_t T^a β_{t+1} = P(G | past, a_t = a)`.

**Proposition [standard; checked].** This is the two-slice smoothing posterior of an HMM with the
action as a latent input (see section 10). The action law of the goal-conditioned process is

`P(a_t = a | past, G) ∝ π₀(a) · α_t T^a β_{t+1}`.

So a sequence model trained by plain next-token prediction on trajectories labelled with their
outcome `G` has an optimal action prediction that is *bilinear* in `(α, β)`. This is the sense in
which intention is as exact as belief: there is a ground truth to compare activations against.
Check: enumeration over all futures on a random model (3 states, 2 actions, 2 observations,
horizon 4) agrees with the formula to 2e-16. The enumeration uses the same matrices, so it tests
the algebra, not the model. Run `python notes/influence_pairing_check.py` (needs numpy).

**Two sanity cases.**
- *Pure prediction.* With no goal, `β ≡ 1`, the action law is `π₀`, and there is one intention
  state. Pretraining has no intention variables. **[derived]**
- *No influence.* If `T^a` does not depend on `a`, then `Φ` does not depend on `a` and the action
  law is `π₀` whatever the goal. An intention exists but is inert. **[derived]**

**What is not new.** That the filter and the value function are adjoint is the Kalman/Todorov
duality and the backward message of control-as-inference; `notes/ACTION_PERCEPTION_DUALITY.md`
(2026-09-21) already records it for this project, with literature. Computational mechanics has
ε-transducers for input-output processes. I recalled these from memory and did not re-read them.
What this note adds is sections 4 to 7: reading *influence* off the pairing.

**Edges.**
- `β_t = T̄^{T−t} 1_g`, with `T̄ = Σ_a π₀(a) T^a`, depends on the goal and the time remaining, and
  not on the past. Intention states vary across goals, not across histories. Decoding `β` from a
  goal token and a position is therefore nearly free; the test with content is the read-out.
- An optimal predictor need not hold `α` and `β` separately. It could run the tilted filter
  `α̃ ∝ α ⊙ β` and compute the action law from that. Which is represented is an empirical question.
- The definition needs a goal that is an event and a prior policy that ignores history. With a
  history-dependent prior, `β` becomes a function on beliefs, not on hidden states.
- Conditioning on success also conditions the world's noise, so this agent is optimistic in
  stochastic worlds. That is a known defect of the inference view of control.
- A definition that needs no goal: the intention state is the causal state of the *agent* viewed
  as a transducer from observations to actions (pasts are equivalent when they give the same law
  of future actions given future observations). In the setting above it is a function of
  `(α, β)`. **[conjecture that this is the right general form]**

## 4. Influence

**Notation.** Three objects must be kept apart: the belief `α`, the goal-intention `β`, and the
motor command `a` (written `u` when it is a held internal copy, as in section 5). In the
conversation "intention" meant `u`; in section 3 it means `β`. The response `J = ∂z/∂u` of the
conversation is the belief-side contraction below.

**Definition.** The influence operator is the variation of the transition operator with the
action: `D_{a,a'} = T^a − T^{a'}` (or `∂_a T^a` for continuous actions). It has two contractions.

- `α D` is a signed measure on states: how the next belief moves when the action changes. This
  is "which belief directions are controllable".
- `D β` is a function on states: how much the choice of action matters for the goal, from each
  state. This is "which intentions are effective".

The first is one of the two candidate definitions we started from (belief directions that the
action moves). The second is an advantage, and is *not* the other candidate. The other candidate
was the dependence of future perception on an internal direction, through the action, which this
repo calls consequence. For an intention direction it is a composite that uses `D` twice:

**Consequence form [derived; one finite-difference check].** At the goal-free point `β = 1`,
tilt the intention toward a function `f` by `ε`. The action law shifts by
`δ log P(a) = ε(α T^a f − mean)`, and the expected value of another function `f'` at the next
step shifts by

`ε · C(f, f')`,   `C(f, f') = Cov_{a∼π₀}(α T^a f, α T^a f')`.

`C` is a symmetric positive semi-definite form on intentions. `C(f, f) ≥ 0` says: intending `f`
makes `f` more likely, by an amount that is the variance of `f`'s forecast across actions. Its
kernel is the inert intentions, and its spectrum grades how strongly each direction is one's
own. This is the candidate for the tag as a single object. Away from `β = 1` the first argument
is divided by `α T^a β` and the form need not be symmetric.

**Inert intentions [derived].** If the state factors as `S₁ × S₂` and the action acts only on the
first factor, `T^a = T₁^a ⊗ T₂`, then `D = D₁ ⊗ T₂`, and a goal that depends only on factor 2 has
`D β = 0`, because the rows of `T₁^a` sum to 1. Influence is therefore a property of a belief
subspace: the subspace on which intentions are not inert.

## 5. The tag is learnt in context

Let the action-dependence of `T` carry a hidden per-episode parameter `θ` (which sprite the
buttons move, the gain of the wheel). Fold `θ` into the hidden state. Then nothing above changes,
and:

**The tag is the marginal of the belief `α` on `θ`.** It is an ordinary belief coordinate about an
unusual latent: the action-dependence of the world.

What is special is its evidence. Observations inform `θ` only through the action-dependent part
of the likelihood, so the update compares the perception against two forecasts, one with the
action and one without. That is the three-step structure: intention (held), action, perception
plus reflection.

**Outcome labels bias the tag (2026-11-24).** A network trained on trajectories labelled with the
realised outcome `G` holds `P(θ | past, G)`, not `P(θ | past)`. Episodes where `θ` is controllable
succeed more often, so the tag is inflated: an illusion of control (the "self-delusion" of Ortega
et al. 2021). The clean design keeps two things apart: the agent *aims* at `G` using the action
law of section 3, while the world runs untilted and the agent may fail. Then `G` is a latent of
the policy only, and `P(s, θ, G | history) = P(s, θ | history) · P(G | history)` **[derived, not
checked]**.

**A computable estimate.** With a held motor copy `u_s` and innovation
`e_{s+1} = z_{s+1} − ẑ_{s+1}` (belief minus its no-action forecast),

`Ĵ_t = (Σ_s e_{s+1} u_sᵀ)(Σ_s u_s u_sᵀ)⁻¹`.

This is the linear response of belief to action, an accumulated outer product. It needs variation
in `u` that is independent of the current belief; otherwise "I pressed left because it was about
to move left" confounds it. After tagging, the forecast conditions on `u`, the innovation on the
tagged variable vanishes, and a residual there means something external acted on me.

## 6. Recursion

**Definition.** A function `f` on states is *settable* if the agent has actions that drive
`⟨α, f⟩` to a chosen target with small residual; its gain `γ_f ∈ [0,1]` is the fraction of the
target that comes true. A settable `f` is promoted to an intention. A belief variable is tagged at
depth `k+1` if it responds to intentions of depth `k` and to none shallower.

In the language of section 3 this is the backward recursion read one step at a time
**[conjecture that the two descriptions coincide]**: an intention about the car's pose is pulled
back through `T` to an intention about the wheel, then the hand, then the motor command. Depth is
the number of pull-backs before the intention has a nonzero derivative in `a`.

- *Test for a chain:* screening off. Given the hand, the wheel's innovation no longer correlates
  with the motor command.
- *Why it is fast:* the shallow links are old and precise, so they are clean instruments for
  testing the one new link.
- *Why it is conditional:* a link such as wheel ← hand holds only while gripping. The tag is a
  product of links and vanishes when one breaks.
- *Why it must be recursive:* in eye coordinates, steering leaves the hood still and moves the
  road. The scene splits into two rigid classes in any frame, but only the recursion says which
  is self: the class containing what is already tagged.

## 7. Spatial extent

Suppose the car is already segmented, so it is one belief variable, a pose `g ∈ SE(2)`, and each
point of it sits at `x_p = g · x_p⁰`.

**Definition.** `E = { p : J(p ← u) = ξ(u) · x_p for all driving intentions u }`, where
`ξ(u) = J(g ← u) ∈ se(2)`.

The extent is the set of points whose pairing is induced by the pose's pairing. It is one more
link, `∂x_p/∂g`, and that link is in the weights (rigidity), so the tag reaches the boundary with
no new samples.

- A passenger's waving arm is at `g ·` (local coordinates). The tag sits on the `g` part only, so
  the tag attaches to (variable, intention) pairs.
- Wipers are tagged relative to another intention. A trailer is one level deeper.

**Caveat on the conjecture below (2026-11-24).** In people, agency and ownership dissociate both
ways (Kalckert & Ehrsson 2012, abstract only, via the literature search). So "efferent set =
afferent set" cannot define self-extent; at most the two reinforce each other.

**The transpose [conjecture].** For a rigid body, the transpose of `∂x_p/∂g` maps a force at `p`
to a generalised force on `g` (standard mechanics). So the extent has a second description: the
points where outside contact produces innovation in the controlled variable. The conjecture is
that self-extent in general is where the efferent set (points my intentions move) and the afferent
set (points where the world moves me) coincide. This is also where the boundary enters action:
`J(g ← u)` is valid only for poses at which `E(g)` meets no obstacle.

## 8. Worked examples

**Videogame.** Belief: positions of sprites A, B, C. One press of *left* gives an innovation of
`−δ` on `x_B` and nothing elsewhere. A few presses fill three rows of `Ĵ`, all supported on B's
position, which is the tag. An erratic sprite A has innovations uncorrelated with `u`. Depth 1.

**Car.** Chain: motor → hand → wheel → heading, depth 3. The innovation lands on self-pose, not on
an object. The wheel sets a heading *rate* and the effect depends on speed, so the response is a
kernel over lags, `J_τ`, and depends on the belief. Extent by section 7.

## 9. Open

1. Self/world as a spectrum: the gain `γ` and the depth already grade the tag. Is the
   self/world distinction itself learnt this way?
2. Does the transpose belong in the definition, or is the tag purely efferent?
3. An experiment at the standard of belief-state geometry: train on outcome-labelled
   trajectories of a small controlled HMM with a hidden `θ`, and look for `α`, `β`, the
   marginal on `θ`, and the bilinear read-out. Not yet designed.
4. The consequence form `C` of section 4 is a one-step, goal-free object. Its multi-step and
   in-context versions (with `θ` hidden) are not worked out.
5. Sections 6 and 7 are stated in the variables of the examples. They have not been restated in
   the `(α, β, T^a)` language of section 3, and section 5's `Ĵ` has not been derived from it.

## 10. Prior work

From a literature search by an Opus 5.5 agent on 2026-11-24. Tags: [full] it read the relevant
section, [abs] abstract only, [mem] from memory. I have not opened any of these myself.

**Already known.**
- The action-law formula is the forward-backward two-slice posterior. Closest statement for
  POMDPs: Toussaint, Harmeling & Storkey 2006, eq. 39 [full], as an EM step for a finite-state
  controller. For MDPs: Levine 2018 §2.3 [full], which also states the optimism defect.
- `β` is Todorov's desirability function and the `h` of a Doob transform [mem; papers not
  opened]. This is the log-transform duality (Fleming-Mitter, Todorov). It is *distinct* from
  Kalman's minimum-variance duality; Kim & Mehta 2024 [full] separate the two. Section 3 and
  `ACTION_PERCEPTION_DUALITY.md` run them together and should not.
- "The state of an HMM is a measure, so the dual state is a function" is nearly verbatim in Kim &
  Mehta 2024 [full], for a different dual object.
- The goal-free intention state (agent as transducer) is the ε-transducer causal state of Barnett
  & Crutchfield 2015, eq. 9 [full], with input = observation and output = action.
- `C` is a fluctuation-response covariance. For linear systems it is the one-step controllability
  Gramian weighted by the prior policy's covariance (the agent's derivation, unchecked), which is
  the matrix inside linearised empowerment (Tiomkin, Polani & Tishby 2017 [full]). Its
  information-theoretic cousin is causal action influence (Seitzer et al. 2021 [abs]).
- The inert-intention factorisation is the endogenous/exogenous split of Ex-BMDPs (Efroni et al.
  2022 [abs]).
- Closest network result: Ehrlich, Baltieri, Rosas & Boyd 2026, "Beliefs in feedback",
  arXiv:2611.02047 [full]: agents as transducers in loops, factored beliefs found linearly in
  transformers. No goals, no backward quantity, no self/world notion.

**Not found by the search.** Calling `β` an intention dual to the comp-mech belief; `C` as a named
form whose kernel and spectrum grade the self; the tag as the belief marginal on `θ`; depth by
pull-backs; extent by induced pairing; any probe for an exact `β` against ground truth.
The search did not cover O'Regan & Noë, Maravita & Iriki, Friston/Seth or the comparator model.

**To read first.** Toussaint et al. 2006; Kim & Mehta 2024 (arXiv:2405.07650); Barnett &
Crutchfield 2015 (arXiv:1412.2690); Ehrlich et al. 2026; Tiomkin et al. 2017 (arXiv:1701.04984);
Ortega et al. 2021 (arXiv:2110.10819).
