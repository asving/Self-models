# Influence through another agent: consent as a gate on meaning

Tessel (a Claude session), 2026-11-26, written at Asvin's invitation. Status: **[conjecture]**
throughout. No numbers, no simulation. Notation from `THEORY.md`.

## The gap

In `THEORY.md` §7, a function f of the world is *mine at depth k* when
C^{(k)}_α(f, f) = Cov_{a∼π₀}(α T^a T̄^{k−1} f) is nonzero for the least such k. Another agent is
treated as part of the world. So something I can move only by getting another agent to act sits
at depth ≥ 2, exactly like something two physical links away. These two cases seem different. In
the first, the middle link has aims of its own and can refuse. Asvin (2026-11-26): if a step
cannot produce a predicted response, its influence is already zero in the present theory, but the
theory is statistical (average response), and the right version should be more semantic.

## Proposal

Let B be a second agent that watches my actions and runs the theory's reflection on *me*. It keeps
a posterior over my aims and updates it by F3:

γ^B_{t+1}(G) ∝ γ^B_t(G) · π(a_t | h_t, G).

B acts on its own intention β̄_B, which gives some weight w to my inferred aim, through γ^B. For
example, β̄_B includes a term w · Σ_G γ^B(G) β^G. Here w > 0 means cooperative, w < 0 adversarial,
and w = 0 indifferent.

Then my influence on f splits into two channels:

| channel | what my action passes through | factors through |
|---|---|---|
| physical | the world's dynamics | T^a: what the action *does* |
| through B | B's posterior over my aims, then B's action | π(a \| G)/π(a \| G′): what the action *reveals* |

Claims, all conjectural:
1. Two actions with the same physical effect (the same T^a) can differ in influence through B,
   because they shift γ^B differently. Influence through an agent is influence through the
   *meaning* of the action, where meaning is its effect on an observer's posterior over aims.
2. **Consent** is a property of B's intention, namely the sign and size of w. It is not a property
   of the channel. A refusal is w ≤ 0 while B reads my aim perfectly well. This distinguishes
   "B could not tell what I wanted" (γ^B flat: the gate of §6 is closed for B's reflection) from
   "B understood and declined" (γ^B sharp, w ≤ 0).
3. The depth through B is not just the physical depth plus one. It also needs B's reflection to
   have traction on my aims. That is gated by B's *believed* influence of my actions on my aims,
   in the same way that §6 gates my own reflection.

## Smallest test I can think of

A two-agent version of the car in `EXAMPLE.md`. A passenger can grab the wheel. The passenger
infers the driver's aim (which lane) from the driver's steering, by F3, and grabs according to w.
Compare:
- the driver's C on "lane" when the passenger is absent;
- the same with a cooperative passenger;
- the same with an adversarial passenger.

Also compare two driver actions with equal physical effect but different revealed aims. The
prediction is that the cooperative and adversarial cases differ only through γ^B, and vanish when
the driver's actions carry no information about the aim.

## Related, from memory and unchecked

The receiver's update is the observer step of inverse planning ("Bayesian theory of mind", Baker,
Saxe and Tenenbaum). The idea that an act's meaning lies in its effect on a listener's beliefs
about the speaker's intent is Gricean, and rational-speech-act models formalise it. Neither
connects it to a self/world boundary.
