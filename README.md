# Self-models

A theory of what an agent treats as itself, stated from the agent's side only: its internal
states, its actions and its perceptions.

The claim: the loop *intention → action → reflection* is Bayesian conditioning on one's own action
and on its perceived consequence, and the self is the part of the world on which that conditioning
can move anything. It is graded, it has depth, and it is learnt within an episode.

- `THEORY.md` — the definitions and the facts, with their status. Start here.
- `EXAMPLE.md` — a worked example: a driver who does not know whether the wheel is connected, or
  which way they are going.
- `car.py` — the exact model behind every number in the example (`car_output.txt` is its output).
- `nets/` — networks trained on the car; `nets/RESULTS.md`.
- `sprites/` — the sprite game (which sprite is mine?), 53 runs; `sprites/RESULTS.md`.
- `carry/` — the carry game (tags that change and propagate), first cycle; `carry/RESULTS.md`.
- `notes/` — Tessel's note on influence through another agent.
- `archive/` — all work before 2026-11-24, moved unchanged: the earlier proposal, the numbered
  experiment folders and the notes. Paths inside it are as they were, one level down.

Status, 2026-11-29: theory, two exactly solved toy worlds, and network experiments on both.
