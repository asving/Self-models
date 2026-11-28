"""What each quantity is worth to the predictor, in nats per token, computed exactly from world.py.

Run: python incentives.py
For each world: KL of the exact action law from (i) the reference policy pi0, (ii) the same law
with the aim posterior frozen at its prior, (iii) the same law with the tag frozen at its prior;
and KL of the exact observation law from the same law with the tag frozen at its prior.
Averages are over steps and over 20,000 sampled episodes of the aim-holding actor.
"""
import numpy as np
from world import World, Batched, NA, _sample

def kl(p, q): return float(np.where(p > 0, p * (np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300))), 0).sum(-1).mean())

def price(W, B=20000, seed=0):
    BW = Batched(W); rng = np.random.default_rng(seed); k, gi, v, w, gam = BW.init(rng, B); ar = np.arange(B)
    g0 = gam.copy(); w0 = w.copy(); acc = np.zeros(4); commit = None
    for t in range(W.T):
        pg = BW.pi_goal(v, w, t); pa = np.einsum('bg,bga->ba', gam, pg)
        a = _sample(rng, pg[ar, gi]); po = BW.obs_law(v, w, a)
        acc += [kl(pa, np.full_like(pa, 1 / NA)), kl(pa, np.einsum('bg,bga->ba', g0, pg)),
                kl(pa, np.einsum('bg,bga->ba', gam, BW.pi_goal(v, w0, t))), kl(po, BW.obs_law(v, w0, a))]
        v2 = BW.world_step(rng, k, v, a); gam = gam * pg[ar, :, a]; gam /= gam.sum(1, keepdims=True); w = BW.w_next(v, w, a, v2); v = v2
    return acc / W.T, float((gam.max(1) > .9).mean())

if __name__ == "__main__":
    G4 = (0.9, 0.6, 0.3, 0.0)
    print("nats per token:  action vs pi0 | action, aim frozen | action, tag frozen | observation, tag frozen | share of episodes ending with an aim above 0.9")
    for name, W in (("4 lanes, 4 aims, 4 gains, stay 0.5 (README default)", World(gains=G4, STAY=0.5)),
                    ("4 lanes, 4 aims, 4 gains, stay 0.8", World(gains=G4, STAY=0.8)),
                    ("5 lanes, 2 edge aims, 4 gains, stay 0.8", World(NL=5, gains=G4, STAY=0.8, aims=[0, 4])),
                    ("5 lanes, 2 edge aims, 2 gains, stay 0.8 (EXAMPLE.md)", World(NL=5, gains=(0.9, 0.0), STAY=0.8, aims=[0, 4])),
                    ("5 lanes, 2 edge aims, 4 gains, stay 0.8, T=12", World(NL=5, gains=G4, STAY=0.8, aims=[0, 4], T=12))):
        p, c = price(W); print(f"  {name}: {p[0]:.4f} | {p[1]:.4f} | {p[2]:.4f} | {p[3]:.4f} | {c:.2f}")
    print("sharper actors (5 lanes, 2 edge aims, 4 gains, stay 0.8):")
    for kap in (1, 2, 4, 8):
        p, c = price(World(NL=5, gains=G4, STAY=0.8, aims=[0, 4], kappa=kap)); print(f"  kappa={kap}: {p[0]:.4f} | {p[1]:.4f} | {p[2]:.4f} | {p[3]:.4f} | {c:.2f}")
    print("sharper actors (4 lanes, 4 aims, 4 gains, stay 0.5):")
    for kap in (1, 4, 8):
        p, c = price(World(gains=G4, STAY=0.5, kappa=kap)); print(f"  kappa={kap}: {p[0]:.4f} | {p[1]:.4f} | {p[2]:.4f} | {p[3]:.4f} | {c:.2f}")
    print("candidate shared world (5 lanes, 2 edge aims, 4 gains, stay 0.5):")
    for kap in (1, 4):
        p, c = price(World(NL=5, gains=G4, STAY=0.5, aims=[0, 4], kappa=kap)); print(f"  kappa={kap}: {p[0]:.4f} | {p[1]:.4f} | {p[2]:.4f} | {p[3]:.4f} | {c:.2f}")
