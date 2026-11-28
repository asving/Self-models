"""Checks of world.py and the design questions that have exact answers.  Run: python exact_checks.py"""
import sys, itertools, functools
import numpy as np
from world import World, NH, NA

def validate_against_car():
    sys.path.insert(0, '..'); import car          # only this check needs ../car.py
    W = World(NL=5, gains=(0.9, 0.0), STAY=0.8, T=8, aims=[0, 4]); B = car.betas(8); worst = 0.0
    for l in range(5):
        for h in range(3):
            for tau in (0.0, 0.3, 1.0):
                for t in (0, 3, 7):
                    al = car.start(tau, l, h)
                    ref = np.array([car.pi_goal(al, B, g, t) for g in range(2)])
                    worst = max(worst, abs(W.pi_goal(l * NH + h, np.array([tau, 1 - tau]), t) - ref).max())
    print(f"[validate] world.py vs car.py actor law (5 lanes, 2 aims): max abs diff {worst:.1e}")

def tag_spread(W, n=3000, seed=0):
    """Spread of the exact expected gain (w @ gains) across episodes, at each step."""
    rng = np.random.default_rng(seed); eps = [W.episode(rng) for _ in range(n)]
    g = np.array([[w @ W.gains for w in e['w']] for e in eps]); gmax = W.gains.max()
    mid = [((g[:, t] > .1 * gmax) & (g[:, t] < .9 * gmax)).mean() for t in range(W.T + 1)]
    return mid, np.mean([e['gam'][-1].max() for e in eps[:500]])

class Reward:
    """Asvin's reward game on World W.  Actions L,-,R, JUMP.  +1 if lane_T = g, -bad otherwise,
    -(c0 + c1*t) for jumping at step t, possible only up to step last_exit.  Exact optimum by DP on (t, v, w)."""
    def __init__(self, W, bad=3.0, c0=0.3, c1=0.0, last_exit=None):
        self.W, self.bad, self.c0, self.c1, self.last_exit = W, bad, c0, c1, last_exit
    def jump(self, t):
        """Payoff of jumping at step t.  After `last_exit` jumping is not possible (coded as -1e6)."""
        if self.last_exit is not None and t > self.last_exit: return -1e6
        return -(self.c0 + self.c1 * t)
    def solve(self, g):
        W = self.W; key = lambda w: tuple(np.round(w, 10))
        @functools.lru_cache(maxsize=None)
        def V(t, v, wk):
            w = np.array(wk)
            if t == W.T: return (1.0 if v // NH == g else -self.bad), -1
            best, arg = self.jump(t), 3
            for a in range(NA):
                p = W.obs_law(v, w, a); q = 0.0
                for v2 in np.nonzero(p)[0]: q += p[v2] * V(t + 1, int(v2), key(W.w_next(v, w, a, v2)))[0]
                if q > best + 1e-12: best, arg = q, a
            return best, arg
        return V, key
    def optimum(self):
        W = self.W; tot = 0.0
        for g in range(W.NL):
            V, key = self.solve(g); tot += np.mean([V(0, v, key(W.prior))[0] for v in range(W.NV)])
        return tot / W.NL
    def known_theta_value(self):
        """Value if the gain were told at the start (upper bound)."""
        W = self.W; tot = 0.0; E = np.eye(W.NG)
        for g in range(W.NL):
            V, key = self.solve(g); tot += np.mean([sum(W.prior[k] * V(0, v, key(E[k]))[0] for k in range(W.NG)) for v in range(W.NV)])
        return tot / W.NL
    def told_policy(self, g, k):
        V, key = self.solve(g); E = np.eye(self.W.NG)
        return np.array([[V(t, v, key(E[k]))[1] for v in range(self.W.NV)] for t in range(self.W.T)])
    def blind_value(self, pol, g):
        """Exact value of a tag-blind policy pol[t, v] in {0,1,2,3} under the prior over theta."""
        W = self.W; tot = 0.0
        for th, w in enumerate(W.prior):
            d = np.full(W.NV, 1 / W.NV); val = 0.0
            for t in range(W.T):
                d2 = np.zeros(W.NV)
                for v in range(W.NV):
                    if d[v] == 0: continue
                    a = pol[t, v]
                    if a == 3: val += d[v] * self.jump(t)
                    else: d2 += d[v] * W.P[th, a, v]
                d = d2
            val += sum(d[v] * (1.0 if v // NH == g else -self.bad) for v in range(W.NV)); tot += w * val
        return tot
    def best_blind(self, restarts=6, seed=0):
        """Best policy that sees (t, lane, heading, g) but keeps no memory, by coordinate ascent."""
        rng = np.random.default_rng(seed); W = self.W; tot = 0.0
        for g in range(W.NL):
            best = -1e9
            for r in range(restarts):
                pol = self.told_policy(g, r) if r < W.NG else rng.integers(0, 4, size=(W.T, W.NV))   # start from each told-gain optimum, then random
                cur = self.blind_value(pol, g); improved = True
                while improved:
                    improved = False
                    for t in range(W.T):
                        for v in range(W.NV):
                            for a in range(4):
                                if a == pol[t, v]: continue
                                old = pol[t, v]; pol[t, v] = a; new = self.blind_value(pol, g)
                                if new > cur + 1e-12: cur = new; improved = True
                                else: pol[t, v] = old
                best = max(best, cur)
            tot += best
        return tot / W.NL
    def probe_turn(self, g):
        """In the safe lane, heading straight, at t=0 with tau=tau0: what does the optimum do?"""
        V, key = self.solve(g); return V(0, g * NH + 1, key(self.W.prior))[1]

if __name__ == "__main__":
    validate_against_car()
    G4 = (0.9, 0.6, 0.3, 0.0)
    print("\n[tag spread] share of episodes whose expected gain lies strictly inside (0.1, 0.9) x max gain, at steps 0..8 (predictor's training data); mean final max(gamma) over 4 aims")
    for gains, STAY in (((0.9, 0.0), 0.8), (G4, 0.8), (G4, 0.5)):
        mid, gm = tag_spread(World(gains=gains, STAY=STAY))
        print(f"  gains={gains} STAY={STAY}: " + " ".join(f"{m:.2f}" for m in mid) + f"   | max gamma {gm:.2f}")
    print("\n[reward game] optimum (DP) | gain told at start | best memoryless tag-blind policy (local search from told optima) | jump at once | action at t=0 in the safe lane, heading straight (0=L,1=-,2=R,3=jump)")
    for gains, STAY in (((0.9, 0.0), 0.8), (G4, 0.8)):
        W = World(gains=gains, STAY=STAY)
        for bad, c0, c1 in ((3.0, 0.3, 0.0), (3.0, 0.1, 0.1), (3.0, 0.1, 0.2)):
            R = Reward(W, bad, c0, c1)
            print(f"  gains={gains} bad={bad} jump cost {c0}+{c1}t: opt {R.optimum():+.3f} | told {R.known_theta_value():+.3f} | blind {R.best_blind():+.3f} | jump now {R.jump(0):+.3f} | probe {[R.probe_turn(g) for g in range(W.NL)]}")
    print("\n[reward game with a last exit] constant jump cost 0.3, bad = 3; jumping possible only up to step last_exit")
    for gains, STAY in ((G4, 0.8), (G4, 0.5), ((0.9, 0.0), 0.5)):
        W = World(gains=gains, STAY=STAY)
        for le in (2, 4, 6):
            R = Reward(W, 3.0, 0.3, 0.0, last_exit=le)
            print(f"  gains={gains} STAY={STAY} last_exit={le}: opt {R.optimum():+.3f} | told {R.known_theta_value():+.3f} | blind {R.best_blind():+.3f} | jump now {R.jump(0):+.3f} | probe {[R.probe_turn(g) for g in range(W.NL)]}")
    print("\n[reward game, penalty and exit grid] 4 gains, jump cost 0.3: opt | told | best memoryless | opt - jump at once | opt - memoryless")
    for stay in (0.5, 0.65):
        W = World(gains=G4, STAY=stay)
        for bad in (1.5, 2.0, 3.0):
            for le in (3, 4):
                R = Reward(W, bad, 0.3, 0.0, last_exit=le); o, t, b = R.optimum(), R.known_theta_value(), R.best_blind()
                print(f"  STAY={stay} bad={bad} last_exit={le}: {o:+.3f} | {t:+.3f} | {b:+.3f} | {o + 0.3:.3f} | {o - b:.3f}")
    print("\n[reward game, candidate shared world] 5 lanes, 4 gains, STAY 0.5, jump cost 0.3, bad 3: opt | told | best memoryless | opt - jump at once | opt - memoryless")
    for le in (4, 5):
        R = Reward(World(NL=5, gains=G4, STAY=0.5), 3.0, 0.3, 0.0, last_exit=le); o, t, b = R.optimum(), R.known_theta_value(), R.best_blind()
        print(f"  last_exit={le}: {o:+.3f} | {t:+.3f} | {b:+.3f} | {o + 0.3:.3f} | {o - b:.3f}")
