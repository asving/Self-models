"""Exact layer for the two network experiments (numpy only).

World (generalises ../car.py): lanes 0..NL-1, heading in {left, straight, right}, wheel in {L, -, R}.
  lane'    = clip(lane + heading)
  heading' = action with prob q;  otherwise ~ K(heading, .)   (K: stay w.p. STAY)
  q = the wheel's gain, one of `gains`, fixed per episode and hidden (gain 0 = wheel not connected).
  Lane and heading are seen exactly.  The tag is the posterior w over gains; its mean is w @ gains.
Aims: "end in lane g" for each lane g.  Actor: pi(a | history, g) ∝ (alpha T^a beta^g_{t+1})^kappa  (pi0 uniform).
kappa = 1 is the actor of THEORY.md.  kappa > 1 is more decisive; F2-F4 still hold, F1 is no longer bilinear.
"""
import numpy as np
np.seterr(divide='ignore', over='ignore', invalid='ignore')   # spurious Accelerate matmul warnings; zero cases handled explicitly
NH = NA = 3

class World:
    def __init__(self, NL=4, gains=(0.9, 0.0), STAY=0.8, T=8, prior=None, aims=None, kappa=1.0):
        self.NL, self.STAY, self.T, self.kappa = NL, STAY, T, kappa   # kappa: sharpness of the actor (1 = THEORY.md)
        self.gains = np.array(gains, float); self.NG = len(gains)
        self.prior = np.full(self.NG, 1 / self.NG) if prior is None else np.array(prior, float)
        self.K = np.full((NH, NH), (1 - STAY) / 2); np.fill_diagonal(self.K, STAY)
        self.aims = list(range(NL)) if aims is None else list(aims)
        NV = self.NV = NL * NH; self.P = np.zeros((self.NG, NA, NV, NV))     # P[k][a][v, v'], v = lane*NH + heading
        for k, q in enumerate(self.gains):
            for a in range(NA):
                for l in range(NL):
                    for h in range(NH):
                        l2 = min(max(l + h - 1, 0), NL - 1); ph = (1 - q) * self.K[h]; ph[a] += q
                        self.P[k, a, l * NH + h, l2 * NH: l2 * NH + NH] = ph
        self.Pbar = self.P.mean(1)
        # beta[gi][t][k][v] = P(lane_T = g | v_t = v, gain k, reference play)
        self.beta = np.zeros((len(self.aims), T + 1, self.NG, NV))
        for gi, g in enumerate(self.aims):
            b = np.array([[float(v // NH == g) for v in range(NV)]] * self.NG); self.beta[gi, T] = b
            for t in range(T - 1, -1, -1):
                b = np.einsum('kvw,kw->kv', self.Pbar, b); self.beta[gi, t] = b

    # --- everything below takes the visible state v, the tag w (posterior over gains), and the time t ---
    def score(self, v, w, t):
        """s[gi, a] = alpha T^a beta^g_{t+1};  alpha = point mass on v times w."""
        return np.einsum('k,kav,gkv->ga', w, self.P[:, :, v, :], self.beta[:, t + 1])
    def pi_goal(self, v, w, t):
        s = self.score(v, w, t) ** self.kappa; z = s.sum(1, keepdims=True)
        return np.where(z > 0, s / np.where(z > 0, z, 1), 1 / NA)   # unreachable aim: pi0
    def pi_pred(self, v, w, gam, t): return gam @ self.pi_goal(v, w, t)
    def obs_law(self, v, w, a): return w @ self.P[:, a, v]
    def w_next(self, v, w, a, v2):
        m = w * self.P[:, a, v, v2]; return m / m.sum()
    def step(self, rng, k, v, a): return rng.choice(self.NV, p=self.P[k, a, v])

    def episode(self, rng, k=None, gi=None, self_sample=False):
        """One episode.  Returns visible states, actions, the exact tag w_t, aim posterior gamma_t and
        the predictor's exact laws.  self_sample: draw actions from the predictor's own law (no aim)."""
        T = self.T; k = rng.choice(self.NG, p=self.prior) if k is None else k
        gi = rng.integers(len(self.aims)) if gi is None else gi
        v = rng.integers(self.NV); w = self.prior.copy(); gam = np.full(len(self.aims), 1 / len(self.aims))
        out = dict(k=k, gi=gi, v=[v], a=[], w=[w], gam=[gam], pa=[], po=[])
        for t in range(T):
            pg = self.pi_goal(v, w, t); pp = gam @ pg
            a = rng.choice(NA, p=pp if self_sample else pg[gi]); v2 = self.step(rng, k, v, a)
            out['pa'].append(pp); out['po'].append(self.obs_law(v, w, a))
            gam = gam * pg[:, a]; gam = gam / gam.sum(); w = self.w_next(v, w, a, v2); v = v2
            out['a'].append(a); out['v'].append(v); out['w'].append(w); out['gam'].append(gam)
        return out

# ---------------- batched versions (numpy), used by the training scripts ----------------
def _sample(rng, p):
    """Draw one index per row of p (rows sum to 1)."""
    c = np.cumsum(p, axis=1); u = rng.random((p.shape[0], 1)) * c[:, -1:]
    return np.minimum((u > c).sum(1), p.shape[1] - 1)

class Batched:
    def __init__(self, W):
        self.W = W
        # M[t][k, a, v, g] = P[k, a, v, :] @ beta[g, t+1, k, :]
        self.M = [np.einsum('kavw,gkw->kavg', W.P, W.beta[:, t + 1]) for t in range(W.T)]
    def pi_goal(self, v, w, t):                       # v (B,), w (B,K) -> (B, G, A)
        s = np.einsum('bk,kabg->bga', w, self.M[t][:, :, v, :]) ** self.W.kappa; z = s.sum(2, keepdims=True)
        return np.where(z > 0, s / np.where(z > 0, z, 1), 1 / NA)
    def obs_law(self, v, w, a):                       # -> (B, NV)
        return np.einsum('bk,kbv->bv', w, self.W.P[:, a, v, :])
    def w_next(self, v, w, a, v2):
        m = w * self.W.P[:, a, v, v2].T; return m / m.sum(1, keepdims=True)
    def world_step(self, rng, k, v, a): return _sample(rng, self.W.P[k, a, v, :])
    def init(self, rng, B):
        W = self.W
        return (_sample(rng, np.tile(W.prior, (B, 1))), rng.integers(len(W.aims), size=B), rng.integers(W.NV, size=B),
                np.tile(W.prior, (B, 1)), np.full((B, len(W.aims)), 1 / len(W.aims)))
    def episodes(self, rng, B, self_sample=False):
        """B episodes of the aim-holding actor.  Arrays: v (B,T+1), a (B,T), w (B,T+1,K), gam (B,T+1,G),
        pa (B,T,A) and po (B,T,NV) = the predictor's exact laws, k (B,), gi (B,)."""
        W = self.W; T = W.T; k, gi, v, w, gam = self.init(rng, B); ar = np.arange(B)
        out = dict(k=k, gi=gi, v=[v], a=[], w=[w], gam=[gam], pa=[], po=[])
        for t in range(T):
            pg = self.pi_goal(v, w, t); pp = np.einsum('bg,bga->ba', gam, pg)
            a = _sample(rng, pp if self_sample else pg[ar, gi]); v2 = self.world_step(rng, k, v, a)
            out['pa'].append(pp); out['po'].append(self.obs_law(v, w, a))
            gam = gam * pg[ar, :, a]; gam = gam / gam.sum(1, keepdims=True); w = self.w_next(v, w, a, v2); v = v2
            out['a'].append(a); out['v'].append(v); out['w'].append(w); out['gam'].append(gam)
        return {key: (np.stack(val, 1) if isinstance(val, list) else val) for key, val in out.items()}
