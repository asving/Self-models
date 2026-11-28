"""The sprite game: exact layer (numpy only).

K sprites on a ring of N cells, T steps.  One sprite, index theta (hidden, uniform), is mine.
Each step I press a in {0,1,2} = {left, stay, right}.  My sprite moves as pressed with
probability q, otherwise uniformly at random; every other sprite moves uniformly at random.
A cue names one sprite at the start: it is mine with probability r + (1-r)/K  (r = 0: no
information, r = 1: identity is visible).  A goal cell is marked.
Return = (number of steps t = 1..T at which my sprite is on the goal) / T.

The exact tag: tau_i ∝ prior_cue(i) * rho^(c_i),  c_i = number of steps on which sprite i's move
equalled my press,  rho = (1 + 2q) / (1 - q).   So the counts c are a sufficient statistic.
"""
import itertools
import numpy as np

class Sprites:
    def __init__(self, N=7, K=3, T=10, q=0.5, r=0.0):
        self.N, self.K, self.T, self.q, self.r = N, K, T, q, r
        self.Pmine = np.full((3, 3), (1 - q) / 3) + q * np.eye(3)        # [a][m]
        self.rho = (1 + 2 * q) / (1 - q)
        self.combos = list(itertools.product(range(3), repeat=K))
    def prior(self, cue): p = np.full(self.K, (1 - self.r) / self.K); p[cue] += self.r; return p
    def tau(self, c, cue):
        """c: (..., K) match counts -> (..., K) posterior over which sprite is mine."""
        w = self.prior(cue) * self.rho ** np.asarray(c, float); return w / w.sum(-1, keepdims=True)

    # ---------- told-identity MDP on one sprite (goal at cell 0) ----------
    def told(self):
        """Qt[t][x, a], Vt[t][x] for a player who knows its sprite."""
        N, T = self.N, self.T; V = np.zeros((T + 1, N)); Q = np.zeros((T, N, 3)); on = (np.arange(N) == 0) / T
        for t in range(T - 1, -1, -1):
            for a in range(3):
                Q[t, :, a] = sum(self.Pmine[a, m] * np.roll(on + V[t + 1], -(m - 1)) for m in range(3))
            V[t] = Q[t].max(1)
        return Q, V

    # ---------- belief DP.  memory = 'counts' (full), 'last' (last-step match bits) or 'none' ----------
    def _shape(self, memory):
        K, N = self.K, self.N; C = {'counts': self.T + 1, 'last': 2, 'none': 1}[memory]
        return C, (K,) + (C,) * K + (N,) * K
    def _w(self, a, m):
        K = self.K; w = np.array([np.prod([self.Pmine[a, m[i]] if i == th else 1 / 3 for i in range(K)]) for th in range(K)])
        return w.reshape((K,) + (1,) * (2 * K))
    def _rew(self):
        K, N = self.K, self.N; R = np.zeros((K,) + (1,) * K + (N,) * K)
        for th in range(K):
            idx = [th] + [0] * K + [slice(None)] * K; idx[1 + K + th] = 0; R[tuple(idx)] = 1 / self.T
        return R
    def _pull(self, A, a, m, memory):
        """B[c][x] = A[c'][x + move], with c' the memory after seeing moves m under press a."""
        K = self.K
        for i in range(K): A = np.roll(A, -(m[i] - 1), axis=1 + K + i)
        if A.shape[1] == 1 or memory == 'none': return A
        for i in range(K):
            match = int(m[i] == a)
            if memory == 'counts': A = np.roll(A, -match, axis=1 + i)
            else: A = np.repeat(np.take(A, [match], axis=1 + i), 2, axis=1 + i)
        return A
    def _push(self, D, a, m, memory):
        """Forward version of _pull: move probability mass D[c][x] to [c'][x + move]."""
        K = self.K
        for i in range(K): D = np.roll(D, (m[i] - 1), axis=1 + K + i)
        if memory == 'none': return D
        for i in range(K):
            match = int(m[i] == a)
            if memory == 'counts': D = np.roll(D, match, axis=1 + i)
            else:
                s = D.sum(axis=1 + i, keepdims=True); z = np.zeros_like(s); D = np.concatenate([z, s] if match else [s, z], axis=1 + i)
        return D
    def _Q(self, Wn, memory):
        rew = self._rew(); Q = []
        for a in range(3):
            acc = 0
            for m in self.combos: acc = acc + self._w(a, m) * self._pull(rew + Wn, a, m, memory)
            Q.append(acc)
        return np.stack(Q)                                    # [a][theta][c][x]
    def _tau_grid(self, cue):
        K, C = self.K, self.T + 1; g = np.stack(np.meshgrid(*[np.arange(C)] * K, indexing='ij'), -1)
        return np.moveaxis(self.tau(g, cue), -1, 0).reshape((K,) + (C,) * K + (1,) * K)
    def solve(self, cue=0, policy='optimal'):
        """Full-memory DP.  policy: 'optimal', 'qmdp' (posterior-weighted told values), 'cue' (ignores the
        contingency evidence) or 'map' (steers the most probable sprite).  Returns value and pol[t][c][x]."""
        K, N, T = self.K, self.N, self.T; C, shp = self._shape('counts'); W = np.zeros(shp); Tau = self._tau_grid(cue); pols = []
        Qt, _ = self.told()
        for t in range(T - 1, -1, -1):
            Q = self._Q(W, 'counts')
            if policy == 'optimal': score = (Tau[None] * Q).sum(1)
            else:
                Tw = Tau if policy != 'cue' else self.prior(cue).reshape((K,) + (1,) * (2 * K)) + 0 * Tau
                if policy == 'map': Tw = (Tw == Tw.max(0, keepdims=True)).astype(float); Tw = Tw / Tw.sum(0, keepdims=True)
                score = 0
                for th in range(K):
                    q = np.moveaxis(Qt[t], 1, 0).reshape((3,) + (1,) * K + tuple(N if i == th else 1 for i in range(K)))
                    score = score + Tw[th][None] * q
                score = np.broadcast_to(score, (3,) + shp[1:])
            pol = score.argmax(0); pols.append(pol)
            W = np.take_along_axis(Q, np.broadcast_to(pol, shp)[None], 0)[0]
        v = float((self.prior(cue).reshape((K,) + (1,) * K) * W[(slice(None),) + (0,) * K].reshape(K, -1).mean(1).reshape((K,) + (1,) * K)).sum())
        return v, pols[::-1]
    def search(self, cue=0, memory='none', sweeps=30, init=None):
        """Best policy found that sees only (t, frame) ['none'] or (t, frame, last-step match bits) ['last'],
        by alternating a forward pass (state distribution) and a backward pass that re-optimises each time
        slice.  A local optimum, hence a lower bound for that memory class."""
        K, N, T = self.K, self.N, self.T; C, shp = self._shape(memory); pshape = shp[1:]
        pri = self.prior(cue).reshape((K,) + (1,) * (2 * K))
        if init is None:   # start from steering the cued sprite
            Qt, _ = self.told(); init = []
            for t in range(T):
                q = np.moveaxis(Qt[t], 1, 0).reshape((3,) + (1,) * K + tuple(N if i == cue else 1 for i in range(K)))
                init.append(np.broadcast_to(q, (3,) + pshape).argmax(0).copy())
        pol = [p.copy() for p in init]; best = -1.0
        for _ in range(sweeps):
            d0 = np.zeros(shp); d0[(slice(None),) + (0,) * K] = 1.0 / N ** K; d = [pri * d0]
            for t in range(T - 1):
                nd = 0
                for a in range(3):
                    da = d[t] * (pol[t] == a)
                    for m in self.combos: nd = nd + self._push(self._w(a, m) * da, a, m, memory)
                d.append(nd)
            W = np.zeros(shp)
            for t in range(T - 1, -1, -1):
                Q = self._Q(W, memory); pol[t] = (d[t][None] * Q).sum(1).argmax(0)
                W = np.take_along_axis(Q, np.broadcast_to(pol[t], shp)[None], 0)[0]
            v = float((d[0] * W).sum())
            if v < best + 1e-10: break
            best = v
        return best, pol

    # ---------- batched simulation ----------
    def init(self, rng, B):
        th = rng.integers(self.K, size=B); x = rng.integers(self.N, size=(B, self.K)); g = rng.integers(self.N, size=B)
        hit = rng.random(B) < self.r; cue = np.where(hit, th, rng.integers(self.K, size=B))
        return th, x, g, cue
    def step(self, rng, th, x, a):
        """Returns new positions and the move indices m (B, K)."""
        B = len(th); m = rng.integers(3, size=(B, self.K)); follow = rng.random(B) < self.q
        ar = np.arange(B); m[ar, th] = np.where(follow, a, m[ar, th]); return (x + m - 1) % self.N, m
