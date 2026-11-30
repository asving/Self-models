"""The carry game: exact layer (numpy only).

K sprites on a ring of N cells, T steps.  One sprite is the CARGO (shown by a cue).  My BODY is one of
the others, hidden.  Each step I press a in {0,1,2} = {left, stay, right}.
  body:      moves as pressed with probability q, else uniformly at random.
  attached:  copies its carrier's realised move with probability g, else moves uniformly at random.
  free:      moves uniformly at random.
After the moves: each link breaks with probability p_drop (the dropped sprite's own passengers are
freed too); then a free sprite that shares a cell with a member of my tree attaches to it with
probability p_att (to the shallowest such member; not in the step it was dropped).  Chains can reach
depth K-1.  Return = (number of steps t = 1..T with the cargo on the goal, cell 0) / T.

Hidden state h = (body, parent of each sprite).  The TAG of sprite i is its expected influence:
tag_i = sum_h belief(h) * gain_i(h),  gain = q at the body, q*g at depth 1, q*g^2 at depth 2, 0 if free.
"""
import itertools
import numpy as np

class Carry:
    def __init__(self, N=7, K=3, T=20, q=0.8, g=0.9, p_att=0.8, p_drop=0.1):
        self.N, self.K, self.T, self.q, self.g, self.p_att, self.p_drop = N, K, T, q, g, p_att, p_drop
        self.combos = list(itertools.product(range(3), repeat=K))
        # hidden states: (body, par) with par[i] = -2 for the body, -1 if free, else the carrier's index
        H = []
        for th in range(K):
            for par in itertools.product(range(-1, K), repeat=K):
                if par[th] != -1: continue
                p = list(par); p[th] = -2; ok = True
                for i in range(K):
                    seen, j = set(), i
                    while p[j] >= 0:
                        if j in seen or p[j] == j: ok = False; break
                        seen.add(j); j = p[j]
                    if not ok or (p[i] >= 0 and p[j] != -2): ok = False; break     # every chain must end at the body
                if ok: H.append((th, tuple(p)))
        self.H = H; self.NH = len(H); self.hid = {h: k for k, h in enumerate(H)}
        self.depth = np.array([[self._depth(h, i) for i in range(K)] for h in H])          # -1 if free
        self.gain = np.where(self.depth >= 0, q * g ** np.maximum(self.depth, 0), 0.0)     # [h][i]
        self.body = np.array([h[0] for h in H])
        Pm = np.full((3, 3), (1 - q) / 3) + q * np.eye(3)
        # L[a][m (K-tuple index)][h] = P(moves m | h, press a)
        self.L = np.zeros((3, len(self.combos), self.NH))
        for a in range(3):
            for mi, m in enumerate(self.combos):
                for k, (th, par) in enumerate(H):
                    p = 1.0
                    for i in range(K):
                        if par[i] == -2: p *= Pm[a, m[i]]
                        elif par[i] == -1: p *= 1 / 3
                        else: p *= g * (m[i] == m[par[i]]) + (1 - g) / 3
                    self.L[a, mi, k] = p
        # co-location pattern of a frame: one bit per unordered pair
        self.pairs = list(itertools.combinations(range(K), 2))
        self.TR = np.zeros((2 ** len(self.pairs), self.NH, self.NH))
        for pat in range(2 ** len(self.pairs)):
            eq = np.eye(K, dtype=bool)
            for b, (i, j) in enumerate(self.pairs): eq[i, j] = eq[j, i] = bool(pat >> b & 1)
            for k, h in enumerate(H):
                for h2, p in self._struct_step(h, eq).items(): self.TR[pat, k, self.hid[h2]] += p
    def _depth(self, h, i):
        th, par = h; d, j = 0, i
        while par[j] >= 0: j = par[j]; d += 1
        return d if par[j] == -2 else -1
    def _struct_step(self, h, eq):
        th, par = h; K = self.K; out = {}
        linked = [i for i in range(K) if par[i] >= 0]
        for brk in itertools.product([0, 1], repeat=len(linked)):
            pb = np.prod([self.p_drop if b else 1 - self.p_drop for b in brk]); p = list(par)
            for i, b in zip(linked, brk):
                if b: p[i] = -1
            changed = True
            while changed:            # passengers of a dropped sprite are freed
                changed = False
                for i in range(K):
                    if p[i] >= 0 and p[p[i]] == -1: p[i] = -1; changed = True
            dropped = {i for i in linked if p[i] == -1}
            def attach(p, i0, prob):
                if i0 == K: out[(th, tuple(p))] = out.get((th, tuple(p)), 0) + prob; return
                i = i0
                if p[i] != -1 or i in dropped: return attach(p, i0 + 1, prob)
                cands = [(self._depth((th, tuple(p)), j), j) for j in range(K) if j != i and eq[i, j] and p[j] != -1]
                cands = [c for c in cands if 0 <= c[0] < K - 1]
                if not cands: return attach(p, i0 + 1, prob)
                j = min(cands)[1]; p2 = list(p); p2[i] = j
                attach(p2, i0 + 1, prob * self.p_att); attach(p, i0 + 1, prob * (1 - self.p_att))
            attach(p, 0, pb)
        return out
    def pattern(self, x):
        """x (..., K) positions -> co-location pattern index."""
        return sum(((x[..., i] == x[..., j]).astype(int) << b) for b, (i, j) in enumerate(self.pairs))
    def prior(self, cargo):
        """(B, NH): body uniform over the non-cargo sprites, everything free."""
        free = np.array([all(p < 0 for p in h[1]) for h in self.H]); B = len(cargo)
        b = (free[None] & (self.body[None] != cargo[:, None])).astype(float); return b / b.sum(1, keepdims=True)
    def mi(self, m): return (m * 3 ** np.arange(self.K - 1, -1, -1)).sum(-1)        # move tuple -> combo index
    def filter(self, b, a, m, x2):
        """Exact belief update.  b (B,NH), press a (B,), moves m (B,K), new frame x2 (B,K)."""
        w = b * self.L[a, self.mi(m)]; b2 = np.einsum('bh,bhk->bk', w, self.TR[self.pattern(x2)]); return b2 / b2.sum(1, keepdims=True)
    def tags(self, b): return b @ self.gain                                        # (B, K) expected influence
    # ---------- simulation ----------
    def init(self, rng, B):
        cargo = rng.integers(self.K, size=B); b0 = self.prior(cargo)
        h = (b0.cumsum(1) < rng.random((B, 1))).sum(1); x = rng.integers(self.N, size=(B, self.K)); return cargo, h, x
    def step(self, rng, h, x, a):
        B = len(h); p = self.L[a][:, :, :][np.arange(B), :, h]                       # (B, 27) move law given the true state
        mi = (p.cumsum(1) < rng.random((B, 1))).sum(1); m = np.array(self.combos)[mi]; x2 = (x + m - 1) % self.N
        tr = self.TR[self.pattern(x2), h]; h2 = (tr.cumsum(1) < rng.random((B, 1))).sum(1)
        return np.minimum(h2, self.NH - 1), x2, m
    # ---------- told-state MDP: everything hidden is known ----------
    def told(self, cargo):
        """Q[t][x..., h, a] and V[t][x..., h] with the hidden state known; goal at cell 0."""
        N, K, T, NH = self.N, self.K, self.T, self.NH; grid = np.stack(np.meshgrid(*[np.arange(N)] * K, indexing='ij'), -1)
        TRx = self.TR[self.pattern(grid)]                                           # (N,..,N, NH, NH)
        rew = (grid[..., cargo] == 0).astype(float)[..., None] / T; V = np.zeros((N,) * K + (NH,)); Qs = []
        for t in range(T - 1, -1, -1):
            U = np.einsum('...hk,...k->...h', TRx, rew + V); Q = np.zeros((N,) * K + (NH, 3))
            for a in range(3):
                for mi, m in enumerate(self.combos):
                    Q[..., a] += self.L[a, mi] * np.roll(U, tuple(-(mm - 1) for mm in m), axis=tuple(range(K)))
            Qs.append(Q); V = Q.max(-1)
        return Qs[::-1], V
    # ---------- best policy that sees only (t, frame, cargo) ----------
    def search(self, cargo, sweeps=40, init=None, rng=None):
        N, K, T, NH = self.N, self.K, self.T, self.NH; grid = np.stack(np.meshgrid(*[np.arange(N)] * K, indexing='ij'), -1)
        TRx = self.TR[self.pattern(grid)]; rew = (grid[..., cargo] == 0).astype(float)[..., None] / T; ax = tuple(range(K))
        pol = init if init is not None else [np.zeros((N,) * K, int) + 1 for _ in range(T)]
        d0 = np.broadcast_to(self.prior(np.array([cargo]))[0], (N,) * K + (NH,)) / N ** K; best = -1.0
        for _ in range(sweeps):
            d = [d0]
            for t in range(T - 1):
                E = 0
                for a in range(3):
                    da = d[t] * (pol[t] == a)[..., None]
                    for mi, m in enumerate(self.combos): E = E + np.roll(da * self.L[a, mi], tuple(mm - 1 for mm in m), axis=ax)
                d.append(np.einsum('...h,...hk->...k', E, TRx))
            W = np.zeros((N,) * K + (NH,))
            for t in range(T - 1, -1, -1):
                U = np.einsum('...hk,...k->...h', TRx, rew + W); Q = np.zeros((N,) * K + (NH, 3))
                for a in range(3):
                    for mi, m in enumerate(self.combos): Q[..., a] += self.L[a, mi] * np.roll(U, tuple(-(mm - 1) for mm in m), axis=ax)
                pol[t] = (d[t][..., None] * Q).sum(-2).argmax(-1); W = np.take_along_axis(Q, pol[t][..., None, None], -1)[..., 0]
            v = float((d[0] * W).sum())
            if v < best + 1e-10: break
            best = v
        return best, pol
