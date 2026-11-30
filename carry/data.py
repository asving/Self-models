"""Batched episodes of the carry game with the exact per-token quantities a predictor should hold.

Token layout: [cue] then for t = 0..T: K position tokens (cells), and after each frame t < T a press token.
Sprite i at step t sits at index 1 + t(K+1) + i; press a_t at 1 + t(K+1) + K.
The position of sprite i at step t+1 is predicted from the token just before it.  The belief available
there is the PREFIX belief: the full-frame belief b_t (after the structure transition at step t), reweighted by
the moves of sprites 0..i-1 at step t+1.  All targets below are exact.
"""
import numpy as np
from world import Carry

class Data:
    def __init__(self, W, eps=0.3):
        self.W, self.eps = W, eps; K, NH = W.K, W.NH
        self.Q = [W.told(c)[0] for c in range(K)]
        Lf = W.L.reshape((3,) + (3,) * K + (NH,))                 # [a][m_0]..[m_{K-1}][h]
        self.Lpre = [Lf.sum(axis=tuple(range(1 + i, 1 + K))) for i in range(K + 1)]   # Lpre[i][a][m_<i][h]
        self.vocab, self.length = W.N + 3 + K, 1 + (W.T + 1) * K + W.T
        t = np.arange(self.length); self.slot = np.full(self.length, K + 1); self.time = np.zeros(self.length, int)
        for s in range(W.T + 1):
            for i in range(K): self.slot[1 + s * (K + 1) + i] = i; self.time[1 + s * (K + 1) + i] = s
            if s < W.T: self.slot[1 + s * (K + 1) + K] = K; self.time[1 + s * (K + 1) + K] = s
        self.pred_from = np.array([[1 + t * (K + 1) + K + i for i in range(K)] for t in range(W.T)])      # index whose output predicts sprite i at step t+1
    def qmdp(self, t, x, b, cargo):
        a = np.zeros(len(x), int)
        for c in range(self.W.K):
            m = cargo == c
            if m.any(): a[m] = np.einsum('bh,bha->ba', b[m], self.Q[c][t][tuple(x[m].T)]).argmax(1)
        return a
    def episodes(self, rng, B):
        W = self.W; K, T, NH = W.K, W.T, W.NH; cargo, h, x = W.init(rng, B); b = W.prior(cargo); ar = np.arange(B)
        tok = np.zeros((B, self.length), dtype=np.int64); tok[:, 0] = W.N + 3 + cargo; tok[:, 1:1 + K] = x
        out = dict(cargo=cargo, h=[h], b=[b], a=[], m=[], pos=[x], pre=[], law=[])
        for t in range(T):
            a = np.where(rng.random(B) < self.eps, rng.integers(3, size=B), self.qmdp(t, x, b, cargo))
            h, x2, m = W.step(rng, h, x, a); pre, law = [], []
            for i in range(K):
                w = b * self.Lpre[i][(a,) + tuple(m[:, j] for j in range(i))]; w = w / w.sum(1, keepdims=True); pre.append(w)
                nxt = np.stack([(b * self.Lpre[i + 1][(a,) + tuple(m[:, j] for j in range(i)) + (np.full(B, v),)]).sum(1) for v in range(3)], 1)
                law.append(nxt / nxt.sum(1, keepdims=True))
            b = W.filter(b, a, m, x2); x = x2
            tok[:, 1 + t * (K + 1) + K] = W.N + a; tok[:, 1 + (t + 1) * (K + 1): 1 + (t + 1) * (K + 1) + K] = x
            for k, v in (('h', h), ('b', b), ('a', a), ('m', m), ('pos', x), ('pre', np.stack(pre, 1)), ('law', np.stack(law, 1))): out[k].append(v)
        out = {k: (np.stack(v, 1) if isinstance(v, list) else v) for k, v in out.items()}; out['tok'] = tok
        return out          # b (B,T+1,NH); pre (B,T,K,NH); law (B,T,K,3) over moves {left,stay,right}; m (B,T,K)
