"""Checks and prices for the carry game.  python exact.py > exact_output.txt   (numpy)"""
import numpy as np
from world import Carry

def play(W, policy, n=40000, seed=0):
    """Simulate a policy(t, x, b, cargo) -> presses.  Returns mean return, s.e., and diagnostics."""
    rng = np.random.default_rng(seed); cargo, h, x = W.init(rng, n); b = W.prior(cargo); R = np.zeros(n); ar = np.arange(n)
    att = []; cal = []
    for t in range(W.T):
        a = policy(t, x, b, cargo); h, x2, m = W.step(rng, h, x, a); b = W.filter(b, a, m, x2); x = x2
        R += (x[ar, cargo] == 0) / W.T; att.append((W.depth[h, cargo] >= 0).mean()); cal.append((b[ar, h]).mean())
    return R.mean(), R.std() / np.sqrt(n), att, (b, h, cargo)

if __name__ == "__main__":
    W = Carry(); print(f"hidden states: {W.NH};  TR rows sum to 1: {np.allclose(W.TR.sum(-1), 1)};  move law sums to 1: {np.allclose(W.L.sum(1), 1)}")
    Q = {c: W.told(c)[0] for c in range(W.K)}; ar = None
    def qmdp(t, x, b, cargo):
        a = np.zeros(len(x), int)
        for c in range(W.K):
            m = cargo == c
            if m.any(): a[m] = np.einsum('bh,bha->ba', b[m], Q[c][t][tuple(x[m].T)]).argmax(1)
        return a
    rnd = lambda t, x, b, cargo: np.random.default_rng(t).integers(3, size=len(x))
    v, se, att, (b, h, cargo) = play(W, qmdp)
    # calibration of the filter: does belief(h) match the frequency of the true h?
    bins = np.clip((b.ravel() * 10).astype(int), 0, 9); hit = (np.arange(W.NH)[None] == h[:, None]).ravel()
    print("filter calibration at the end (mean predicted -> observed): " + " ".join(f"{b.ravel()[bins == k].mean():.2f}->{hit[bins == k].mean():.2f}" for k in range(10) if (bins == k).sum() > 300))
    told0 = np.mean([(W.prior(np.array([c]))[0] * W.told(c)[1].reshape(-1, W.NH).mean(0)).sum() for c in range(W.K)])
    print(f"default world (N=7, K=3, T=20, q=0.8, g=0.9, p_att=0.8, p_drop=0.1):")
    print(f"  random presses {play(W, rnd)[0]:.4f} | told-state optimum {told0:.4f} | pairing (QMDP) {v:.4f} ± {se:.4f} | share of steps with the cargo attached under QMDP, by step: " + " ".join(f"{x:.2f}" for x in att[::3]))
    fr = np.mean([W.search(c)[0] for c in range(W.K)]); print(f"  best frame-only policy found {fr:.4f}  ->  price of the tags (QMDP - frame-only) {v - fr:.4f}   (QMDP is a lower bound on the optimum, the search a lower bound on frame-only play)")
