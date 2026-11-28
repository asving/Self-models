"""Checks and prices for the sprite game.  Run: python exact.py > exact_output.txt   (numpy; about 3 min)"""
import itertools, numpy as np
from world import Sprites

def brute(W, cue=0):
    """Expectimax over full histories on a tiny instance (independent of the DP's array code)."""
    K, N, T = W.K, W.N, W.T
    def rec(t, x, c):
        if t == T: return 0.0, np.zeros(K)                    # value, per-theta value
        tau = W.tau(np.array(c), cue); best = None
        for a in range(3):
            per = np.zeros(K)
            for m in W.combos:
                x2 = tuple((x[i] + m[i] - 1) % N for i in range(K)); c2 = tuple(c[i] + (m[i] == a) for i in range(K))
                _, sub = rec(t + 1, x2, c2)
                for th in range(K):
                    p = np.prod([W.Pmine[a, m[i]] if i == th else 1 / 3 for i in range(K)])
                    per[th] += p * ((x2[th] == 0) / T + sub[th])
            v = tau @ per
            if best is None or v > best[0] + 1e-12: best = (v, per)
        return best
    tot = np.zeros(K)
    for x in itertools.product(range(N), repeat=K): tot += rec(0, x, (0,) * K)[1]
    return float(W.prior(cue) @ tot / N ** K)

def simulate(W, pols, cue_fixed=None, n=200000, seed=0, memory='counts'):
    """Monte Carlo return of a policy table (goal rotated to cell 0, cue relabelled by solving per cue)."""
    rng = np.random.default_rng(seed); th, x, g, cue = W.init(rng, n); K = W.K; x = (x - g[:, None]) % W.N
    c = np.zeros((n, K), int); last = np.zeros((n, K), int); R = np.zeros(n); ar = np.arange(n)
    for t in range(W.T):
        a = np.zeros(n, int)
        for cu in range(K):
            mk = cue == cu
            mem = c[mk] if memory == 'counts' else (last[mk] if memory == 'last' else np.zeros((mk.sum(), K), int))
            a[mk] = pols[cu][t][tuple(mem.T) + tuple(x[mk].T)]
        x, m = W.step(rng, th, x, a); c += (m == a[:, None]); last = (m == a[:, None]).astype(int); R += (x[ar, th] == 0) / W.T
    return R.mean(), R.std() / np.sqrt(n), (th, c, cue)

if __name__ == "__main__":
    W = Sprites(N=3, K=2, T=3, q=0.5, r=0.3)
    print(f"[check] tiny instance (N=3, K=2, T=3): DP optimum {W.solve()[0]:.6f}   brute-force expectimax {brute(W):.6f}")
    W = Sprites(q=0.5, r=0.5); pols = [W.solve(cue=cu)[1] for cu in range(W.K)]; v = W.solve()[0]
    mc, se, (th, c, cue) = simulate(W, pols)
    print(f"[check] N=7, K=3, T=10, q=0.5, r=0.5: DP optimum {v:.4f}   simulation of its policy {mc:.4f} ± {se:.4f}")
    tt = np.concatenate([W.tau(c[cue == cu], cu) for cu in range(3)]); hit = np.concatenate([(th[cue == cu][:, None] == np.arange(3)) for cu in range(3)])
    bins = np.clip((tt.ravel() * 10).astype(int), 0, 9)
    print("[check] calibration of the final tag (predicted bin centre -> observed frequency):", " ".join(f"{(b + .5) / 10:.2f}->{hit.ravel()[bins == b].mean():.2f}" for b in range(10) if (bins == b).sum() > 200))

    print("\n[prices] return of each policy (random play = 1/N = 0.143).  told = identity known.  frame = best policy found that sees")
    print("         only the current frame, cue and step; last = the same plus last-step match bits.  'tag worth' = optimum - frame.")
    print("   q    r   | told   optimum  qmdp   map    last   frame  cue-only | tag worth   optimum-qmdp")
    for q in (0.5, 0.7):
        for r in (0.0, 0.5, 0.8, 0.95, 1.0):
            W = Sprites(q=q, r=r); told = W.told()[1][0].mean(); o = W.solve()[0]; qm = W.solve(policy='qmdp')[0]; mp = W.solve(policy='map')[0]
            cu = W.solve(policy='cue')[0]; fr = W.search(memory='none')[0]; la = W.search(memory='last')[0]
            print(f"  {q}  {r:4.2f} | {told:.3f}  {o:.3f}    {qm:.3f}  {mp:.3f}  {la:.3f}  {fr:.3f}  {cu:.3f}    | {o - fr:.3f}       {o - qm:.4f}", flush=True)
