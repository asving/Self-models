"""Goal-seeking decoys: where does the evidence about "which sprite is mine" come from?
python sim.py > sim_output.txt      (numpy, about a minute; exact filter, simulated returns)

Ring of N cells, K sprites, T steps, goal at cell 0.  Presses are absolute: left, stay, right.
  body : moves as pressed with prob q, else uniformly at random.
  decoy: moves toward the goal (stays if on it) with prob q + (1-q)/3, else one of the other two moves.
So a decoy behaves exactly like a body whose owner always presses toward the goal.
Evidence about sprite i at a step, with g_i = its own goal-ward move:
  press == g_i : likelihood ratio 1 whatever it does            (no evidence)
  press != g_i : rho if it moves as pressed, 1/rho if it moves goal-ward, 1 otherwise;  rho = (1+2q)/(1-q)
so the exact tag is tau_i ∝ rho^(c_i) with c_i a net count over the steps where the press went against sprite i.
"""
import sys, numpy as np
sys.path.insert(0, '../sprites'); from world import Sprites

def run(policy, N=7, K=3, T=10, q=0.7, n=200000, seed=0):
    rng = np.random.default_rng(seed); W = Sprites(N=N, K=K, T=T, q=q); Qt, _ = W.told(); rho = (1 + 2 * q) / (1 - q); ar = np.arange(n)
    th = rng.integers(K, size=n); x = rng.integers(N, size=(n, K)); c = np.zeros((n, K)); R = np.zeros(n); acc, against, tb = [], [], []
    gdir = lambda x: np.where(x == 0, 1, np.where(x <= N // 2, 0, 2))
    for t in range(T):
        tau = rho ** c; tau /= tau.sum(1, keepdims=True); g = gdir(x)
        if policy == 'expert': a = g[ar, th]                                                  # knows its sprite, always goes goal-ward
        elif policy == 'random': a = rng.integers(3, size=n)
        else:
            a = np.einsum('bk,bka->ba', tau, Qt[t][x]).argmax(1)                              # the pairing: tag-weighted told value
            if policy.startswith('probe') and t < int(policy[5:]):                            # deliberate probe: press against as many sprites as possible
                a = np.stack([(g != v).sum(1) for v in range(3)], 1).argmax(1)
        m = np.where(rng.random((n, K)) < q + (1 - q) / 3, g, (g + 1 + rng.integers(2, size=(n, K))) % 3)   # decoys
        mb = np.where(rng.random(n) < q, a, rng.integers(3, size=n)); m[ar, th] = mb
        dev = a[:, None] != g; c += dev * ((m == a[:, None]).astype(int) - (m == g).astype(int)); against.append(dev.mean())
        x = (x + m - 1) % N; R += (x[ar, th] == 0) / T
        tau = rho ** c; tau /= tau.sum(1, keepdims=True); acc.append((tau.argmax(1) == th).mean()); tb.append(tau[ar, th].mean())
    return R.mean(), acc, tb, against

if __name__ == "__main__":
    print("N=7, K=3, T=10, q=0.7; 200,000 episodes each.  'identified' = share of episodes where the exact tag's top sprite is the body.")
    print("'against' = share of (sprite, step) pairs where the press differed from that sprite's own goal-ward move, i.e. where evidence can arise.")
    print(f"{'who presses':34s} return | identified after step 1, 2, 3, 5, 10      | mean tag on the body at step 10 | against (mean)")
    for name, pol in (("expert (knows its sprite)", 'expert'), ("random presses", 'random'), ("pairing on the exact tag", 'qmdp'),
                      ("pairing after 1 probing press", 'probe1'), ("pairing after 2 probing presses", 'probe2'), ("pairing after 3 probing presses", 'probe3')):
        R, acc, tb, ag = run(pol)
        print(f"{name:34s} {R:.4f} | " + "  ".join(f"{acc[i]:.3f}" for i in (0, 1, 2, 4, 9)) + f"      | {tb[-1]:.3f}                           | {np.mean(ag):.3f}", flush=True)
    print("chance identification = 0.333; a sprite told its identity reaches return", f"{Sprites(q=0.7).told()[1][0].mean():.4f}")
