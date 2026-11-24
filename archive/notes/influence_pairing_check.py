# Brute-force check of  P(a_t | history, G) ∝ π0(a) · α_t · T^a · β_{t+1}
# on a random controlled HMM, uniform open-loop prior policy, goal G = {s_T in goal set}.
import itertools, numpy as np
rng = np.random.default_rng(0)
S, A, O, T = 3, 2, 2, 4          # states, actions, obs, horizon (actions a_0..a_{T-1}, states s_0..s_T)
M = rng.random((A, O, S, S)); M /= M.sum(axis=(1, 3), keepdims=True)   # M[a,o,s,s'] = P(o,s'|s,a)
mu = rng.random(S); mu /= mu.sum()
goal = np.array([1., 0., 0.])    # G = {s_T = 0}
Ta = M.sum(1)                    # T^a
Tbar = Ta.mean(0)
def beta(t):                     # β_t(s) = P(G | s_t = s) under the uniform prior policy
    b = goal.copy()
    for _ in range(T - t): b = Tbar @ b
    return b
worst = 0.
for t in range(T):
    for acts in itertools.product(range(A), repeat=t):
        for obs in itertools.product(range(O), repeat=t):
            # brute force: joint over (a_t, rest of future) with G
            num = np.zeros(A)
            for a in range(A):
                for fut in itertools.product(range(A), repeat=T - t - 1):
                    v = mu.copy()
                    for k in range(t): v = v @ M[acts[k], obs[k]]
                    v = v @ Ta[a]
                    for f in fut: v = v @ Ta[f]
                    num[a] += v @ goal
            brute = num / num.sum()
            al = mu.copy()
            for k in range(t): al = al @ M[acts[k], obs[k]]
            al /= al.sum()
            form = np.array([al @ Ta[a] @ beta(t + 1) for a in range(A)]); form /= form.sum()
            worst = max(worst, abs(brute - form).max())
print("max |brute - formula| =", worst)
# inert-intention check: if T^a does not depend on a, the posterior over a is uniform
M2 = np.repeat(M[:1], A, 0); Ta2 = M2.sum(1)
al = mu; print("no-influence posterior:", [float(al @ Ta2[a] @ goal) for a in range(A)])
# consequence form: tilting toward f by eps raises E[f(s_{t+1})] by eps * Var_{π0}(α T^a f) to first order
f = rng.standard_normal(S); al = mu; eps = 1e-5
v = np.array([al @ Ta[a] @ f for a in range(A)])
p = np.array([al @ Ta[a] @ (1 + eps * f) for a in range(A)]); p /= p.sum()
print("consequence: finite diff", float((p @ v - v.mean()) / eps), " Var", float(v.var()))
