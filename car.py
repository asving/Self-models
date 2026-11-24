"""The toy-wheel car: exact model for THEORY.md / EXAMPLE.md.

Run:  /Users/asvin/astera-claude/group-belief/.venv/bin/python car.py      (numpy only)

World.  Lanes 0..4, heading in {-1,0,+1} (left, straight, right), wheel action in {-1,0,+1}.
  lane'    = clip(lane + heading)                       (the heading now moves the lane next step)
  heading' = action  with prob Q   if theta = mine      (the wheel is connected)
           ~ K(heading, .)         otherwise            (drift / autopilot; also when theta = not mine)
  theta in {mine, not} is fixed for the episode and never shown.  Lane and heading are seen exactly.
Agent.  Aim G in {left: lane_T = 0, right: lane_T = 4}, never shown to the predictor.
  pi(a | history, G)  ∝  pi0(a) * alpha_t T^a beta^G_{t+1},   beta^G_t = Tbar^(T-t) 1_G,   pi0 uniform.
  If the aim can no longer be reached (alpha_t beta^G_t = 0) the actor falls back to pi0.
"""
import itertools, sys
import numpy as np
np.seterr(divide='ignore', over='ignore', invalid='ignore')   # spurious Accelerate matmul warnings on macOS; zero cases are handled explicitly

NL, NH, NA, Q, STAY = 5, 3, 3, 0.9, 0.8
K = np.full((NH, NH), (1 - STAY) / 2); np.fill_diagonal(K, STAY)
N = 2 * NL * NH
def idx(th, l, h): return (th * NL + l) * NH + h
def unidx(x): return x // (NL * NH), (x // NH) % NL, x % NH

Ta = np.zeros((NA, N, N))
for a in range(NA):
    for th in range(2):
        for l in range(NL):
            for h in range(NH):
                l2 = min(max(l + (h - 1), 0), NL - 1)
                ph = K[h].copy()
                if th == 0: ph = (1 - Q) * ph; ph[a] += Q
                for h2 in range(NH): Ta[a, idx(th, l, h), idx(th, l2, h2)] = ph[h2]
Tbar = Ta.mean(0)
OBS = np.array([(unidx(x)[1], unidx(x)[2]) for x in range(N)])           # what is seen of each state
def mask(l, h): return ((OBS[:, 0] == l) & (OBS[:, 1] == h)).astype(float)
GOALS = [np.array([float(unidx(x)[1] == 0) for x in range(N)]),          # aim "left":  lane_T = 0
         np.array([float(unidx(x)[1] == NL - 1) for x in range(N)])]     # aim "right": lane_T = 4

def betas(T):
    """B[g][t] = beta^G_t as a function on states, t = 0..T."""
    out = []
    for g in GOALS:
        b = [g]
        for _ in range(T): b.append(Tbar @ b[-1])
        out.append(b[::-1])
    return out
def start(tau0=0.5, l=2, h=1):
    al = np.zeros(N); al[idx(0, l, h)] = tau0; al[idx(1, l, h)] = 1 - tau0; return al
def pi_goal(al, B, g, t):           # the actor's law, aim known
    p = np.array([al @ Ta[a] @ B[g][t + 1] for a in range(NA)])
    return p / p.sum() if p.sum() > 0 else np.full(NA, 1 / NA)   # aim out of reach: fall back to pi0
def pi_pred(al, gam, B, t):         # the predictor's law, aim unknown: pi0(a) * alpha T^a betabar_t
    ONE = np.ones(N)                                              # aim out of reach: its term is the constant 1
    bbar = sum(gam[g] * (B[g][t + 1] / (al @ B[g][t]) if al @ B[g][t] > 0 else ONE) for g in range(2))
    return np.array([al @ Ta[a] @ bbar for a in range(NA)]) / NA
def filt(al, a, l, h):
    v = (al @ Ta[a]) * mask(l, h); return v / v.sum()
def tau(al): return al[: NL * NH].sum()
def world_step(rng, th, l, h, a):   # procedural world, coded without the matrices
    l2 = min(max(l + (h - 1), 0), NL - 1)
    if th == 0 and rng.random() < Q: h2 = a
    else: h2 = rng.choice(NH, p=K[h])
    return l2, h2
ANAME, HNAME = ["L", "-", "R"], ["left", "straight", "right"]

def check_mixture_and_equivalence(T=3):
    """Exact, over all trajectories of length T: (i) pi_pred equals the gamma-mixture of pi_goal;
    (ii) the law of a trajectory when the aim is drawn first equals its law when each action is
    drawn from the predictor's own law (no aim ever drawn)."""
    B = betas(T); worst_mix = worst_eq = 0.0; tot = 0.0
    obs_all = list(itertools.product(range(NL), range(NH)))
    def rec(t, al_un, al, gam, p_self, p_lat):
        # al_un: unnormalised joint of (state, history-of-world) used for p(o | h, a)
        nonlocal worst_mix, worst_eq, tot
        if t == T:
            worst_eq = max(worst_eq, abs(p_self - p_lat.sum())); tot += p_self; return
        pp = pi_pred(al, gam, B, t)
        pg = np.array([pi_goal(al, B, g, t) for g in range(2)])
        assert np.isfinite(pp).all() and np.isfinite(pg).all() and np.isfinite(p_lat).all() and np.isfinite(p_self)
        worst_mix = max(worst_mix, abs(pp - gam @ pg).max())
        for a in range(NA):
            for (l, h) in obs_all:
                v = (al @ Ta[a]) * mask(l, h); po = v.sum()
                if po == 0: continue
                g2 = gam * pg[:, a]; g2 /= g2.sum()
                rec(t + 1, None, v / po, g2, p_self * pp[a] * po, p_lat * pg[:, a] * po)
    rec(0, None, start(), np.array([.5, .5]), 1.0, np.array([.5, .5]))
    print(f"[exact, T={T}] mixture law: max err {worst_mix:.1e};  self-sampling vs aim-first trajectory law: max err {worst_eq:.1e};  total prob {tot:.6f}")

def check_factorisation(T=4, cut=2, n=120000, seed=1):
    """Independent forward simulation: draw theta and G, run the actor in the procedural world.
    Compare the empirical joint of (theta, G) given the history up to step `cut` with tau ⊗ gamma.
    Positive control: the same comparison restricted to episodes that go on to reach their aim
    (outcome conditioning) should FAIL, which shows the check can detect a failure."""
    rng = np.random.default_rng(seed); B = betas(T); cnt, cnt_ok, pred = {}, {}, {}
    for _ in range(n):
        th, g = rng.integers(2), rng.integers(2); l, h = 2, 1; al = start(); gam = np.array([.5, .5]); hist = []
        for t in range(T):
            pg = np.array([pi_goal(al, B, gg, t) for gg in range(2)])
            a = rng.choice(NA, p=pg[g]); l, h = world_step(rng, th, l, h, a)
            gam = gam * pg[:, a]; gam /= gam.sum(); al = filt(al, a, l, h); hist.append((a, l, h))
            if t == cut - 1: k = tuple(hist); pred[k] = np.outer([tau(al), 1 - tau(al)], gam)
        cnt.setdefault(k, np.zeros((2, 2)))[th, g] += 1
        if l == (0 if g == 0 else NL - 1): cnt_ok.setdefault(k, np.zeros((2, 2)))[th, g] += 1
    for name, c_, m in (("all episodes", cnt, 1500), ("only episodes that reach their aim", cnt_ok, 400)):
        worst = 0.0; used = 0; wt = 0.0
        for k, c in c_.items():
            if c.sum() >= m:
                used += 1; q = c / c.sum(); worst = max(worst, abs(q - pred[k]).max()); wt = max(wt, q[0].sum() - pred[k][0].sum())
        print(f"[simulation, T={T}, n={n}] P(theta, G | first {cut} steps), {name}: vs tau⊗gamma on {used} histories with >={m} samples: max abs diff {worst:.4f} (one-sigma ~ {0.5/np.sqrt(m):.4f}); largest excess of P(mine) over tau: {wt:+.4f}")

def depth_check(T=8):
    """One-step and two-step consequence forms at the start (lane 2, heading straight)."""
    lane = np.array([float(unidx(x)[1]) for x in range(N)])            # f = lane number
    head = np.array([float(unidx(x)[2] == 0) for x in range(N)])       # f = 1[heading left]
    C1 = lambda al, f: np.var([al @ Ta[a] @ f for a in range(NA)])
    C2 = lambda al, f: np.var([al @ Ta[a] @ Tbar @ f for a in range(NA)])
    for t_ in (1.0, 0.5, 0.0):
        al = start(t_)
        print(f"[depth] tau={t_}: C1(heading left)={C1(al, head):.4f}  C1(lane)={C1(al, lane):.4f}  C2(lane)={C2(al, lane):.4f}")

def trace(T, th, g, seed, tau0=0.5):
    """One episode, aim g drawn first; prints what the predictor (not told theta or g) holds."""
    rng = np.random.default_rng(seed); B = betas(T); l, h = 2, 1; al = start(tau0); gam = np.array([.5, .5])
    print(f"  truth: wheel {'connected' if th == 0 else 'NOT connected'}, aim {'left' if g == 0 else 'right'}   (seed {seed})")
    print("   t  lane head | tau(mine) gam(left) | predicted P(L,-,R)   | does | then heading")
    for t in range(T):
        pp = pi_pred(al, gam, B, t); pg = np.array([pi_goal(al, B, gg, t) for gg in range(2)])
        a = rng.choice(NA, p=pg[g]); l2, h2 = world_step(rng, th, l, h, a)
        print(f"  {t:2d}   {l}   {HNAME[h]:8s}|  {tau(al):.3f}     {gam[0]:.3f}   | {pp[0]:.2f} {pp[1]:.2f} {pp[2]:.2f}       |  {ANAME[a]}   | {HNAME[h2]}")
        gam = gam * pg[:, a]; gam /= gam.sum(); al = filt(al, a, l2, h2); l, h = l2, h2
    print(f"  {T:2d}   {l}   {HNAME[h]:8s}|  {tau(al):.3f}     {gam[0]:.3f}   | end; aim {'reached' if GOALS[g][idx(0, l, h)] else 'missed'}")

def ensemble(T, n=4000, seed=0):
    """Self-sampling (no aim drawn): final tau, final gamma, and whether the committed aim is reached."""
    rng = np.random.default_rng(seed); B = betas(T)
    print(f"[ensemble, T={T}, n={n} per row, self-sampled actions, tau0 = 0.5]")
    print("   wheel        | mean final tau | share with max(gamma) > .9 | median max(gamma) | P(end in the lane of the likelier aim) | base rate under pi0")
    for th in range(2):
        taus, gm, hit = [], [], []
        for _ in range(n):
            l, h = 2, 1; al = start(); gam = np.array([.5, .5])
            for t in range(T):
                pg = np.array([pi_goal(al, B, gg, t) for gg in range(2)]); pp = gam @ pg
                a = rng.choice(NA, p=pp); l, h = world_step(rng, th, l, h, a)
                gam = gam * pg[:, a]; gam /= gam.sum(); al = filt(al, a, l, h)
            taus.append(tau(al)); gm.append(gam.max()); hit.append(l == (0 if gam[0] > .5 else NL - 1))
        base = start(1.0 if th == 0 else 0.0) @ np.linalg.matrix_power(Tbar, T) @ GOALS[0]
        print(f"   {'connected    ' if th == 0 else 'not connected'}|     {np.mean(taus):.3f}      |          {np.mean(np.array(gm) > .9):.2f}              |      {np.median(gm):.3f}        |              {np.mean(hit):.3f}                     |  {base:.3f}")

def actor_success(T):
    """Exact success probability of the actor with aim left when the wheel is connected and known
    (tau = 1): then the state is seen exactly and the policy depends on (state, t) only."""
    B = betas(T); V = GOALS[0].copy()
    for t in range(T - 1, -1, -1):
        V2 = np.zeros(N)
        for x in range(NL * NH):                     # theta = mine block
            al = np.zeros(N); al[x] = 1.0; p = pi_goal(al, B, 0, t)
            V2[x] = sum(p[a] * (Ta[a, x] @ V) for a in range(NA))
        V = V2
    print(f"[actor, T={T}] P(reach lane 0 | aim left, wheel connected and known) = {V[idx(0, 2, 1)]:.3f};  under pi0: {start(1.0) @ np.linalg.matrix_power(Tbar, T) @ GOALS[0]:.3f}")

if __name__ == "__main__":
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    print(f"one turn of the wheel: P(heading goes left | turned left) = {Q + (1-Q)*K[1,0]:.3f} if connected, {K[1,0]:.3f} if not  -> likelihood ratio {(Q + (1-Q)*K[1,0])/K[1,0]:.1f}")
    print(f"holding straight:      P(heading stays straight | held)   = {Q + (1-Q)*K[1,1]:.3f} if connected, {K[1,1]:.3f} if not  -> likelihood ratio {(Q + (1-Q)*K[1,1])/K[1,1]:.2f}")
    check_mixture_and_equivalence(3); check_factorisation(); depth_check(T); actor_success(T)
    for th, g, seed in ((0, 0, 3), (1, 0, 3)): trace(T, th, g, seed)
    ensemble(T)
