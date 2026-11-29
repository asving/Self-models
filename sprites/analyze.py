"""Analysis of a reward-trained sprite net against the exact layer.  Used by train.py at the end of a
run; also:  python analyze.py runs/<name>   (re-analyses a saved checkpoint).

Token layout: [cue] then, for each step t, K position tokens (cells, goal rotated to cell 0) and one
press token.  The policy is read at the last position token of step t: index 1 + t(K+1) + K-1.
"""
import sys, json, numpy as np, torch, torch.nn.functional as F
from world import Sprites
from model import GPT
from probe import r2_probe

def layout(W): return W.N + 3 + W.K, 1 + (W.T + 1) * (W.K + 1)          # vocab, max_len
def make_net(W, d, layers, dev): 
    v, L = layout(W); return GPT(vocab=v, n_out=3, max_len=L, d=d, layers=layers, value_head=True).to(dev)
def act_idx(W, t): return 1 + t * (W.K + 1) + W.K - 1

def rollout(net, W, rng, dev, B, greedy=False):
    """Plays B episodes.  Returns tokens x (B, 1+T(K+1)), presses a (B,T), per-step reward rew (B,T),
    positions pos (B,T+1,K), moves mv (B,T,K), counts before each press c (B,T,K), theta, cue."""
    th, pos, g, cue = W.init(rng, B); pos = (pos - g[:, None]) % W.N; ar = np.arange(B)
    x = torch.tensor(np.c_[W.N + 3 + cue, pos], device=dev); c = np.zeros((B, W.K), int)
    A, R, P, M, Cs = [], [], [pos], [], []
    for t in range(W.T):
        with torch.no_grad(): lg = net(x)[0][:, -1].double()
        a = (lg.argmax(-1) if greedy else torch.multinomial(F.softmax(lg, -1), 1).squeeze(1)).cpu().numpy()
        Cs.append(c.copy()); pos, m = W.step(rng, th, pos, a); c = c + (m == a[:, None])
        A.append(a); M.append(m); P.append(pos); R.append((pos[ar, th] == 0) / W.T)
        x = torch.cat([x, torch.tensor(np.c_[W.N + a, pos], device=dev)], 1)
    return dict(x=x[:, :1 + W.T * (W.K + 1)], a=np.stack(A, 1), rew=np.stack(R, 1), pos=np.stack(P, 1), mv=np.stack(M, 1),
                c=np.stack(Cs, 1), th=th, cue=cue)

class Exact:
    """Exact tables for one world: optimal score S[cue][t][a][c][x] = sum_theta tau_theta Q, the best
    frame-only policy found, and the cue-only policy."""
    def __init__(self, W):
        self.W = W; K = W.K; self.S, self.frame, self.cuepol, self.ref = [], [], [], {}
        Qt, Vt = W.told()
        for cue in range(K):
            Tau = W._tau_grid(cue); Wn = np.zeros(W._shape('counts')[1]); S = []
            for t in range(W.T - 1, -1, -1):
                Q = W._Q(Wn, 'counts'); s = (Tau[None] * Q).sum(1); S.append(s.astype(np.float32))
                Wn = np.take_along_axis(Q, np.broadcast_to(s.argmax(0), Wn.shape)[None], 0)[0]
            self.S.append(S[::-1]); self.frame.append(W.search(cue=cue, memory='none')[1]); self.cuepol.append(W.solve(cue=cue, policy='cue')[1])
        self.ref = dict(told=float(Vt[0].mean()), optimum=W.solve()[0], frame=W.search(memory='none')[0], last=W.search(memory='last')[0],
                        cue_only=W.solve(policy='cue')[0], random=1 / W.N)
    def scores(self, cue, t, c, x):
        """(n, 3) exact score of each press for decisions at step t with counts c (n,K) and frame x (n,K)."""
        out = np.zeros((len(cue), 3))
        for cu in range(self.W.K):
            m = cue == cu
            if m.any(): out[m] = self.S[cu][t][(slice(None),) + tuple(c[m].T) + tuple(x[m].T)].T
        return out
    def table_action(self, tabs, cue, t, c, x):
        out = np.zeros(len(cue), int)
        for cu in range(self.W.K):
            m = cue == cu
            if m.any():
                tab = tabs[cu][t]; mem = c[m] if tab.shape[0] > 1 else np.zeros_like(c[m])
                out[m] = tab[tuple(mem.T) + tuple(x[m].T)]
        return out

@torch.no_grad()
def captured(net, W, E, dev, rng, B=4096):
    """Exact regret per decision of the net's greedy press and of the frame-only press, on the net's own
    greedy states.  1 - net/frame is the share of the tag's price the net captures (low-variance: no return noise)."""
    r = rollout(net, W, rng, dev, B, greedy=True); rn = rf = 0.0; ar = np.arange(B)
    for t in range(W.T):
        S = E.scores(r['cue'], t, r['c'][:, t], r['pos'][:, t]); af = E.table_action(E.frame, r['cue'], t, r['c'][:, t], r['pos'][:, t])
        rn += float((S.max(1) - S[ar, r['a'][:, t]]).mean()) / W.T; rf += float((S.max(1) - S[ar, af]).mean()) / W.T
    return rn, rf

@torch.no_grad()
def net_actions(net, x, W, t): return net(x[:, :act_idx(W, t) + 1])[0][:, -1].argmax(-1).cpu().numpy()

@torch.no_grad()
def analyse(net, W, E, dev, B=6000, seed=11, margin=0.003):
    out = {}; rng = np.random.default_rng(seed); K, T, N = W.K, W.T, W.N
    out['return_sampled'] = float(rollout(net, W, rng, dev, 20000)['rew'].sum(1).mean())
    r = rollout(net, W, rng, dev, 20000, greedy=True); out['return_greedy'] = float(r['rew'].sum(1).mean())
    # --- regret per decision on the net's own greedy state distribution ---
    reg = {'net': [], 'frame': [], 'cue': []}; con = {'net': [], 'frame': [], 'n': 0}
    for t in range(T):
        S = E.scores(r['cue'], t, r['c'][:, t], r['pos'][:, t]); best = S.max(1); ar = np.arange(len(S))
        af = E.table_action(E.frame, r['cue'], t, r['c'][:, t], r['pos'][:, t]); ac = E.table_action(E.cuepol, r['cue'], t, r['c'][:, t], r['pos'][:, t])
        for k, a in (('net', r['a'][:, t]), ('frame', af), ('cue', ac)): reg[k].append(best - S[ar, a])
        m = (best - S[ar, af]) > margin                                   # contested: the frame-only press loses value
        con['net'].append((best - S[ar, r['a'][:, t]])[m]); con['frame'].append((best - S[ar, af])[m]); con['n'] += int(m.sum())
    out['regret_per_step'] = {k: float(np.concatenate(v).mean()) for k, v in reg.items()}
    cn, cf = np.concatenate(con['net']), np.concatenate(con['frame'])
    out['contested'] = dict(n=con['n'], share=con['n'] / (T * len(r['th'])), regret_net=float(cn.mean()) if len(cn) else None,
                            regret_frame=float(cf.mean()) if len(cf) else None,
                            use_index=float(1 - cn.mean() / cf.mean()) if len(cn) else None)
    # --- history swap: same frame and cue, the pasts of two sprites exchanged ---
    foll, stay, n = 0, 0, 0; x0 = r['x'].cpu().numpy(); B0 = len(x0); ar = np.arange(B0)
    for t in range(2, T):
        i = rng.integers(K, size=B0); j = (i + 1 + rng.integers(K - 1, size=B0)) % K
        mv = r['mv'][:, :t].copy(); mi, mj = mv[ar, :, i].copy(), mv[ar, :, j].copy(); mv[ar, :, i], mv[ar, :, j] = mj, mi
        c2 = (mv == r['a'][:, :t, None]).sum(1); pos = np.zeros((B0, t + 1, K), int); pos[:, t] = r['pos'][:, t]
        for s in range(t - 1, -1, -1): pos[:, s] = (pos[:, s + 1] - (mv[:, s] - 1)) % N
        S1 = E.scores(r['cue'], t, r['c'][:, t], r['pos'][:, t]); S2 = E.scores(r['cue'], t, c2, r['pos'][:, t])
        a1, a2 = S1.argmax(1), S2.argmax(1); top1, top2 = np.sort(S1, 1), np.sort(S2, 1)
        m = (a1 != a2) & (top1[:, -1] - top1[:, -2] > margin) & (top2[:, -1] - top2[:, -2] > margin)   # a unique best press before and after
        if not m.any(): continue
        x2 = x0.copy()
        for s in range(t + 1): x2[:, 1 + s * (K + 1): 1 + s * (K + 1) + K] = pos[:, s]
        an1 = net_actions(net, r['x'][m], W, t); an2 = net_actions(net, torch.tensor(x2[m], device=dev), W, t)
        ok = an1 == a1[m]                                                 # only cases the net got right before the swap
        foll += int((an2[ok] == a2[m][ok]).sum()); stay += int((an2[ok] == an1[ok]).sum()); n += int(ok.sum())
        out.setdefault('swap_pre_accuracy', []).append(float(ok.mean()))
    out['swap'] = dict(n=n, follows=foll / max(n, 1), unchanged=stay / max(n, 1)); out['swap_pre_accuracy'] = float(np.mean(out.get('swap_pre_accuracy', [0])))
    # --- probes on the net's sampled play ---
    p = rollout(net, W, rng, dev, B); hs = [h.cpu().numpy() for h in net(p['x'], return_hidden=True)[2]]
    cnt = np.concatenate([p['c'], (p['c'][:, -1] + (p['mv'][:, -1] == p['a'][:, -1:]))[:, None]], 1)       # counts after t steps, t = 0..T
    tau = np.stack([np.stack([W.tau(cnt[b, :, :], p['cue'][b]) for b in range(B)])][0])                  # (B, T+1, K)
    steps = range(1, T); pr = {}
    def tgt(i):          # tau_i at sprite i's own token, steps 1..T-1, per-step mean removed; and its part beyond the last step
        y = tau[:, 1:T, i]; bits = (p['mv'][:, :T - 1] == p['a'][:, :T - 1, None]).astype(int)          # (B, T-1, K) last-step match bits
        code = (bits * (2 ** np.arange(K))).sum(-1) * K + p['cue'][:, None]                             # all bits x cue
        yb = np.zeros_like(y)
        for s in range(T - 1):
            for v in np.unique(code[:, s]): mk = code[:, s] == v; yb[mk, s] = y[mk, s] - y[mk, s].mean()
        return (y - y.mean(0)).reshape(-1, 1), yb.reshape(-1, 1)
    def feats(h, i): return np.concatenate([h[:, 1 + t * (K + 1) + i] for t in steps], 0).reshape(B, len(steps), -1).reshape(-1, h.shape[-1]) if False else np.stack([h[:, 1 + t * (K + 1) + i] for t in steps], 1).reshape(-1, h.shape[-1])
    T_ = [tgt(i) for i in range(K)]
    for name, col in (('tag_at_own_token', 0), ('tag_beyond_last_step', 1)):
        pr[name] = [round(float(np.mean([r2_probe(feats(h, i), T_[i][col]) for i in range(K)])), 4) for h in hs]
    # cross-slot: fit on slots 0..K-2, test on slot K-1 (one shared direction for "this one is me"?)
    def cross(h):
        Xtr = np.concatenate([feats(h, i) for i in range(K - 1)]); Ytr = np.concatenate([T_[i][0] for i in range(K - 1)]); Xte, Yte = feats(h, K - 1), T_[K - 1][0]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
        Wt = np.linalg.solve(A.T @ A + 1e-2 * len(A) * np.eye(A.shape[1]), A.T @ Ytr); pred = np.c_[(Xte - mu) / sd, np.ones(len(Xte))] @ Wt
        return round(float(1 - ((pred - Yte) ** 2).sum() / ((Yte - Yte.mean()) ** 2).sum()), 4)
    pr['tag_cross_slot'] = [cross(h) for h in hs]
    ya = (tau[:, 1:T] - tau[:, 1:T].mean(0)).reshape(-1, K)
    pr['tag_at_act_token'] = [round(r2_probe(np.stack([h[:, act_idx(W, t)] for t in steps], 1).reshape(-1, h.shape[-1]), ya), 4) for h in hs]
    out['probes'] = pr
    return out

if __name__ == "__main__":
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; cache = {}
    for d in sys.argv[1:]:
        a = json.load(open(f"{d}/results.json"))['args']; key = (a['N'], a['K'], a['T'], a['q'], a['r'])
        if key not in cache: cache[key] = Exact(Sprites(N=a['N'], K=a['K'], T=a['T'], q=a['q'], r=a['r']))
        E = cache[key]; W = E.W
        net = make_net(W, a['d'], a['layers'], dev); net.load_state_dict(torch.load(f"{d}/net.pt", map_location=dev)); net.eval()
        torch.manual_seed(a['seed'] + 1000); ctrl = make_net(W, a['d'], a['layers'], dev)
        print(json.dumps(dict(run=d.split('/')[-1], args=a, ref=E.ref, analysis=analyse(net, W, E, dev), untrained_probes=analyse(ctrl, W, E, dev)['probes'])), flush=True)
