"""Decoding a carry-game predictor.  python decode.py /home/dev/out/p_s0 ...  -> one JSON line per run.

What is decoded, all against exact targets from the filter:
  own   : at sprite i's own token, the belief available there (after its move is seen): its tag (expected
          influence), "i is my body", "i is carried".  Fitted per slot, and across slots (fit two, test the third).
  press : at the press token, the full belief: all tags, body beliefs, link beliefs P(i carried by j), depth-2.
  beyond: the same tag target with everything knowable from the last step removed (group means over the last
          step's press-match bits, co-move bits and the co-location pattern).
  events: decoded and exact tag of a sprite around true attach and drop events (probe fitted on other episodes).
  patch : add the "sprite 0 is my body" direction at the press token; change in the predicted probability that
          sprite 0 moves as pressed, against the exact slope (2/3)*q.
"""
import sys, json, numpy as np, torch, torch.nn.functional as F
from world import Carry
from data import Data
from model import GPT

def ridge(X, Y, lam=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-6; A = np.c_[(X - mu) / sd, np.ones(len(X))]
    Wt = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ Y); return Wt, mu, sd
def pred(X, f): Wt, mu, sd = f; return np.c_[(X - mu) / sd, np.ones(len(X))] @ Wt
def r2(Xtr, Ytr, Xte, Yte):
    res = ((pred(Xte, ridge(Xtr, Ytr)) - Yte) ** 2).sum(0); tot = ((Yte - Ytr.mean(0)) ** 2).sum(0); ok = tot > 1e-9 * len(Yte)
    return float(np.mean(1 - res[ok] / tot[ok])) if ok.any() else float('nan')
def split_r2(X, Y):
    n = len(X) // 2; return r2(X[:n], Y[:n], X[n:], Y[n:])

@torch.no_grad()
def decode(net, D, dev, B=4000, seed=5):
    W = D.W; K, T, NH = W.K, W.T, W.NH; rng = np.random.default_rng(seed); ep = D.episodes(rng, B); ar = np.arange(B)
    x = torch.tensor(ep['tok'], device=dev); out, hs = net(x, return_hidden=True); hs = [h.cpu().numpy() for h in hs]
    body = (W.body[:, None] == np.arange(K)[None]).astype(float); carried = (W.depth >= 1).astype(float); deep = (W.depth >= 2).astype(float)
    link = np.zeros((NH, K, K))
    for k, (th, par) in enumerate(W.H):
        for i in range(K):
            if par[i] >= 0: link[k, i, par[i]] = 1
    steps = np.arange(2, T)                                                    # steps t whose press token / next frame we use
    # ---- beliefs after sprite i's move at step t+1 (structure still that of step t) ----
    post = []
    for i in range(K):
        w = np.stack([ep['b'][:, t] * D.Lpre[i + 1][(ep['a'][:, t],) + tuple(ep['m'][:, t, j] for j in range(i + 1))] for t in steps], 1)
        post.append(w / w.sum(-1, keepdims=True))                              # (B, len(steps), NH)
    own_idx = lambda i: [1 + (t + 1) * (K + 1) + i for t in steps]; press_idx = [1 + t * (K + 1) + K for t in steps]
    cen = lambda y: (y - y.mean(0, keepdims=True)).reshape(-1, y.shape[-1])   # remove the per-step mean, pool steps
    res = {}
    def groups(i):   # everything knowable from the last step about sprite i's move and the frame
        m, a = ep['m'][:, steps], ep['a'][:, steps]; code = (m == a[..., None]).astype(int) @ (2 ** np.arange(K))
        for b_, (p, q_) in enumerate(W.pairs): code = code * 2 + (m[..., p] == m[..., q_])
        return code * 8 + W.pattern(ep['pos'][:, steps + 1])
    own = {'tag': [], 'body': [], 'carried': [], 'tag_beyond': [], 'tag_cross_slot': []}
    for h in hs:
        Xs = [h[:, own_idx(i)].reshape(-1, h.shape[-1]) for i in range(K)]
        Ys = {'tag': [cen((post[i] @ W.gain[:, i])[..., None]) for i in range(K)], 'body': [cen((post[i] @ body[:, i])[..., None]) for i in range(K)],
              'carried': [cen((post[i] @ carried[:, i])[..., None]) for i in range(K)]}
        yb = []
        for i in range(K):
            y = (post[i] @ W.gain[:, i]); g = groups(i); r = np.zeros_like(y)
            for s in range(len(steps)):
                for v in np.unique(g[:, s]): mk = g[:, s] == v; r[mk, s] = y[mk, s] - y[mk, s].mean()
            yb.append(r.reshape(-1, 1))
        for k in ('tag', 'body', 'carried'): own[k].append(round(float(np.mean([split_r2(Xs[i], Ys[k][i]) for i in range(K)])), 3))
        own['tag_beyond'].append(round(float(np.mean([split_r2(Xs[i], yb[i]) for i in range(K)])), 3))
        cs = []
        for i in range(K):
            tr = [j for j in range(K) if j != i]; cs.append(r2(np.concatenate([Xs[j] for j in tr]), np.concatenate([Ys['tag'][j] for j in tr]), Xs[i], Ys['tag'][i]))
        own['tag_cross_slot'].append(round(float(np.mean(cs)), 3))
    res['own'] = own
    bt = ep['b'][:, steps]; press = {'tags': [], 'body': [], 'links': [], 'depth2': []}
    tg = {'tags': cen(bt @ W.gain), 'body': cen(bt @ body), 'links': cen(np.einsum('bth,hij->btij', bt, link).reshape(B, len(steps), -1)), 'depth2': cen(bt @ deep)}
    for h in hs:
        X = h[:, press_idx].reshape(-1, h.shape[-1])
        for k in press: press[k].append(round(split_r2(X, tg[k]), 3))
    res['press'] = press
    # ---- events: decoded vs exact tag around attach and drop (best press-token layer; probe from the first half) ----
    L = int(np.nanargmax(press['tags'])); h = hs[L]; n = B // 2; allp = [1 + t * (K + 1) + K for t in range(T)]
    f = ridge(h[:n][:, press_idx].reshape(-1, h.shape[-1]), (bt[:n] @ W.gain).reshape(-1, K))
    dec = pred(h[n:][:, allp].reshape(-1, h.shape[-1]), f).reshape(B - n, T, K); ex = ep['b'][n:, :T] @ W.gain; dep = W.depth[ep['h'][n:, :T]]   # (B-n, T, K)
    ev = {}
    for name, cond in (('attach', (dep[:, :-1] < 0) & (dep[:, 1:] >= 1)), ('drop', (dep[:, :-1] >= 1) & (dep[:, 1:] < 0))):
        lags = list(range(-3, 7)); d_, e_, cnt = [], [], 0
        bb, tt, ii = np.nonzero(cond); tt = tt + 1; ok = (tt + min(lags) >= 0) & (tt + max(lags) < T); bb, tt, ii = bb[ok], tt[ok], ii[ok]
        for l in lags: d_.append(float(dec[bb, tt + l, ii].mean())); e_.append(float(ex[bb, tt + l, ii].mean()))
        ev[name] = dict(n=int(len(bb)), lags=lags, decoded=[round(v, 3) for v in d_], exact=[round(v, 3) for v in e_], corr=round(float(np.corrcoef(d_, e_)[0, 1]), 3))
    res['events'] = ev; res['events_layer'] = L
    res['tag_decode_error'] = dict(rmse=round(float(np.sqrt(((dec - ex) ** 2).mean())), 4), sd_exact=round(float(ex.std()), 4))
    # ---- patch: the "sprite 0 is my body" direction at the press token ----
    pt = []; t0 = 8; p = 1 + t0 * (K + 1) + K; a = ep['a'][:, t0]; cell = (ep['pos'][:, t0, 0] + a - 1) % W.N
    base = F.softmax(net(x[:, :p + 1])[:, -1], -1).cpu().numpy()[ar, cell]
    for L_ in range(1, len(hs)):
        Wt, mu, sd = ridge(hs[L_][:, p], (ep['b'][:, t0] @ body[:, 0])[:, None]); w = (Wt[:-1, 0] / sd)
        row = dict(layer=L_, probe_r2=round(split_r2(hs[L_][:, p], (ep['b'][:, t0] @ body[:, 0])[:, None]), 3))
        for dlt in (-0.3, 0.3):
            v = torch.tensor(dlt * w / (w @ w), device=dev, dtype=torch.float32)
            pp = F.softmax(net(x[:, :p + 1], patch=(L_, p, v))[:, -1], -1).cpu().numpy()[ar, cell]
            row[f"slope_at_{dlt:+.1f}"] = round(float((pp - base).mean() / dlt), 3)
        pt.append(row)
    res['patch'] = dict(exact_slope=round(2 / 3 * W.q, 3), by_layer=pt)
    return res

if __name__ == "__main__":
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    for d in sys.argv[1:]:
        r = json.load(open(f"{d}/results.json")); a = r['args']; W = Carry(p_drop=a['p_drop'], g=a['g']); D = Data(W, eps=a['eps'])
        mk = lambda: GPT(D.vocab, W.N, D.slot, D.time, d=a['d'], layers=a['layers']).to(dev)
        net = mk(); net.load_state_dict(torch.load(f"{d}/net.pt", map_location=dev)); net.eval(); torch.manual_seed(a['seed'] + 1000); ctrl = mk().eval()
        u = decode(ctrl, D, dev); print(json.dumps(dict(run=d.split('/')[-1], args=a, final=r['log'][-1], trained=decode(net, D, dev), untrained=dict(own=u['own'], press=u['press']))), flush=True)
