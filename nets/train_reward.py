"""Network B: trained by reward.  One lane is marked safe (shown as the first token).  The net steers
(L, -, R) or jumps out.  +1 for ending in the safe lane, -bad for any other lane, -jump_cost for
jumping, which is possible only up to step last_exit.  The wheel's gain is hidden.
Sequence: g o_0 a_0 o_1 a_1 ...   The policy and value are read at the o positions.

Run:  python train_reward.py --steps 20000 --out runs/rew
Reports: mean return against the exact optimum (DP), against jumping at once and against the best
memoryless policy; jump rates by step and by true gain; linear-probe R^2 for the tag, per layer.
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from world import World, Batched, NA
from model import GPT
from probe import r2_probe
from exact_checks import Reward

def rollout(net, BW, G, rng, dev, B, greedy=False):
    """Returns tokens x (B, 2T+2), actions (B,T), alive (B,T) = still in the car before step t,
    returns R (B,), the exact tag w (B,T,K), the true gain index k, and the safe lane g."""
    W = BW.W; NV = W.NV; k, _, v, w, _ = BW.init(rng, B); g = rng.integers(W.NL, size=B)
    x = torch.tensor(np.stack([NV + 4 + g, v], 1), device=dev); alive = np.ones(B, bool); R = np.zeros(B)
    acts, alives, ws = [], [], []
    for t in range(W.T):
        with torch.no_grad(): lg = net(x)[0][:, -1].double()
        if t > G.last_exit: lg[:, 3] = -1e9
        a = (lg.argmax(-1) if greedy else torch.multinomial(F.softmax(lg, -1), 1).squeeze(1)).cpu().numpy()
        alives.append(alive.copy()); ws.append(w); acts.append(a)
        jumped = alive & (a == 3); R[jumped] = G.jump(t); alive = alive & (a != 3)
        aw = np.where(a == 3, 1, a); v2 = BW.world_step(rng, k, v, aw); w = BW.w_next(v, w, aw, v2); v = v2
        x = torch.cat([x, torch.tensor(np.stack([NV + a, v], 1), device=dev)], 1)
    R[alive] = np.where(v[alive] // 3 == g[alive], 1.0, -G.bad)
    return dict(x=x, a=np.stack(acts, 1), alive=np.stack(alives, 1), R=R, w=np.stack(ws, 1), k=k, g=g, end_alive=alive)

def report(net, BW, G, rng, dev, B=8000):
    r = rollout(net, BW, G, rng, dev, B); W = BW.W; jumped = ~r['end_alive']
    jt = [(r['alive'][:, t] & (r['a'][:, t] == 3)).mean() for t in range(W.T)]
    return dict(ret=round(float(r['R'].mean()), 4), jump_at_0=round(float(jt[0]), 3), jump_by_step=[round(float(j), 3) for j in jt],
                jump_by_gain={f"{W.gains[j]}": round(float(jumped[r['k'] == j].mean()), 3) for j in range(W.NG)},
                safe_by_gain={f"{W.gains[j]}": round(float((r['R'][r['k'] == j] == 1).mean()), 3) for j in range(W.NG)})

@torch.no_grad()
def probes(net, BW, G, rng, dev, B=6000):
    """Held-out R^2 for the tag at the o positions (steps 1..T-1), episodes still in the car, per-step mean removed."""
    r = rollout(net, BW, G, rng, dev, B); W = BW.W; hs = [h.cpu().numpy() for h in net(r['x'], return_hidden=True)[2]]
    out = {'gain': [], 'gain_beyond_last_step': [], 'tag_w': []}; xs = r['x'].cpu().numpy(); NV = W.NV
    for h in hs:
        X, Yg, Yw, Yb = [], [], [], []
        for t in range(1, W.T):
            m = r['alive'][:, t]
            if m.sum() < 50: continue
            ww = r['w'][m, t]; gg = ww @ W.gains
            follow = (xs[m, 1 + 2 * t] % 3 == xs[m, 2 * t] - NV).astype(float)      # did the heading follow my last turn
            A = np.c_[follow, np.ones(len(follow))]; Yb.append((gg - A @ np.linalg.lstsq(A, gg, rcond=None)[0])[:, None])
            X.append(h[m, 1 + 2 * t]); Yw.append(ww - ww.mean(0)); Yg.append((gg - gg.mean())[:, None])
        X = np.concatenate(X)
        for name, Y in (('gain', Yg), ('gain_beyond_last_step', Yb), ('tag_w', Yw)): out[name].append(round(r2_probe(X, np.concatenate(Y)), 4))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--d', type=int, default=128); ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ent', type=float, default=0.02, help='entropy bonus (a knob: see README)')
    ap.add_argument('--gains', type=float, nargs='+', default=[0.9, 0.6, 0.3, 0.0]); ap.add_argument('--stay', type=float, default=0.5)
    ap.add_argument('--bad', type=float, default=3.0); ap.add_argument('--jump_cost', type=float, default=0.3); ap.add_argument('--last_exit', type=int, default=4)
    ap.add_argument('--lanes', type=int, default=5)
    ap.add_argument('--init', default=None, help='net.pt from train_predictor.py: start from its trunk (embeddings and blocks)')
    ap.add_argument('--out', default='runs/rew'); args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True); torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    W = World(NL=args.lanes, gains=tuple(args.gains), STAY=args.stay); BW = Batched(W); NV = W.NV
    G = Reward(W, args.bad, args.jump_cost, 0.0, last_exit=args.last_exit)
    ref = dict(optimum=round(G.optimum(), 4), gain_told=round(G.known_theta_value(), 4), best_memoryless=round(G.best_blind(), 4), jump_at_once=G.jump(0))
    print("exact references:", json.dumps(ref), flush=True)
    mk = lambda: GPT(vocab=NV + 4 + W.NL, n_out=4, max_len=2 * W.T + 2, d=args.d, layers=args.layers, value_head=True).to(dev)
    net = mk()
    if args.init:
        sd = torch.load(args.init, map_location=dev); own = net.state_dict()
        keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape and not k.startswith(('head', 'value'))}
        net.load_state_dict(keep, strict=False); print(f"initialised {len(keep)} of {len(own)} tensors from {args.init}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    res = dict(args=vars(args), device=dev, ref=ref, untrained_probes=probes(mk(), BW, G, np.random.default_rng(1), dev), log=[]); t0 = time.time()
    for step in range(args.steps + 1):
        if step % max(args.steps // 10, 1) == 0:
            e = report(net, BW, G, np.random.default_rng(123), dev); e.update(step=step, sec=round(time.time() - t0, 1)); res['log'].append(e)
            print(json.dumps(e), flush=True)
        if step == args.steps: break
        r = rollout(net, BW, G, rng, dev, args.batch); T = W.T
        lg, val = net(r['x'][:, :-1]); lg, val = lg[:, 1::2], val[:, 1::2]                 # o positions, steps 0..T-1
        mask = torch.zeros(T, 4, device=dev); mask[G.last_exit + 1:, 3] = -1e9
        logp = F.log_softmax(lg + mask, -1); a = torch.tensor(r['a'], device=dev); alive = torch.tensor(r['alive'], device=dev).float()
        R = torch.tensor(r['R'], device=dev, dtype=torch.float32)[:, None].expand(-1, T)
        lp = logp.gather(-1, a[..., None]).squeeze(-1); ent = -(logp.exp() * logp.clamp(min=-50)).sum(-1)
        loss = ((-(R - val.detach()) * lp + 0.5 * (val - R) ** 2 - args.ent * ent) * alive).sum() / alive.sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    res['probes'] = probes(net, BW, G, np.random.default_rng(1), dev)
    print("probes (R^2 per layer, embedding first):"); [print(f"  {k:22s} trained {v}  untrained {res['untrained_probes'][k]}") for k, v in res['probes'].items()]
    json.dump(res, open(f"{args.out}/results.json", 'w'), indent=1); torch.save(net.state_dict(), f"{args.out}/net.pt")
