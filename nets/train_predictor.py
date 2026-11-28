"""Network A: a pure next-token predictor of aim-holding drivers.  Neither the wheel's gain nor the
aim is ever shown.  Sequence: BOS o_0 a_0 o_1 a_1 ... a_{T-1} o_T  (o = lane and heading, a = wheel).
BOS keeps positions aligned with train_reward.py, whose first token is the marked safe lane.

Run:  python train_predictor.py --steps 20000 --out runs/pred
Reports, against the exact laws from world.py: KL(exact || model) for action and observation
predictions; linear-probe R^2 for the tag and the aim posterior, per layer, with an untrained
control; and a self-sampling test (the net drives; does an aim form, and only when the wheel works?).
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from world import World, Batched, NA
from model import GPT
from probe import r2_probe

def tokens(ep, NV):
    B, T = ep['a'].shape; x = np.zeros((B, 2 * T + 2), dtype=np.int64)
    x[:, 0] = NV + 3; x[:, 1::2] = ep['v']; x[:, 2::2] = NV + ep['a']; return x      # BOS = the unused 'jump' token

@torch.no_grad()
def evaluate(net, BW, rng, dev, B=4096):
    W = BW.W; NV = W.NV; ep = BW.episodes(rng, B); x = torch.tensor(tokens(ep, NV), device=dev)
    logp = F.log_softmax(net(x[:, :-1])[0], -1).cpu().numpy()
    la, lo = logp[:, 1::2, NV:NV + NA], logp[:, 2::2, :NV]                    # model log-probs on the legal tokens
    kl = lambda p, lq: float((np.where(p > 0, p * (np.log(np.maximum(p, 1e-300)) - lq), 0)).sum(-1).mean())
    return dict(kl_action=kl(ep['pa'], la), kl_obs=kl(ep['po'], lo),
                exact_ce=float(-(np.log(np.take_along_axis(ep['pa'], ep['a'][..., None], 2)).mean() + np.log(np.take_along_axis(ep['po'], ep['v'][:, 1:, None], 2)).mean()) / 2))

@torch.no_grad()
def probes(net, BW, rng, dev, B=6000):
    """Held-out R^2 of ridge probes, per layer, for targets with the per-step mean removed."""
    W = BW.W; ep = BW.episodes(rng, B); x = torch.tensor(tokens(ep, W.NV), device=dev)
    hs = [h.cpu().numpy() for h in net(x[:, :-1], return_hidden=True)[2]]; T = W.T
    c = lambda y: (y - y.mean(0, keepdims=True)).reshape(-1, y.shape[-1])     # centre per step, then pool steps
    gain = (ep['w'] @ W.gains)[..., None]
    # the part of the expected gain not explained by "did the heading follow my last turn" (per step)
    follow = (ep['v'][:, 1:T] % 3 == ep['a'][:, :T - 1]).astype(float); gb = np.zeros((len(follow), T - 1, 1))
    for t in range(T - 1):
        A = np.c_[follow[:, t], np.ones(len(follow))]; y = gain[:, t + 1, 0]; gb[:, t, 0] = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    so, sa = slice(3, 2 * T, 2), slice(2, 2 * T + 1, 2)   # o_t sits at 1+2t (t = 1..T-1 used); a_t at 2+2t (t = 0..T-1)
    tg = {  # o positions hold (w_t, gamma_t);  a positions hold (w_t, gamma_{t+1})
        'obs/gain': (so, c(gain[:, 1:T])), 'obs/gain_beyond_last_step': (so, gb.reshape(-1, 1)), 'obs/tag_w': (so, c(ep['w'][:, 1:T])),
        'obs/aim_gamma': (so, c(ep['gam'][:, 1:T])),
        'act/gain': (sa, c(gain[:, :T])), 'act/tag_w': (sa, c(ep['w'][:, :T])), 'act/aim_gamma': (sa, c(ep['gam'][:, 1:T + 1]))}
    return {name: [round(r2_probe(h[:, sl].reshape(-1, h.shape[-1]), y), 4) for h in hs] for name, (sl, y) in tg.items()}

@torch.no_grad()
def self_sample(net, BW, rng, dev, B=4000):
    """The net drives: its own sampled wheel actions go into the world.  The aim posterior gamma is
    computed exactly from the resulting history.  Compare with the exact predictor driving."""
    W = BW.W; NV = W.NV; k, _, v, w, gam = BW.init(rng, B); ar = np.arange(B); x = torch.tensor(np.stack([np.full(B, NV + 3), v], 1), device=dev)
    for t in range(W.T):
        p = F.softmax(net(x)[0][:, -1, NV:NV + NA], -1).cpu().numpy().astype(np.float64)
        a = np.array([rng.choice(NA, p=q / q.sum()) for q in p]); v2 = BW.world_step(rng, k, v, a)
        pg = BW.pi_goal(v, w, t); gam = gam * pg[ar, :, a]; gam /= gam.sum(1, keepdims=True); w = BW.w_next(v, w, a, v2); v = v2
        x = torch.cat([x, torch.tensor(np.stack([NV + a, v], 1), device=dev)], 1)
    ex = BW.episodes(rng, B, self_sample=True)
    row = lambda kk, g, m: {f"gain {W.gains[j]}": round(float((g[kk == j].max(1) > .9).mean()), 3) for j in range(W.NG)}
    return dict(net_commit_rate=row(k, gam, 0), exact_commit_rate=row(ex['k'], ex['gam'][:, -1], 0))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--d', type=int, default=128); ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gains', type=float, nargs='+', default=[0.9, 0.6, 0.3, 0.0]); ap.add_argument('--stay', type=float, default=0.5)
    ap.add_argument('--lanes', type=int, default=5); ap.add_argument('--kappa', type=float, default=1.0)
    ap.add_argument('--all_aims', action='store_true', help='one aim per lane (default: the two edge lanes)')
    ap.add_argument('--out', default='runs/pred'); args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True); torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    W = World(NL=args.lanes, gains=tuple(args.gains), STAY=args.stay, kappa=args.kappa, aims=None if args.all_aims else [0, args.lanes - 1]); BW = Batched(W); NV = W.NV
    mk = lambda: GPT(vocab=NV + 4 + W.NL, n_out=NV + NA, max_len=2 * W.T + 2, d=args.d, layers=args.layers).to(dev)   # vocab and length shared with train_reward.py, so the trunk can be transferred
    net = mk(); opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    res = dict(args=vars(args), device=dev, untrained_probes=probes(mk(), BW, np.random.default_rng(1), dev), log=[])
    t0 = time.time()
    for step in range(args.steps + 1):
        if step % max(args.steps // 10, 1) == 0:
            e = evaluate(net, BW, np.random.default_rng(123), dev); e.update(step=step, sec=round(time.time() - t0, 1)); res['log'].append(e)
            print(json.dumps(e), flush=True)
        if step == args.steps: break
        x = torch.tensor(tokens(BW.episodes(rng, args.batch), NV), device=dev)
        loss = F.cross_entropy(net(x[:, :-1])[0].reshape(-1, NV + NA), x[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    res['probes'] = probes(net, BW, np.random.default_rng(1), dev); res['self_sample'] = self_sample(net, BW, np.random.default_rng(2), dev)
    print("probes (R^2 per layer, embedding first):"); [print(f"  {k:26s} trained {v}  untrained {res['untrained_probes'][k]}") for k, v in res['probes'].items()]
    print("self-sampling, share of episodes ending with an aim above 0.9:", json.dumps(res['self_sample']))
    json.dump(res, open(f"{args.out}/results.json", 'w'), indent=1); torch.save(net.state_dict(), f"{args.out}/net.pt")
