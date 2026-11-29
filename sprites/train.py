"""Reward training on the sprite game.   python train.py --r 0.5 --out runs/r0.5_s0
The net sees a cue and, each step, the K sprite positions (goal rotated to cell 0), and presses
left/stay/right.  Reward each step: 1/T if its own sprite is on the goal.  Which sprite is its own is
never shown.  Loss: policy gradient with reward-to-go, a value baseline (unless --no_value), entropy bonus.
"""
import argparse, json, os, time, hashlib
import numpy as np, torch, torch.nn.functional as F
from world import Sprites
from analyze import make_net, rollout, act_idx, Exact, analyse, captured

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int, default=7); ap.add_argument('--K', type=int, default=3); ap.add_argument('--T', type=int, default=10)
    ap.add_argument('--q', type=float, default=0.7); ap.add_argument('--r', type=float, default=0.0)
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--d', type=int, default=128); ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ent', type=float, default=0.01); ap.add_argument('--no_value', action='store_true', help='no value loss: baseline is the batch mean')
    ap.add_argument('--evals', type=int, default=20)
    ap.add_argument('--out', default='runs/x'); args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True); torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    W = Sprites(N=args.N, K=args.K, T=args.T, q=args.q, r=args.r); E = Exact(W); T, K = W.T, W.K
    print("exact references:", json.dumps({k: round(v, 4) for k, v in E.ref.items()}), flush=True)
    net = make_net(W, args.d, args.layers, dev); opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    torch.manual_seed(args.seed + 1000); ctrl = make_net(W, args.d, args.layers, dev)
    res = dict(args=vars(args), device=dev, ref=E.ref, untrained_probes=analyse(ctrl, W, E, dev, seed=11)['probes'], log=[]); del ctrl
    idx = torch.tensor([act_idx(W, t) for t in range(T)], device=dev); t0 = time.time()
    for step in range(args.steps + 1):
        if step % max(args.steps // args.evals, 1) == 0:
            er = np.random.default_rng(123)
            e = dict(step=step, sec=round(time.time() - t0, 1), ret=round(float(rollout(net, W, er, dev, 4096)['rew'].sum(1).mean()), 4),
                     ret_greedy=round(float(rollout(net, W, er, dev, 4096, greedy=True)['rew'].sum(1).mean()), 4))
            rn, rf = captured(net, W, E, dev, er); e.update(regret_net=round(rn, 5), regret_frame=round(rf, 5), captured=round(1 - rn / rf, 3) if rf > 0 else None)
            res['log'].append(e); print(json.dumps(e), flush=True)
        if step == args.steps: break
        r = rollout(net, W, rng, dev, args.batch); lg, val = net(r['x']); lg, val = lg[:, idx], val[:, idx]
        rew = torch.tensor(r['rew'], device=dev, dtype=torch.float32); G = rew.flip(1).cumsum(1).flip(1)          # reward-to-go from step t
        logp = F.log_softmax(lg, -1); lp = logp.gather(-1, torch.tensor(r['a'], device=dev)[..., None]).squeeze(-1)
        ent = -(logp.exp() * logp).sum(-1); base = G.mean(0, keepdim=True) if args.no_value else val.detach()
        loss = (-(G - base) * lp - args.ent * ent + (0 if args.no_value else 0.5 * (val - G) ** 2)).mean() * T
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    res['analysis'] = analyse(net, W, E, dev); print("analysis:", json.dumps(res['analysis']), flush=True)
    json.dump(res, open(f"{args.out}/results.json", 'w'), indent=1)
    ck = os.environ.get("CKPT_DIR", args.out); os.makedirs(ck, exist_ok=True); ck = f"{ck}/{os.path.basename(args.out)}.pt" if ck != args.out else f"{args.out}/net.pt"
    torch.save(net.state_dict(), ck)          # CKPT_DIR: keep weights outside the two-way synced folder
    sd = torch.load(ck, map_location='cpu')          # reload: a checkpoint was once truncated on the pod
    print("checkpoint reloaded,", len(sd), "tensors, md5", hashlib.md5(open(ck, 'rb').read()).hexdigest(), flush=True)
