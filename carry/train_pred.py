"""A pure predictor on the carry game: predicts every sprite's next position; presses come from a noisy
QMDP player (eps of them random).  Reports KL from the exact law, in nats per predicted token.
python train_pred.py --steps 30000 --out /home/dev/out/p0"""
import argparse, json, os, time, hashlib, numpy as np, torch, torch.nn.functional as F
from world import Carry
from data import Data
from model import GPT

def targets(D, ep):
    """Per predicted token: the three candidate cells and the exact law over them."""
    W = D.W; cells = (ep['pos'][:, :-1, :, None] + np.arange(3) - 1) % W.N          # (B,T,K,3)
    return cells, ep['law']
@torch.no_grad()
def evaluate(net, D, rng, dev, B=2048):
    ep = D.episodes(rng, B); cells, law = targets(D, ep); x = torch.tensor(ep['tok'], device=dev)
    lp = F.log_softmax(net(x), -1).cpu().numpy()[:, D.pred_from]                     # (B,T,K,N)
    lq = np.take_along_axis(lp, cells, -1); kl = (law * (np.log(np.maximum(law, 1e-300)) - lq)).sum(-1)
    blind = (law * (np.log(np.maximum(law, 1e-300)) - np.log(1 / 3))).sum(-1)       # a predictor with no tags: every move uniform
    return dict(kl=float(kl.mean()), kl_tagblind=float(blind.mean()), kl_by_slot=[float(v) for v in kl.mean((0, 1))])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=30000); ap.add_argument('--batch', type=int, default=512); ap.add_argument('--d', type=int, default=128)
    ap.add_argument('--layers', type=int, default=4); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eps', type=float, default=0.3); ap.add_argument('--p_drop', type=float, default=0.1); ap.add_argument('--g', type=float, default=0.9)
    ap.add_argument('--out', default='out/p0'); args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True); torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    W = Carry(p_drop=args.p_drop, g=args.g); D = Data(W, eps=args.eps)
    net = GPT(D.vocab, W.N, D.slot, D.time, d=args.d, layers=args.layers).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    idx = torch.tensor(D.pred_from.reshape(-1), device=dev); tgt = torch.tensor((D.pred_from + 1).reshape(-1), device=dev); log = []; t0 = time.time()
    for step in range(args.steps + 1):
        if step % max(args.steps // 15, 1) == 0:
            e = evaluate(net, D, np.random.default_rng(123), dev); e.update(step=step, sec=round(time.time() - t0, 1)); log.append(e); print(json.dumps(e), flush=True)
        if step == args.steps: break
        x = torch.tensor(D.episodes(rng, args.batch)['tok'], device=dev)
        loss = F.cross_entropy(net(x)[:, idx].reshape(-1, W.N), x[:, tgt].reshape(-1)); opt.zero_grad(); loss.backward(); opt.step()
    json.dump(dict(args=vars(args), log=log), open(f"{args.out}/results.json", 'w'), indent=1); torch.save(net.state_dict(), f"{args.out}/net.pt")
    torch.load(f"{args.out}/net.pt", map_location='cpu'); print("checkpoint reloaded, md5", hashlib.md5(open(f"{args.out}/net.pt", 'rb').read()).hexdigest(), flush=True)
