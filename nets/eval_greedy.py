"""Re-evaluate saved reward nets with a greedy policy (argmax), 20,000 episodes each.
Run: python eval_greedy.py runs/rew_scratch_e0.3_s0 ...   (CPU, a few seconds per net)"""
import sys, json, numpy as np, torch
from world import World, Batched
from model import GPT
from exact_checks import Reward
from train_reward import rollout
for d in sys.argv[1:]:
    a = json.load(open(f"{d}/results.json"))['args']; W = World(NL=a['lanes'], gains=tuple(a['gains']), STAY=a['stay']); BW = Batched(W)
    G = Reward(W, a['bad'], a['jump_cost'], 0.0, last_exit=a['last_exit'])
    net = GPT(vocab=W.NV + 4 + W.NL, n_out=4, max_len=2 * W.T + 2, d=a['d'], layers=a['layers'], value_head=True)
    net.load_state_dict(torch.load(f"{d}/net.pt", map_location='cpu')); net.eval()
    out = []
    for greedy in (False, True):
        r = rollout(net, BW, G, np.random.default_rng(5), 'cpu', 20000, greedy=greedy); j = ~r['end_alive']
        out.append(f"{'greedy ' if greedy else 'sampled'} return {r['R'].mean():+.3f}  jumps by gain " + " ".join(f"{j[r['k'] == k].mean():.2f}" for k in range(W.NG))
                   + "  safe by gain " + " ".join(f"{(r['R'][r['k'] == k] == 1).mean():.2f}" for k in range(W.NG)))
    print(d.split('/')[-1] + "\n  " + "\n  ".join(out), flush=True)
