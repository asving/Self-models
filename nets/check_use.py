"""Does the greedy policy of a reward net depend on the history beyond the visible state?
Run: python check_use.py runs/<name> ...     (CPU, seconds per net)
For episodes still in the car at steps 2..4 (greedy rollouts), how well is the net's jump/stay
choice reproduced by the best rule that sees only (step, lane, heading, safe lane), only (step,
expected gain rounded to 0.1), or both.  A memoryless policy scores 100% on the first.
Also: the tag probe of a predictor's trunk transferred into the reward layout, before any
reward training (the like-for-like baseline for 'the tag decays')."""
import sys, json, collections, numpy as np, torch
from world import World, Batched
from model import GPT
from exact_checks import Reward
from train_reward import rollout, probes

def load(d, init=None):
    a = json.load(open(f"{d}/results.json"))['args']; W = World(NL=a['lanes'], gains=tuple(a['gains']), STAY=a['stay']); BW = Batched(W)
    G = Reward(W, a.get('bad', 3.0), a.get('jump_cost', 0.3), 0.0, last_exit=a.get('last_exit', 4))
    net = GPT(vocab=W.NV + 4 + W.NL, n_out=4, max_len=2 * W.T + 2, d=a['d'], layers=a['layers'], value_head=True)
    sd = torch.load(f"{d}/net.pt", map_location='cpu')
    if init: own = net.state_dict(); sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape and not k.startswith(('head', 'value'))}
    net.load_state_dict(sd, strict=not init); net.eval(); return net, BW, G

def acc(keys, y):
    d = collections.defaultdict(list)
    for k, v in zip(keys, y): d[k].append(v)
    return sum(max(sum(x), len(x) - sum(x)) for x in d.values()) / len(y)

for d in sys.argv[1:]:
    if d.startswith('trunk:'):
        net, BW, G = load(d[6:], init=True); torch.manual_seed(0)
        p = probes(net, BW, G, np.random.default_rng(1), 'cpu')
        print(f"{d}: transferred trunk, random heads, before reward training: gain R2 by layer {p['gain']}  beyond-last-step {p['gain_beyond_last_step']}", flush=True); continue
    net, BW, G = load(d); W = BW.W; r = rollout(net, BW, G, np.random.default_rng(7), 'cpu', 30000, greedy=True); xs = r['x'].numpy()
    pos, tag, both, y = [], [], [], []
    for t in (2, 3, 4):
        m = r['alive'][:, t]; v = xs[m, 1 + 2 * t]; g = r['g'][m]; eg = np.round(r['w'][m, t] @ W.gains, 1); j = (r['a'][m, t] == 3)
        pos += [(t, a, b) for a, b in zip(v, g)]; tag += [(t, e) for e in eg]; both += [(t, a, b, e) for a, b, e in zip(v, g, eg)]; y += list(j.astype(int))
    y = np.array(y)
    print(f"{d.split('/')[-1]}: {len(y)} decisions at steps 2-4, jump share {y.mean():.2f} | reproduced by: nothing {max(y.mean(), 1 - y.mean()):.3f}, position {acc(pos, y):.3f}, expected gain {acc(tag, y):.3f}, both {acc(both, y):.3f}", flush=True)
