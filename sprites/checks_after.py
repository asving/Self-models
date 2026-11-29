"""Three checks made after the runs.  python checks_after.py > checks_after_output.txt   (numpy, about 2 min)"""
import json, glob, os, numpy as np
from world import Sprites
rows = []
for f in sorted(glob.glob('runs/*/results.json')):
    r = json.load(open(f)); rows.append((os.path.basename(os.path.dirname(f)), r['args'], r['ref'], r['log']))

print("[1] control with identity visible (r = 1): share of the gap between random play (0.143) and the told optimum (0.684) closed, by step")
for n, a, ref, log in rows:
    if a['r'] == 1.0: print(f"   {n}: " + " ".join(f"{e['step'] // 1000}k:{(e['ret_greedy'] - 1 / 7) / (ref['told'] - 1 / 7):.2f}" for e in log[1:6]) + f" ... 20k:{(log[-1]['ret_greedy'] - 1 / 7) / (ref['told'] - 1 / 7):.2f}")
print("    and the frame-only level is reached early in every cell: first evaluation step at which greedy return >= frame-only - 0.01")
fr = [next((e['step'] for e in log if e['ret_greedy'] >= ref['frame'] - 0.01), None) for n, a, ref, log in rows if not a['no_value'] and a['r'] < 1]
print("   ", sorted(x for x in fr if x is not None), " never:", sum(x is None for x in fr))

print("\n[2] collapse: captured against price x step, all runs with the value loss, whole curves (bins of price x step)")
pts = []
for n, a, ref, log in rows:
    price = ref['optimum'] - ref['frame']
    if a['no_value'] or price < 1e-6: continue
    for e in log[1:]:
        c = e['captured'] if e.get('captured') is not None else (e['ret_greedy'] - ref['frame']) / price
        pts.append((price * e['step'], c, price, a['ent']))
P = np.array(pts); edges = [0, 100, 200, 300, 400, 500, 650, 800, 1000, 1300, 1700, 2300]
print("   price x step |  n   median captured   10th-90th percentile | same, low-price runs only (price <= 0.011)")
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (P[:, 0] >= lo) & (P[:, 0] < hi); ml = m & (P[:, 2] <= 0.011)
    if m.sum() < 3: continue
    q = np.percentile(P[m, 1], [10, 50, 90]); low = f"{np.median(P[ml, 1]):.2f} (n={ml.sum()})" if ml.sum() >= 3 else "-"
    print(f"   {lo:5d}-{hi:5d}  | {m.sum():3d}   {q[1]:.2f}              {q[0]:.2f} to {q[2]:.2f}        | {low}")

print("\n[3] exponent of t50 against price, bootstrap over runs")
T = []
for n, a, ref, log in rows:
    price = ref['optimum'] - ref['frame']
    if a['no_value'] or price < 1e-6: continue
    hit = [e['step'] for e in log if (e['captured'] if e.get('captured') is not None else (e['ret_greedy'] - ref['frame']) / price) >= 0.5]
    if hit: T.append((np.log(price), np.log(hit[0])))
T = np.array(T); rng = np.random.default_rng(0); sl = []
for _ in range(4000):
    b = T[rng.integers(len(T), size=len(T))]; sl.append(np.polyfit(b[:, 0], b[:, 1], 1)[0])
print(f"   {len(T)} runs: slope {np.polyfit(T[:, 0], T[:, 1], 1)[0]:.2f}, 95% bootstrap interval {np.percentile(sl, 2.5):.2f} to {np.percentile(sl, 97.5):.2f}")

print("\n[4] is the frame-only reference a good local optimum?  search from the cue-steering start and from 6 random starts")
rng = np.random.default_rng(1)
for q, r in ((0.7, 0.95), (0.9, 0.95), (0.5, 0.8), (0.7, 0.0)):
    W = Sprites(q=q, r=r); v0, pol0 = W.search(memory='none'); shp = W._shape('none')[1][1:]
    vs = [W.search(memory='none', init=[rng.integers(0, 3, size=shp) for _ in range(W.T)])[0] for _ in range(6)]
    o = W.solve()[0]
    print(f"   q={q} r={r}: optimum {o:.4f}; default start {v0:.4f}; random starts {' '.join(f'{v:.4f}' for v in vs)}; price with the best of them {o - max([v0] + vs):.4f} (was {o - v0:.4f})", flush=True)
W = Sprites(q=0.7, r=0.0); v0, pol = W.search(memory='none'); p = pol[2][0, 0, 0]          # step 2, frame x = (x0, x1, x2)
ong = (np.indices(p.shape) == 0).any(0)
print(f"\n[5] the frame-only policy at r = 0, step 2: press distribution when some sprite is on the goal: " + " ".join(f"{['left','stay','right'][a]} {np.mean(p[ong] == a):.2f}" for a in range(3))
      + ";  when none is: " + " ".join(f"{['left','stay','right'][a]} {np.mean(p[~ong] == a):.2f}" for a in range(3)))
