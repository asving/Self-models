"""Tables for the sprite runs.  python summarize.py > summary_output.txt
Reads runs/*/results.json.  For cycle-1 runs (names starting with 'r') the analysis is taken from
reanalysis1.jsonl, which was made after two fixes to analyze.py (see RESULTS.md)."""
import json, glob, os, collections, numpy as np
re1 = {json.loads(l)['run']: json.loads(l) for l in open('reanalysis1.jsonl')} if os.path.exists('reanalysis1.jsonl') else {}
rows = []
for f in sorted(glob.glob('runs/*/results.json')):
    r = json.load(open(f)); n = os.path.basename(os.path.dirname(f)); an = re1[n]['analysis'] if n in re1 else r['analysis']
    rows.append(dict(name=n, a=r['args'], ref=r['ref'], an=an, log=r['log'], fixed=(n in re1) or not n.startswith('r')))
L = lambda v: float(np.nanmax(v[1:]))
def cap(x): p = x['ref']['optimum'] - x['ref']['frame']; return (x['an']['return_greedy'] - x['ref']['frame']) / p if p > 1e-6 else float('nan')
rows.sort(key=lambda x: (x['a']['N'], x['a']['no_value'], x['a']['ent'], x['a']['steps'], x['a']['q'], x['a']['r'], x['a']['seed']))
print("PER RUN.  price = optimum - frame-only.  captured = (greedy - frame-only)/price.  * = analysis made before the two fixes")
print(f"{'run':26s} N q    r    ent  steps  | optimum frame  price | greedy captured | regret/step net   frame  | swap follows  n     | tag R2: own-token beyond-last cross-slot")
for x in rows:
    a, ref, an = x['a'], x['ref'], x['an']; p = an['probes']
    print(f"{x['name'] + ('' if x['fixed'] else ' *'):26s} {a['N']} {a['q']:.1f}  {a['r']:.2f} {a['ent']:.2f} {a['steps']:6d} | {ref['optimum']:.3f}   {ref['frame']:.3f}  {ref['optimum'] - ref['frame']:.3f} | {an['return_greedy']:.3f}  {cap(x):5.2f}    | {an['regret_per_step']['net']:.4f}  {an['regret_per_step']['frame']:.4f}       | {an['swap']['follows']:.2f}  {an['swap']['n']:6d}      | {L(p['tag_at_own_token']):.2f}  {L(p['tag_beyond_last_step']):.2f}  {L(p['tag_cross_slot']):.2f}")
print("\nPER CELL (value loss on, 20,000 steps).  Means over seeds.  t50 = first evaluation step at which captured >= 0.5 (from the mean curve; 'captured' in the")
print("log if present, else from greedy return on 4096 episodes, which is noisy when the price is small)")
cells = collections.defaultdict(list)
for x in rows:
    if not x['a']['no_value'] and x['a']['steps'] == 20000: cells[(x['a']['N'], x['a']['ent'], x['a']['q'], x['a']['r'])].append(x)
print(" N ent  q    r   seeds | price  | captured  swap follows  beyond-last R2 | t50     price x t50")
for k in sorted(cells):
    xs = cells[k]; price = xs[0]['ref']['optimum'] - xs[0]['ref']['frame']
    if price < 1e-6: continue
    def curve(x): return [(e['captured'] if e.get('captured') is not None else (e['ret_greedy'] - x['ref']['frame']) / price) for e in x['log']]
    cur = np.mean([curve(x) for x in xs], 0); steps = [e['step'] for e in xs[0]['log']]; hit = [s for s, c in zip(steps, cur) if c >= 0.5]
    t50 = hit[0] if hit else None
    print(f" {k[0]} {k[1]:.2f} {k[2]:.1f}  {k[3]:.2f}  {len(xs)}    | {price:.3f}  | {np.mean([cap(x) for x in xs]):5.2f}     {np.mean([x['an']['swap']['follows'] for x in xs]):.2f}          {np.mean([L(x['an']['probes']['tag_beyond_last_step']) for x in xs]):.2f}           | {str(t50):7s} {'' if t50 is None else round(price * t50)}")
print("\nLONGER OR SHORTER RUNS: captured over training")
for x in rows:
    if x['a']['steps'] != 20000:
        price = x['ref']['optimum'] - x['ref']['frame']
        print(f" {x['name']} (price {price:.3f}): " + " ".join(f"{e['step'] // 1000}k:{(e['captured'] if e.get('captured') is not None else (e['ret_greedy'] - x['ref']['frame']) / price):.2f}" for e in x['log'][1:]))
print("\nTIME TO HALF, every run with the value loss that reached it.  t50 = first evaluation step with captured >= 0.5 on that run's own curve.")
print("(cycle-3 runs, names c3_*, use the exact-regret measure and finer evaluation steps; the others use greedy return on 4096 episodes)")
pts = []
print(f"{'run':26s} N q    r    ent  | price  | t50     price x t50 | evaluation spacing")
for x in rows:
    if x['a']['no_value']: continue
    price = x['ref']['optimum'] - x['ref']['frame']
    if price < 1e-6: continue
    cur = [(e['step'], e['captured'] if e.get('captured') is not None else (e['ret_greedy'] - x['ref']['frame']) / price) for e in x['log']]
    hit = [s for s, c in cur if c >= 0.5]
    if not hit: continue
    pts.append((price, hit[0], x['a']['ent'], x['name'].startswith('c3')))
    print(f"{x['name']:26s} {x['a']['N']} {x['a']['q']:.1f}  {x['a']['r']:.2f} {x['a']['ent']:.2f} | {price:.4f} | {hit[0]:6d}  {price * hit[0]:6.0f}      | {cur[1][0] - cur[0][0]}")
P = np.array([(p, t) for p, t, e, c in pts]); lp, lt = np.log(P[:, 0]), np.log(P[:, 1]); A = np.c_[lp, np.ones(len(lp))]; sl, ic = np.linalg.lstsq(A, lt, rcond=None)[0]
print(f"\n{len(pts)} runs.  log-log fit: t50 = {np.exp(ic):.0f} * price^({sl:.2f}).   price x t50: median {np.median(P[:, 0] * P[:, 1]):.0f}, range {np.min(P[:, 0] * P[:, 1]):.0f} to {np.max(P[:, 0] * P[:, 1]):.0f}.")
c3 = np.array([(p, t) for p, t, e, c in pts if c]); old = np.array([(p, t) for p, t, e, c in pts if not c])
slo, ico = np.linalg.lstsq(np.c_[np.log(old[:, 0]), np.ones(len(old))], np.log(old[:, 1]), rcond=None)[0]
print(f"fit on cycles 1-2 only ({len(old)} runs): t50 = {np.exp(ico):.0f} * price^({slo:.2f});  its predictions for the cycle-3 runs against what happened:")
for p, t in c3: print(f"   price {p:.4f}: fitted line {np.exp(ico) * p ** slo:7.0f}, rule 500/price {500 / p:7.0f}, observed {t:6.0f}  (observed / rule = {t * p / 500:.2f})")
