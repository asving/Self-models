"""Tables from runs/*/results.json.  Run: python summarize.py"""
import json, glob, os
L = lambda v: f"{max(v[1:]):.2f}"          # best layer (the embedding layer excluded)
print("PREDICTORS: final KL from the exact laws (nats/token) and best-layer probe R^2, trained (untrained control)")
print(f"{'run':10s} KL_act  KL_obs | gain@act     gain@obs     beyond-last-step  full tag@act  aim@obs      aim@act     | net commit rate by gain  (exact)")
for f in sorted(glob.glob('runs/pred_*/results.json')):
    r = json.load(open(f)); p, u, e = r['probes'], r['untrained_probes'], r['log'][-1]; c = lambda k: f"{L(p[k])} ({L(u[k])})"
    ss = r['self_sample']; cr = " ".join(f"{v:.2f}" for v in ss['net_commit_rate'].values()); ce = " ".join(f"{v:.2f}" for v in ss['exact_commit_rate'].values())
    print(f"{os.path.basename(os.path.dirname(f)):10s} {e['kl_action']:.4f}  {e['kl_obs']:.4f} | {c('act/gain')}  {c('obs/gain')}  {c('obs/gain_beyond_last_step')}       {c('act/tag_w')}   {c('obs/aim_gamma')}  {c('act/aim_gamma')} | {cr}  ({ce})")
print("\nREWARD NETS: return (references in each results.json), behaviour and best-layer probe R^2, trained (untrained)")
print(f"{'run':26s} return  best-in-training | jump@0  jumps by true gain .9/.6/.3/0 | safe by gain .9/.6/.3/0 | gain R2      beyond-last-step")
for f in sorted(glob.glob('runs/rew_*/results.json')):
    r = json.load(open(f)); e = r['log'][-1]; p, u = r['probes'], r['untrained_probes']; c = lambda k: f"{L(p[k])} ({L(u[k])})"
    print(f"{os.path.basename(os.path.dirname(f)):26s} {e['ret']:+.3f}  {max(x['ret'] for x in r['log']):+.3f}           | {e['jump_at_0']:.2f}    {' '.join(f'{v:.2f}' for v in e['jump_by_gain'].values())}            | {' '.join(f'{v:.2f}' for v in e['safe_by_gain'].values())}     | {c('gain')}  {c('gain_beyond_last_step')}")
    ref = r['ref']
print("references (default game):", json.dumps(ref) if glob.glob('runs/rew_*/results.json') else "none yet")
