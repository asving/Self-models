"""Table of sprite runs.  python summarize.py [runs_dir]"""
import json, glob, os, sys
D = sys.argv[1] if len(sys.argv) > 1 else 'runs'; L = lambda v: max(v[1:])
print(f"{'run':18s} greedy  (frame  optimum) | regret/step net  frame | contested: share use_index | swap: n  follows unchanged pre-acc | probes, best layer, trained (untrained): own-token  beyond-last  cross-slot  act-token")
for f in sorted(glob.glob(f'{D}/*/results.json')):
    r = json.load(open(f)); a = r['analysis']; ref = r['ref']; p, u = a['probes'], r['untrained_probes']; c = a['contested']; s = a['swap']
    pc = lambda k: f"{L(p[k]):5.2f} ({L(u[k]):5.2f})"
    ui = f"{c['use_index']:.2f}" if c['use_index'] is not None else " n/a"
    print(f"{os.path.basename(os.path.dirname(f)):18s} {a['return_greedy']:.3f}  ({ref['frame']:.3f}  {ref['optimum']:.3f}) | {a['regret_per_step']['net']:.4f}  {a['regret_per_step']['frame']:.4f}        | {c['share']:.3f}  {ui}             | {s['n']:6d} {s['follows']:.2f}    {s['unchanged']:.2f}      {a['swap_pre_accuracy']:.2f}    | {pc('tag_at_own_token')}  {pc('tag_beyond_last_step')}  {pc('tag_cross_slot')}  {pc('tag_at_act_token')}")
