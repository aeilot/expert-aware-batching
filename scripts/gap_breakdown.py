# Where does Belady beat LRU? Batch 1 (requests back to back), per layer, top-6 per step.
# Usage: python scripts/gap_breakdown.py <num_eval_requests> <layer_stride>   (e.g. 20 4)
import sys, numpy as np
from collections import OrderedDict, Counter
from expertcache.contracts import SchedulerConfig
from expertcache.data import Dataset
from expertcache.scheduler import select_requests
ds = Dataset("dataset/router_results_sample100/benchmark.json")
reqs = select_requests(ds, SchedulerConfig(order="shuffled", seed=0))[20:20+int(sys.argv[1])]
layers = ds.spec.valid_layers[::int(sys.argv[2])]
for K in (26, 64, 128):
    tot = Counter()
    for l in layers:
        steps, owner = [], []
        for i, r in enumerate(reqs):
            a = np.asarray(ds.arrays[r.request_id][:, l, :])
            for row in a:
                steps.append(sorted(set(int(x) for x in row))); owner.append(i)
        T = len(steps)
        # next use / last use per (step, expert)
        nxt = [dict() for _ in range(T)]; last = {}
        for t in range(T - 1, -1, -1):
            for e in steps[t]:
                nxt[t][e] = last.get(e, 10**9); last[e] = t
        prev_use = {}; prev = [dict() for _ in range(T)]
        for t in range(T):
            for e in steps[t]:
                prev[t][e] = prev_use.get(e); prev_use[e] = t
        lru = OrderedDict((e, None) for e in range(K)); opt = set(range(K)); nu = {e: 10**9 for e in range(K)}
        for t in range(T):
            cur = set(steps[t])
            for e in steps[t]:
                lh = e in lru
                if lh: lru.move_to_end(e)
                oh = e in opt
                if not oh:
                    if len(opt) >= K:
                        v = max((x for x in opt if x not in cur), key=lambda x: nu[x])
                        opt.remove(v)
                    opt.add(e)
                nu[e] = nxt[t][e]
                if not lh:
                    lru[e] = None
                    while len(lru) > K:
                        for x in lru:
                            if x not in cur: break
                        del lru[x]
                p = prev[t][e]
                if p is None: kind = "first use ever"
                elif owner[p] != owner[t]: kind = "last used by an earlier request"
                else:
                    d = t - p
                    kind = "same request, gap " + ("1-4" if d <= 4 else "5-16" if d <= 16 else "17-64" if d <= 64 else ">64")
                tot["acc"] += 1; tot["lru_miss"] += not lh; tot["opt_miss"] += not oh
                tot[("lru", kind)] += not lh; tot[("opt", kind)] += not oh
    lm, om = tot["lru_miss"], tot["opt_miss"]
    print(f"\nK={K}: LRU misses {lm/tot['acc']:.1%} of accesses, Belady {om/tot['acc']:.1%}, gap {1-om/lm:.0%} of LRU misses")
    kinds = sorted({k[1] for k in tot if isinstance(k, tuple)})
    for kd in kinds:
        a, b = tot[("lru", kd)], tot[("opt", kd)]
        print(f"  {kd:34s} LRU {a/lm:6.1%} of its misses | Belady saves {a-b:7d} = {(a-b)/(lm-om):6.1%} of the gap")
