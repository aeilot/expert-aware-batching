"""Where does Belady beat LRU, by batch size? Classifies every page-in by its reuse.

For each page-in of expert e at step t (one layer), look at e's previous use p in that layer:

- first use: e was never used before in the replay;
- same request, gap d: some request routing to e at t also routed to e at p (d = t - p steps; one
  step is one token of every active request);
- cross request: e was last used only by other requests.

Counts page-ins of SGLang's LRU (device and host paths) and of Belady with and without bypass on
the same schedule (fast replay, identical to ECB), then splits the LRU-to-Belady gap by kind.
Bypassed experts count as page-ins.

    python scripts/gap_breakdown_batched.py --layer-stride 4
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KINDS = ["first use", "same request, gap 1-4", "same request, gap 5-16", "same request, gap 17-64",
         "same request, gap >64", "cross request"]


def kind_of(prev, t, owners):
    if prev is None:
        return "first use"
    p, prev_owners = prev
    if owners & prev_owners:
        d = t - p
        return "same request, gap " + ("1-4" if d <= 4 else "5-16" if d <= 16 else "17-64" if d <= 64 else ">64")
    return "cross request"


def breakdown(w, k, li):
    from eab.fastsim import layer_entries, make_layer

    entries = layer_entries(w, li)
    owners_per_step = []
    for (reqs, _), ent in zip(w.steps, entries):
        top = len(ent) // len(reqs)
        own = defaultdict(set)
        for i, r in enumerate(reqs.tolist()):
            for e in ent[i * top : (i + 1) * top]:
                own[e].add(r)
        owners_per_step.append(own)
    layers = {n: make_layer(n, {}, w, k, entries) for n in ("lru", "belady", "belady_bypass")}
    out = {n: Counter() for n in layers}
    last = {}
    for t, ent in enumerate(entries):
        own = owners_per_step[t]
        distinct = sorted(own)
        lru = layers["lru"]
        _, swaps = lru.device_step(ent) if len(ent) <= k else lru.host_step(distinct)
        loaded = {"lru": [e for _, e in swaps]}
        _, swaps = layers["belady"].step(t, distinct)
        loaded["belady"] = [e for _, e in swaps]
        swaps, byp = layers["belady_bypass"].step_bypass(t, distinct)
        loaded["belady_bypass"] = [e for _, e in swaps] + byp
        for n, es in loaded.items():
            for e in es:
                out[n][kind_of(last.get(e), t, own[e])] += 1
        for e in distinct:
            last[e] = (t, own[e])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=str(ROOT / "dataset/router_results_sample100/benchmark.json"))
    p.add_argument("--slots", type=int, nargs="+", default=[26, 64, 128])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--layer-stride", type=int, default=4)
    p.add_argument("--max-requests", type=int)
    p.add_argument("--output", default=str(ROOT / "results/gap-breakdown-sample100.md"))
    a = p.parse_args()

    from eab.fastsim import load_workload

    lines = ["# Where Belady beats LRU: page-ins by reuse kind", "",
             f"80 held-out requests (seed 0), FIFO, every {a.layer_stride}th routed layer. Each column: share of "
             "the LRU-to-Belady page-in gap from that reuse kind (negative: Belady pages in more of that kind). "
             "LRU column: share of LRU's own page-ins.", ""]
    for b in a.batch_sizes:
        w = load_workload(a.dataset, b, max_requests=a.max_requests)
        layers = range(0, w.routes.shape[2], a.layer_stride)
        for k in a.slots:
            tot = {n: Counter() for n in ("lru", "belady", "belady_bypass")}
            for li in layers:
                for n, c in breakdown(w, k, li).items():
                    tot[n].update(c)
            L, B, BB = (sum(tot[n].values()) for n in ("lru", "belady", "belady_bypass"))
            lines += [f"## batch {b}, K={k} ({k / w.num_experts:.0%})", "",
                      f"LRU {L / w.tokens / len(layers):.2f} page-ins per token-layer; Belady saves {1 - B / L:.0%}, "
                      f"Belady with bypass {1 - BB / L:.0%}.", "",
                      "| reuse kind | share of LRU page-ins | share of Belady gap | share of Belady+bypass gap |",
                      "|---|---:|---:|---:|"]
            for kd in KINDS:
                l, o, ob = tot["lru"][kd], tot["belady"][kd], tot["belady_bypass"][kd]
                g = f"{(l - o) / (L - B):.0%}" if L > B else "-"
                gb = f"{(l - ob) / (L - BB):.0%}" if L > BB else "-"
                lines.append(f"| {kd} | {l / L:.0%} | {g} | {gb} |")
            lines.append("")
            print(f"done batch {b} K={k}", flush=True)
    Path(a.output).write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
