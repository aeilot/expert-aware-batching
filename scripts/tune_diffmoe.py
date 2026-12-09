"""Re-tune Diff-MoE for Paged Experts, then evaluate the tuned settings on held-out requests.

The paper's parameters (dec_in 0.4, dec_out 0.2, threshold 1, max_p 2, K/3 pinned) were set for
Switch top-1 with small caches. This asks whether Diff-MoE's poor showing here is a parameter
problem or a method problem.

Split (seed 0, shuffled, same as sweep_policies.py): the first 20 requests build the hot-expert
profile and are also the tuning set; the other 80 are evaluated, exactly as in
results/policies-sample100.md. Tuning never sees the evaluated requests. Pinning looks slightly
better during tuning than it can on held-out requests, because the tuning set is the profile set.

Grid: hpc in {0, K/6, K/3}; dec_in in {0.4 ... 0.01} with dec_out = dec_in / 2 (the paper's
ratio); threshold in {0.5, 1, 1.5}; max_p in {2, 4, 8}. Two tuned variants are evaluated:

- per-cell: the best setting for each (K, batch), which is generous to Diff-MoE;
- global: one setting for every cell, minimizing the mean ratio to LRU over the tuning grid.

    python scripts/tune_diffmoe.py
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sweep_policies import ROOT, hot_profile, run_one

DEC_IN = [0.4, 0.2, 0.1, 0.05, 0.02, 0.01]
THRESHOLD = [0.5, 1.0, 1.5]
MAX_P = [2.0, 4.0, 8.0]
HPC_FRAC = [0, 6, 3]  # 0: no pinning, else K // frac pinned
PAPER = {"hpc_frac": 3, "dec_in": 0.4, "threshold": 1.0, "max_p": 2.0}


def label(s):
    return f"diffmoe-h{s['hpc_frac']}-d{s['dec_in']}-t{s['threshold']}-m{s['max_p']}"


def params(s, k):
    return {"hpc": k // s["hpc_frac"] if s["hpc_frac"] else 0, "dec_in": s["dec_in"],
            "dec_out": s["dec_in"] / 2, "threshold": s["threshold"], "max_p": s["max_p"]}


def run_all(jobs, cache, workers):
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            done[(r["k"], r["batch"], r["label"])] = r
    todo = [j for j in jobs if (j["k"], j["batch"], j.get("label", j["policy"])) not in done]
    print(f"{len(jobs) - len(todo)} cached, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(workers) as pool, cache.open("a") as f:
        for r in pool.map(run_one, todo):
            f.write(json.dumps(r) + "\n")
            f.flush()
            done[(r["k"], r["batch"], r["label"])] = r
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=str(ROOT / "dataset/router_results_sample100/benchmark.json"))
    p.add_argument("--slots", type=int, nargs="+", default=[26, 64, 128])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--profile-requests", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tag", default="sample100")
    a = p.parse_args()

    hot, profile_ids = hot_profile(a.dataset, a.seed, a.profile_requests)
    total = len(json.loads(Path(a.dataset).read_text())["requests"])
    n_eval = total - a.profile_requests
    cells = [(k, b) for k in a.slots for b in a.batch_sizes]
    grid = [dict(zip(["hpc_frac", "dec_in", "threshold", "max_p"], v))
            for v in itertools.product(HPC_FRAC, DEC_IN, THRESHOLD, MAX_P)]
    common = dict(dataset=a.dataset, seed=a.seed, hot=hot, profile_ids=profile_ids, max_tokens=None)

    # Stage 1: tune on the profile requests.
    tune = dict(common, output=str(ROOT / "runs/tune"), offset=0, max_requests=a.profile_requests,
                n_eval=a.profile_requests, held_out=False)
    jobs = [dict(tune, k=k, batch=b, policy="lru") for k, b in cells]
    jobs += [dict(tune, k=k, batch=b, policy="diffmoe", label=label(s), params=params(s, k))
             for s in grid for k, b in cells]
    jobs.sort(key=lambda j: j["batch"])
    t = run_all(jobs, ROOT / f"runs/tune-diffmoe-{a.tag}.jsonl", a.workers)

    def ratio(s, k, b):
        return t[(k, b, label(s))]["page_ins_per_token"] / t[(k, b, "lru")]["page_ins_per_token"]

    per_cell = {c: min(grid, key=lambda s: ratio(s, *c)) for c in cells}
    best_global = min(grid, key=lambda s: sum(ratio(s, *c) for c in cells) / len(cells))

    # Stage 2: evaluate on the held-out requests.
    ev = dict(common, output=str(ROOT / "runs/tune-eval"), offset=a.profile_requests,
              max_requests=n_eval, n_eval=n_eval)
    jobs = []
    for k, b in cells:
        jobs.append(dict(ev, k=k, batch=b, policy="lru"))
        jobs.append(dict(ev, k=k, batch=b, policy="belady_bypass"))
        for s in {label(x): x for x in (PAPER, best_global, per_cell[(k, b)])}.values():
            jobs.append(dict(ev, k=k, batch=b, policy="diffmoe", label=label(s), params=params(s, k)))
    e = run_all(jobs, ROOT / f"runs/tune-eval-diffmoe-{a.tag}.jsonl", a.workers)

    def fmt(s):
        pin = f"K/{s['hpc_frac']}" if s["hpc_frac"] else "0"
        return f"pin {pin}, dec {s['dec_in']}/{s['dec_in'] / 2:g}, thr {s['threshold']:g}, max {s['max_p']:g}"

    lines = [
        "# Re-tuned Diff-MoE under Paged Experts' K slots", "",
        f"Shuffled requests (seed {a.seed}). Tuning: the first {a.profile_requests} requests (also the hot-expert "
        f"profile), {len(grid)} settings per cell. Evaluation: the other {n_eval} requests, as in "
        "[policies](policies-sample100.md). FIFO with all requests ready, 512 decode tokens each.", "",
        f"Paper setting: {fmt(PAPER)}. Global setting (best mean ratio to LRU over all tuning cells): "
        f"{fmt(best_global)}.", "",
        "Gap closed: share of the LRU-to-Belady-with-bypass gap recovered.", "",
        "| K (K/E) | batch | lru | belady_bypass | paper | global | per-cell | gap closed: paper / global / per-cell | per-cell setting |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    rows = []
    for k, b in cells:
        lru = e[(k, b, "lru")]["page_ins_per_token"]
        bd = e[(k, b, "belady_bypass")]["page_ins_per_token"]
        vals = [e[(k, b, label(s))]["page_ins_per_token"] for s in (PAPER, best_global, per_cell[(k, b)])]
        gap = lru - bd
        closed = " / ".join(f"{(lru - v) / gap:.0%}" if gap > 0 else "-" for v in vals)
        lines.append(f"| {k} ({k / 256:.0%}) | {b} | {lru:.1f} | {bd:.1f} ({bd / lru - 1:+.0%}) | "
                     + " | ".join(f"{v:.1f} ({v / lru - 1:+.0%})" for v in vals)
                     + f" | {closed} | {fmt(per_cell[(k, b)])} |")
        rows.append({"k": k, "batch": b, "lru": lru, "belady_bypass": bd, "paper": vals[0], "global": vals[1],
                     "per_cell": vals[2], "per_cell_setting": per_cell[(k, b)]})
    lines += ["", "Values: page-ins per output token over all routed layers (in parentheses: vs lru). Bypassed "
              "experts count as page-ins. Offline counts only.", ""]
    out = ROOT / "results" / f"diffmoe-tuning-{a.tag}"
    out.with_suffix(".json").write_text(json.dumps({
        "profile_requests": profile_ids, "grid": grid, "paper": PAPER, "global": best_global, "rows": rows,
        "tuning": [{**r, "ratio_to_lru": r["page_ins_per_token"] / t[(r["k"], r["batch"], "lru")]["page_ins_per_token"]}
                   for r in t.values()],
    }, indent=2) + "\n")
    out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
