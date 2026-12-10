"""Open (arrival-driven) admission, many seeds, on the fast step-by-step replay.

The earlier ECB runs (results/admission-open-sample100.md) used 100 requests and one seed, and
queueing at load 16 turned out to swing widely between seeds. This reruns the same setting
(Poisson or bursts of 4, offered load 16, at most 8 or 16 decoding, FIFO vs the clairvoyant
admission Oracle with window = batch or 32) on more requests and several seeds. Each seed sets
both the request order and the arrival sequence.

Default workload: the 3,900 held-out requests of the full release (sample100 excluded), every
4th routed layer, loads 12/14/16 with at most 16 decoding (75/87.5/100% utilization), seeds
0-2. One line per run goes to results/open-<tag>.jsonl (resumable).

At 100% utilization or more the queue grows with the number of requests (a random walk at
100%, without bound above it), so results there depend on how many requests are replayed.

    python scripts/sweep_open.py
    python scripts/sweep_open.py --dataset dataset/router_results_sample100/benchmark.json \
        --tag sample100-seeds --loads 16 --batches 16 8 --layer-stride 1 --seeds 0 1 2 3 4 5 6 7 8 9
    python scripts/sweep_open.py --report
"""

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "dataset/cascade_balanced_4k/router_results_uint8/benchmark.json"
SAMPLE = ROOT / "dataset/router_results_sample100/benchmark.json"
VARIANTS = ["fifo", "oracle-wB", "oracle-w32"]


def load_routes(dataset, seed, stride, exclude_sample):
    import numpy as np
    from expertcache.contracts import SchedulerConfig
    from expertcache.data import Dataset
    from expertcache.scheduler import select_requests

    ds = Dataset(str(dataset))
    reqs = list(select_requests(ds, SchedulerConfig(order="shuffled", seed=seed)))
    if exclude_sample:
        skip = {r["request_id"] for r in json.loads(SAMPLE.read_text())["requests"]}
        reqs = [r for r in reqs if r.request_id not in skip]
    layers = list(ds.spec.valid_layers)[::stride]
    return np.stack([np.asarray(ds.arrays[r.request_id])[:, layers, :] for r in reqs])


def job(args):
    dataset, tag, seed, arrival, load, batch, k, variant, stride, horizon = args
    from eab.arrivals import bursts, poisson
    from eab.fastsched import run_admission

    routes = load_routes(dataset, seed, stride, exclude_sample=(Path(dataset) == FULL))
    n, t_len = routes.shape[:2]
    rate = load / t_len
    arrivals = poisson(n, rate, seed=seed) if arrival == "poisson" else bursts(n, rate, 4, seed=seed)
    window = None if variant == "fifo" else (batch if variant == "oracle-wB" else int(variant.split("-w")[1]))
    r = run_admission(routes, arrivals, batch=batch, k=k, mode="fifo" if variant == "fifo" else "oracle",
                      window=window, horizon=horizon)
    return {"tag": tag, "seed": seed, "arrival": arrival, "load": load, "batch": batch, "k": k,
            "variant": variant, "requests": n, "layer_stride": stride, **r}


def load(path):
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["seed"], r["arrival"], r["load"], r["batch"], r["k"], r["variant"])] = r
    return done


def report(done, out, tag):
    seeds = sorted({key[0] for key in done})
    loads = sorted({key[2] for key in done})
    batches = sorted({key[3] for key in done}, reverse=True)
    lines = [f"# Open (arrival-driven) admission over seeds ({tag})", "",
             f"Offered load L (Poisson, or bursts of 4) with at most `batch` decoding, i.e. utilization L / batch; "
             f"seeds {seeds}. Each seed sets the request order and the arrivals. FIFO vs the clairvoyant admission "
             "Oracle (window = batch, or the 32 oldest arrived requests; first 128 tokens). Cells: mean over seeds "
             "[min, max].", "",
             "| load / batch | K (K/E) | arrivals | steps with waiting (FIFO) | Oracle w=batch vs FIFO | Oracle w=32 vs FIFO | queue wait p95: FIFO → w=32 |",
             "|---|---|---|---:|---:|---:|---:|"]

    def stat(vals, pct=True):
        if not vals:
            return "…"
        f = (lambda x: f"{100 * x:+.1f}%") if pct else (lambda x: f"{100 * x:.0f}%")
        return f"{f(statistics.mean(vals))} [{f(min(vals))}, {f(max(vals))}]"

    for ld in loads:
        for b in batches:
            for k in (26, 64, 128):
                for arr in ("poisson", "bursts4"):
                    key = lambda s, v: (s, arr, ld, b, k, v)
                    fifo = {s: done.get(key(s, "fifo")) for s in seeds}
                    if not any(fifo.values()):
                        continue
                    rel = {v: [done[key(s, v)]["page_ins_per_token"] / fifo[s]["page_ins_per_token"] - 1
                               for s in seeds if fifo[s] and key(s, v) in done] for v in VARIANTS[1:]}
                    waiting = [fifo[s]["steps_with_waiting"] for s in seeds if fifo[s]]
                    p95 = [(fifo[s]["queue_wait_p95"], done[key(s, "oracle-w32")]["queue_wait_p95"])
                           for s in seeds if fifo[s] and key(s, "oracle-w32") in done]
                    p95s = (f"{statistics.mean(x for x, _ in p95):.0f} → {statistics.mean(y for _, y in p95):.0f}"
                            if p95 else "…")
                    lines.append(f"| {ld} / {b} ({ld / b:.0%}) | {k} ({k / 256:.0%}) | {arr} | {stat(waiting, pct=False)} | "
                                 f"{stat(rel['oracle-wB'])} | {stat(rel['oracle-w32'])} | {p95s} |")
    lines += ["", "- steps with waiting: share of decode steps at which more requests were ready than could run "
              "(the only steps where admission can choose). At 100% utilization or more the queue keeps growing "
              "with the number of requests, so those rows depend on the workload size.",
              "- Page-ins per output token over the replayed layers; SGLang's LRU residency; offline counts.", ""]
    out.write_text("\n".join(lines))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=str(FULL))
    p.add_argument("--tag", default="full3900")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--slots", type=int, nargs="+", default=[26, 64, 128])
    p.add_argument("--loads", type=int, nargs="+", default=[12, 14, 16])
    p.add_argument("--batches", type=int, nargs="+", default=[16])
    p.add_argument("--layer-stride", type=int, default=4)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()

    path = ROOT / f"results/open-{a.tag}.jsonl"
    done = load(path)
    todo = [(a.dataset, a.tag, s, arr, ld, b, k, v, a.layer_stride, a.horizon)
            for s in a.seeds for ld in a.loads for b in a.batches for arr in ("poisson", "bursts4")
            for k in a.slots for v in VARIANTS if (s, arr, ld, b, k, v) not in done]
    todo.sort(key=lambda t: -t[4] / t[5])  # most loaded (slowest) first
    if not a.report and todo:
        print(f"{len(done)} done, {len(todo)} to run", flush=True)
        with ProcessPoolExecutor(a.workers) as pool, path.open("a") as f:
            futs = [pool.submit(job, t) for t in todo]
            for i, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[(r["seed"], r["arrival"], r["load"], r["batch"], r["k"], r["variant"])] = r
                print(f"[{i}/{len(todo)}] seed {r['seed']} {r['arrival']} b={r['batch']} K={r['k']} {r['variant']}: "
                      f"{r['page_ins_per_token']:.2f}, waiting {r['steps_with_waiting']:.0%}", flush=True)
    print(report(done, ROOT / f"results/open-{a.tag}.md", a.tag))


if __name__ == "__main__":
    main()
