"""FIFO baseline: SGLang Paged Experts residency across K and decode load.

Two experiments, both under FIFO continuous batching (no batching policy yet):

- ``closed``: every request is ready at the start and ``batch`` requests decode at once,
  i.e. a fixed concurrency of 1/2/4/8/16.
- ``open``: requests arrive over time (Poisson, or bursts of 4 as in subagent fan-out) at an
  offered load of 1/2/4/8/16 concurrently active requests, with at most 16 decoding at once.

    python scripts/sweep_fifo.py closed
    python scripts/sweep_fifo.py open
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIB = 2**20


def run_one(job):
    from eab.arrivals import ArrivalFIFOScheduler, all_at_once, bursts, poisson
    from eab.config import paged_config
    from eab.expert_bytes import DEEPSEEK_V4_FLASH, expert_bytes
    from expertcache.runner import Benchmark

    config = paged_config(job["dataset"], job["k"], batch_size=job["batch"], seed=job["seed"],
                          max_requests=job["max_requests"], max_tokens=job["max_tokens"])
    n = job["max_requests"] or len(json.loads(Path(job["dataset"]).read_text())["requests"])
    tokens_per_request = job["max_tokens"] or 512
    rate = job["load"] / tokens_per_request if job["load"] else None
    arrivals = {
        "all": lambda: all_at_once(n),
        "poisson": lambda: poisson(n, rate, seed=job["seed"]),
        "bursts4": lambda: bursts(n, rate, 4, seed=job["seed"]),
    }[job["arrival"]]()
    scheduler = ArrivalFIFOScheduler(arrivals)

    run_dir = Path(job["output"]) / job["name"]
    if run_dir.exists():
        shutil.rmtree(run_dir)
    Benchmark(config, scheduler=scheduler).run(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if not job["keep_detail"]:  # a full batch-1 detail is ~330 MB
        shutil.rmtree(run_dir / "detail")

    meta = manifest["policy_metadata"]
    layers = len(manifest["dataset"]["valid_layers"])
    tokens = summary["hit_rate"]["count"] // layers
    page_ins = summary["transfer"]["phases"]["evaluation"]["load_count"]
    per_token = page_ins / tokens
    return {
        **{k: job[k] for k in ("k", "batch", "seed", "arrival", "load")},
        "output_tokens": tokens,
        "hit_rate_mean": summary["hit_rate"]["mean"],
        "page_ins": page_ins,
        "page_ins_per_token": per_token,
        "mib_per_token": {f: per_token * expert_bytes(DEEPSEEK_V4_FLASH, f) / MIB
                          for f in ("mxfp4", "int8_per_channel")},
        "layer_steps": meta["layer_steps"],
        "device_fraction": meta["device_layer_steps"] / meta["layer_steps"],
        "multi_wave_fraction": meta["multi_wave_layer_steps"] / meta["layer_steps"],
        "mean_distinct_per_layer_step": meta["mean_distinct_per_layer_step"],
        "schedule": scheduler.stats.summary(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["closed", "open"])
    p.add_argument("--dataset", default=str(ROOT / "dataset/router_results_sample100/benchmark.json"))
    p.add_argument("--slots", type=int, nargs="+", default=[26, 64, 128])
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8, 16],
                   help="closed: batch sizes; open: offered loads (active requests)")
    p.add_argument("--batch-limit", type=int, default=16, help="open: max requests decoding at once")
    p.add_argument("--arrivals", nargs="+", default=["poisson", "bursts4"], help="open only")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--max-requests", type=int)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--keep-detail", action="store_true")
    p.add_argument("--tag", default="sample100")
    a = p.parse_args()

    base = dict(dataset=a.dataset, output=str(ROOT / "runs" / f"fifo-{a.mode}"),
                max_requests=a.max_requests, max_tokens=a.max_tokens, keep_detail=a.keep_detail)
    jobs = []
    for k in a.slots:
        for level in a.levels:
            for s in a.seeds:
                if a.mode == "closed":
                    jobs.append({**base, "k": k, "batch": level, "seed": s, "arrival": "all", "load": None,
                                 "name": f"k{k}-bs{level}-seed{s}"})
                else:
                    for arr in a.arrivals:
                        jobs.append({**base, "k": k, "batch": a.batch_limit, "seed": s, "arrival": arr,
                                     "load": level, "name": f"k{k}-{arr}-load{level}-seed{s}"})
    jobs.sort(key=lambda j: j["batch"] if a.mode == "closed" else j["load"])  # slow runs first
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(run_one, jobs))
    rows.sort(key=lambda r: (r["k"], r["arrival"], r["load"] or 0, r["batch"], r["seed"]))

    spec = json.loads(Path(a.dataset).read_text())
    payload = {
        "dataset": Path(a.dataset).resolve().relative_to(ROOT).as_posix(),
        "model_id": spec["model_id"], "num_experts": spec["num_experts"], "top_k": spec["top_k"],
        "valid_layers": len(spec["valid_layers"]), "mode": a.mode,
        "batch_limit": a.batch_limit if a.mode == "open" else None,
        "max_requests": a.max_requests, "max_tokens": a.max_tokens, "rows": rows,
    }
    out = ROOT / "results" / f"fifo-{a.mode}-{a.tag}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".md").write_text(render(payload))
    print(render(payload))


def mean(rows, f):
    return sum(f(r) for r in rows) / len(rows)


def render(p):
    e, top_k, layers = p["num_experts"], p["top_k"], p["valid_layers"]
    seeds = sorted({r["seed"] for r in p["rows"]})
    groups = {}
    for r in p["rows"]:
        key = (r["k"], r["arrival"], r["load"] if p["mode"] == "open" else r["batch"])
        groups.setdefault(key, []).append(r)
    scope = f"{p['max_requests'] or 'all'} requests x {p['max_tokens'] or 512} decode tokens"
    lines = [f"# FIFO baseline ({p['mode']}): {p['model_id']}", ""]
    if p["mode"] == "closed":
        lines += [f"Every request ready at the start; `batch` requests decode at once (fixed concurrency). "
                  f"{scope}, shuffled order."]
    else:
        lines += [f"Requests arrive over time at an offered load of `load` concurrently active requests "
                  f"(arrival rate = load / 512 per step); at most {p['batch_limit']} decode at once. {scope}, "
                  "shuffled order. Time is in decode steps."]
    lines += [
        "",
        f"SGLang Paged Experts residency: K slots per layer, device path for steps with at most K routed "
        f"entries, host waves otherwise. E={e}, top-k={top_k}, {layers} routed layers. "
        f"Mean of seeds {', '.join(map(str, seeds))}. MiB/token: page-ins x expert size (MXFP4 13.4 MB, "
        "official DeepSeek-V4-Flash experts; INT8 24.1 MB, the traced W8A8 checkpoint).",
        "",
    ]
    level = "batch" if p["mode"] == "closed" else "load"
    head = f"| K (K/E) | arrivals | {level} | mean batch | hit rate | page-ins / token | vs lowest | MiB / token MXFP4 | INT8 | multi-wave | device path |"
    if p["mode"] == "open":
        head += " waiting steps | queue wait p50 / p95 |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    base = {}
    for (k, arr, lv), rs in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        ppt = mean(rs, lambda r: r["page_ins_per_token"])
        base.setdefault((k, arr), ppt)
        row = (f"| {k} ({k / e:.0%}) | {arr} | {lv} | {mean(rs, lambda r: r['schedule']['mean_batch']):.1f} | "
               f"{mean(rs, lambda r: r['hit_rate_mean']):.1%} | {ppt:.1f} | {ppt / base[(k, arr)] - 1:+.1%} | "
               f"{mean(rs, lambda r: r['mib_per_token']['mxfp4']):.0f} | "
               f"{mean(rs, lambda r: r['mib_per_token']['int8_per_channel']):.0f} | "
               f"{mean(rs, lambda r: r['multi_wave_fraction']):.0%} | {mean(rs, lambda r: r['device_fraction']):.0%} |")
        if p["mode"] == "open":
            row += (f" {mean(rs, lambda r: r['schedule']['steps_with_waiting']):.0%} | "
                    f"{mean(rs, lambda r: r['schedule']['queue_wait_p50']):.0f} / "
                    f"{mean(rs, lambda r: r['schedule']['queue_wait_p95']):.0f} |")
        lines.append(row)
    lines += [
        "",
        "- page-ins / token: host-to-device expert copies summed over all routed layers, per output token.",
        "- vs lowest: relative to the lowest batch/load of the same K and arrivals.",
        "- multi-wave: layer-steps whose distinct experts exceed K. device path: layer-steps with at most K "
        "routed entries (decided by the CUDA-graph kernel in SGLang).",
        "- waiting steps: steps at which more requests were ready than could decode (room for a batching policy).",
        "- Offline counts only: no timing, no pre-copy, no MTP.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
