"""Cache-side reference: clairvoyant replacement (Belady) vs LRU, same FIFO schedule.

Both keep Paged Experts' constraints (K slots per layer, waves, no bypass); only the victim
choice differs. Compared with the scheduling Oracles, this shows which side has more room.
LRU numbers come from ``results/fifo-closed-<tag>.json`` (same configs, matching seeds).

    python scripts/sweep_cache.py
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_one(job):
    from expertcache.runner import Benchmark

    from eab.arrivals import ArrivalFIFOScheduler, all_at_once
    from eab.config import paged_config

    config = paged_config(job["dataset"], job["k"], batch_size=job["batch"], seed=job["seed"],
                          max_requests=job["max_requests"], max_tokens=job["max_tokens"],
                          policy="eab.policies:BeladyPaged", visibility="oracle")
    n = job["max_requests"] or len(json.loads(Path(job["dataset"]).read_text())["requests"])
    run_dir = Path(job["output"]) / f"k{job['k']}-bs{job['batch']}-seed{job['seed']}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    Benchmark(config, scheduler=ArrivalFIFOScheduler(all_at_once(n))).run(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    shutil.rmtree(run_dir / "detail")
    tokens = summary["hit_rate"]["count"] // len(manifest["dataset"]["valid_layers"])
    return {**{k: job[k] for k in ("k", "batch", "seed")}, "hit_rate_mean": summary["hit_rate"]["mean"],
            "page_ins_per_token": summary["transfer"]["phases"]["evaluation"]["load_count"] / tokens}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=str(ROOT / "dataset/router_results_sample100/benchmark.json"))
    p.add_argument("--slots", type=int, nargs="+", default=[26, 64, 128])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--max-requests", type=int)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--tag", default="sample100")
    a = p.parse_args()

    base = dict(dataset=a.dataset, output=str(ROOT / "runs/cache-belady"), max_requests=a.max_requests,
                max_tokens=a.max_tokens)
    jobs = [{**base, "k": k, "batch": b, "seed": s} for k in a.slots for b in a.batch_sizes for s in a.seeds]
    jobs.sort(key=lambda j: j["batch"])
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(run_one, jobs))

    lru = {}
    lru_path = ROOT / f"results/fifo-closed-{a.tag}.json"
    if lru_path.exists() and not (a.max_requests or a.max_tokens):
        for r in json.loads(lru_path.read_text())["rows"]:
            lru[(r["k"], r["batch"], r["seed"])] = r
    adm = {}
    adm_path = ROOT / f"results/admission-window-{a.tag}.json"
    if adm_path.exists() and not (a.max_requests or a.max_tokens):
        for r in json.loads(adm_path.read_text())["rows"]:
            adm[(r["k"], r["batch"], r["seed"], r["variant"])] = r["page_ins_per_token"]

    lines = ["# Cache side: Belady vs LRU under the same FIFO schedule", "",
             "All requests ready at the start, FIFO, fixed concurrency `batch`. Both policies keep Paged Experts' "
             "constraints (K slots per layer, waves, no bypass). Belady evicts the expert used farthest in the "
             "future; it sees future routes, like the scheduling Oracles. The last column is the best "
             "scheduling Oracle on the same setting (admission, window = all waiting requests, LRU).", "",
             "| K (K/E) | batch | LRU page-ins / token | Belady | Belady vs LRU | LRU hit rate | Belady hit rate | admission Oracle (all) vs FIFO |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: (r["k"], r["batch"], r["seed"])):
        l = lru.get((r["k"], r["batch"], r["seed"]))
        a_all = adm.get((r["k"], r["batch"], r["seed"], "oracle-wall"))
        a_fifo = adm.get((r["k"], r["batch"], r["seed"], "fifo"))
        lines.append(
            f"| {r['k']} ({r['k'] / 256:.0%}) | {r['batch']} | {l['page_ins_per_token']:.1f} | "
            f"{r['page_ins_per_token']:.1f} | {r['page_ins_per_token'] / l['page_ins_per_token'] - 1:+.1%} | "
            f"{l['hit_rate_mean']:.1%} | {r['hit_rate_mean']:.1%} | "
            f"{f'{a_all / a_fifo - 1:+.1%}' if a_all and a_fifo else '-'} |" if l else
            f"| {r['k']} | {r['batch']} | - | {r['page_ins_per_token']:.1f} | - | - | {r['hit_rate_mean']:.1%} | - |")
    lines += ["", "- page-ins / token: host-to-device expert copies over all routed layers, per output token.",
              "- Both references see the future; neither is deployable. Offline counts only.", ""]
    out = ROOT / "results" / f"cache-belady-{a.tag}"
    out.with_suffix(".json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
