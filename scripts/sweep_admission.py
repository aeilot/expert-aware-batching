"""Admission Oracle follow-ups: wider choice windows, and arrival-driven (open) workloads.

- ``window``: all requests ready at the start; the Oracle chooses among the 4/8 (= batch),
  16, 32 or all oldest waiting requests.
- ``open``: Poisson or burst-of-4 arrivals at an offered load of 16 active requests, at most
  8 or 16 decoding; the Oracle chooses among the batch-size or 32 oldest arrived requests.

Every admitted request decodes every step (no latency cost beyond queueing). The Oracle
scores a candidate by the experts of its first ``horizon`` tokens that are neither resident
nor used by the running requests over their next ``horizon`` tokens.

    python scripts/sweep_admission.py window
    python scripts/sweep_admission.py open
"""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIB = 2**20


def run_one(job):
    from expertcache.data import Dataset
    from expertcache.runner import Benchmark

    from eab.arrivals import bursts, poisson
    from eab.config import paged_config
    from eab.expert_bytes import DEEPSEEK_V4_FLASH, expert_bytes
    from eab.oracle import AdmissionScheduler, RouteMasks
    from eab.policies import PagedLRU

    config = paged_config(job["dataset"], job["k"], batch_size=1, seed=job["seed"],
                          max_requests=job["max_requests"], max_tokens=job["max_tokens"])
    n = job["max_requests"] or len(json.loads(Path(job["dataset"]).read_text())["requests"])
    arrivals = None
    if job["arrival"] != "all":
        rate = job["load"] / (job["max_tokens"] or 512)
        gen = poisson if job["arrival"] == "poisson" else (lambda n, r, seed: bursts(n, r, 4, seed=seed))
        arrivals = gen(n, rate, seed=job["seed"])
    policy = PagedLRU(job["k"])
    masks = RouteMasks(Dataset(config.dataset))
    if job["variant"] == "fifo":
        sched = AdmissionScheduler(masks, policy, batch=job["batch"], mode="fifo", arrivals=arrivals)
    else:
        sched = AdmissionScheduler(masks, policy, batch=job["batch"], mode="oracle", window=job["window"],
                                   horizon=job["horizon"], arrivals=arrivals)

    run_dir = Path(job["output"]) / job["name"]
    if run_dir.exists():
        shutil.rmtree(run_dir)
    Benchmark(config, policy=policy, scheduler=sched).run(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    shutil.rmtree(run_dir / "detail")
    tokens = summary["hit_rate"]["count"] // len(manifest["dataset"]["valid_layers"])
    page_ins = summary["transfer"]["phases"]["evaluation"]["load_count"]
    return {
        **{k: job.get(k) for k in ("k", "batch", "arrival", "load", "variant", "window", "horizon", "seed")},
        "output_tokens": tokens,
        "hit_rate_mean": summary["hit_rate"]["mean"],
        "page_ins_per_token": page_ins / tokens,
        "mib_per_token_mxfp4": page_ins / tokens * expert_bytes(DEEPSEEK_V4_FLASH, "mxfp4") / MIB,
        "schedule": sched.summary(),
    }


def jobs_for(a):
    base = dict(dataset=a.dataset, output=str(ROOT / "runs" / f"admission-{a.mode}"),
                max_requests=a.max_requests, max_tokens=a.max_tokens, horizon=a.horizon)
    jobs = []
    for k in a.slots:
        for s in a.seeds:
            if a.mode == "window":
                for batch in (4, 8):
                    for v, w in [("fifo", None), ("oracle", batch), ("oracle", 16), ("oracle", 32), ("oracle", None)]:
                        label = "fifo" if v == "fifo" else f"oracle-w{w or 'all'}"
                        jobs.append({**base, "k": k, "batch": batch, "arrival": "all", "load": None, "variant": label,
                                     "window": w, "seed": s, "name": f"k{k}-b{batch}-{label}-seed{s}"})
            else:
                for arr in ("poisson", "bursts4"):
                    for batch in (8, 16):
                        for v, w in [("fifo", None), ("oracle", batch), ("oracle", 32)]:
                            label = "fifo" if v == "fifo" else f"oracle-w{w}"
                            jobs.append({**base, "k": k, "batch": batch, "arrival": arr, "load": a.load,
                                         "variant": label, "window": w, "seed": s,
                                         "name": f"k{k}-{arr}-b{batch}-{label}-seed{s}"})
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["window", "open"])
    p.add_argument("--dataset", default=str(ROOT / "dataset/router_results_sample100/benchmark.json"))
    p.add_argument("--slots", type=int, nargs="+", default=[26, 64, 128])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--load", type=int, default=16, help="open: offered load (active requests)")
    p.add_argument("--max-requests", type=int)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tag", default="sample100")
    a = p.parse_args()

    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(run_one, jobs_for(a)))
    spec = json.loads(Path(a.dataset).read_text())
    payload = {"dataset": Path(a.dataset).resolve().relative_to(ROOT).as_posix(), "model_id": spec["model_id"],
               "num_experts": spec["num_experts"], "mode": a.mode, "horizon": a.horizon,
               "load": a.load if a.mode == "open" else None, "max_requests": a.max_requests,
               "max_tokens": a.max_tokens, "rows": rows}
    out = ROOT / "results" / f"admission-{a.mode}-{a.tag}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".md").write_text(render(payload))
    print(render(payload))


def render(p):
    e = p["num_experts"]
    groups = {}
    for r in p["rows"]:
        groups.setdefault((r["k"], r["arrival"], r["batch"], r["variant"]), []).append(r)
    mean = lambda rs, f: sum(f(r) for r in rs) / len(rs)
    seeds = sorted({r["seed"] for r in p["rows"]})
    scope = f"{p['max_requests'] or 'all'} requests x {p['max_tokens'] or 512} decode tokens, shuffled"
    if p["mode"] == "window":
        intro = ("All requests ready at the start; `batch` decode every step. **oracle-wN** admits, among the N "
                 "oldest waiting requests (all: every waiting request), the one whose first "
                 f"{p['horizon']} tokens add the fewest experts beyond the resident set and the running requests' "
                 f"next {p['horizon']} tokens.")
    else:
        intro = (f"Requests arrive at an offered load of {p['load']} active requests (Poisson, or bursts of 4); at "
                 f"most `batch` decode at once. **oracle-wN** chooses among the N oldest arrived requests, by their "
                 f"first {p['horizon']} tokens as above. Time is in decode steps.")
    lines = [f"# Admission Oracle, {p['mode']}: {p['model_id']}", "", intro,
             f"{scope}; seeds {', '.join(map(str, seeds))}.", "",
             "| K (K/E) | arrivals | batch | variant | page-ins / token | vs fifo | MiB / token MXFP4 | hit rate | out of order | most overtaken | queue wait mean / p95 / max | steps with waiting |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order = lambda v: (v != "fifo", len(v), v)
    for key in sorted(groups, key=lambda x: (x[0], x[1], x[2], order(x[3]))):
        k, arr, batch, v = key
        rs = groups[key]
        base = groups.get((k, arr, batch, "fifo"))
        ppt = mean(rs, lambda r: r["page_ins_per_token"])
        rel = ppt / mean(base, lambda r: r["page_ins_per_token"]) - 1 if base else 0.0
        sc = lambda f: mean(rs, lambda r: r["schedule"][f])
        lines.append(
            f"| {k} ({k / e:.0%}) | {arr} | {batch} | {v} | {ppt:.1f} | {rel:+.1%} | "
            f"{mean(rs, lambda r: r['mib_per_token_mxfp4']):.0f} | {mean(rs, lambda r: r['hit_rate_mean']):.1%} | "
            f"{sc('admitted_out_of_order'):.0f} | {sc('overtaken_max'):.0f} | {sc('admission_wait_mean'):.0f} / {sc('admission_wait_p95'):.0f} / "
            f"{sc('admission_wait_max'):.0f} | {sc('steps_with_waiting'):.0%} |")
    lines += ["", "- page-ins / token: host-to-device expert copies over all routed layers, per output token.",
              "- out of order: admissions that skipped an older waiting request. Queue wait: steps from arrival "
              "to admission. Most overtaken: the most admissions any request was passed by.",
              "- The Oracle sees future routes; it is a clairvoyant greedy heuristic, not a proven optimum. Offline "
              "counts only: no timing, no pre-copy, no MTP.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
