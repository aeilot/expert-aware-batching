"""Replacement policies under Paged Experts' K slots: LRU, Diff-MoE-style, and Belady bounds.

The shuffled requests are split: the first ``--profile-requests`` only build the hot-expert
profile (per layer, by activation count over all their tokens), the rest are evaluated. Every
policy runs on the same evaluated requests under FIFO with fixed concurrency.

- lru: SGLang Paged Experts today (device and host paths).
- pin_lru: K/3 slots pinned to profiled hot experts, LRU waves on the rest (no bypass).
- diffmoe_nopin: Diff-MoE priority replacement with bypass, nothing pinned.
- diffmoe: Diff-MoE: K/3 pinned (HPC), 2K/3 by priority (MPC), bypass for the rest (LPC).
- belady: clairvoyant, no bypass (bound for policies that keep Paged Experts as is).
- belady_bypass: clairvoyant with bypass (bound for policies that may bypass).

    python scripts/sweep_policies.py
"""

import argparse
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ["lru", "pin_lru", "diffmoe_nopin", "diffmoe", "belady", "belady_bypass"]


def hot_profile(dataset_path, seed, n):
    from expertcache.contracts import SchedulerConfig
    from expertcache.data import Dataset
    from expertcache.scheduler import select_requests

    ds = Dataset(dataset_path)
    reqs = select_requests(ds, SchedulerConfig(order="shuffled", seed=seed))[:n]
    hot = {}
    for l in ds.spec.valid_layers:
        c = Counter()
        for r in reqs:
            c.update(np.asarray(ds.arrays[r.request_id][:, l, :]).ravel().tolist())
        hot[str(l)] = [int(e) for e, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))]
    return hot, [r.request_id for r in reqs]


def run_one(job):
    from expertcache.runner import Benchmark

    from eab.arrivals import ArrivalFIFOScheduler, all_at_once
    from eab.config import paged_config

    k, name = job["k"], job["policy"]
    spec = {
        "lru": ("eab.policies:PagedLRU", {"num_slots": k}, "causal"),
        "pin_lru": ("eab.policies:PinnedLRU", {"num_slots": k, "hot": job["hot"], "hpc": k // 3}, "causal"),
        "diffmoe_nopin": ("eab.policies:PagedDiffMoE", {"num_slots": k, "hpc": 0}, "causal"),
        "diffmoe": ("eab.policies:PagedDiffMoE", {"num_slots": k, "hot": job["hot"], "hpc": k // 3}, "causal"),
        "belady": ("eab.policies:BeladyPaged", {"num_slots": k}, "oracle"),
        "belady_bypass": ("eab.policies:BeladyPaged", {"num_slots": k, "bypass": True}, "oracle"),
    }[name]
    config = paged_config(job["dataset"], k, batch_size=job["batch"], seed=job["seed"],
                          max_tokens=job["max_tokens"], policy=spec[0], visibility=spec[2])
    params = {**spec[1], **job.get("params", {})}
    config = config.model_copy(update={
        "policy": config.policy.model_copy(update={"params": params}),
        "scheduler": config.scheduler.model_copy(update={"request_offset": job["offset"],
                                                         "max_requests": job["max_requests"]}),
    })
    n = job["n_eval"]
    run_dir = Path(job["output"]) / f"k{k}-bs{job['batch']}-{job.get('label', name)}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    Benchmark(config, scheduler=ArrivalFIFOScheduler(all_at_once(n))).run(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    shutil.rmtree(run_dir / "detail")
    ids = [r["request_id"] for r in manifest["requests"]["evaluation"]]
    if job.get("held_out", True) and set(ids) & set(job["profile_ids"]):
        raise RuntimeError("profile and evaluation requests overlap")
    tokens = summary["hit_rate"]["count"] // len(manifest["dataset"]["valid_layers"])
    return {"k": k, "batch": job["batch"], "policy": name, "label": job.get("label", name),
            "params": job.get("params", {}), "requests": len(ids),
            "hit_rate_mean": summary["hit_rate"]["mean"],
            "page_ins_per_token": summary["transfer"]["phases"]["evaluation"]["load_count"] / tokens,
            "metadata": manifest["policy_metadata"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=str(ROOT / "dataset/router_results_sample100/benchmark.json"))
    p.add_argument("--slots", type=int, nargs="+", default=[26, 64, 128])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--policies", nargs="+", default=POLICIES)
    p.add_argument("--profile-requests", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-requests", type=int, help="evaluated requests (default: all after the profile)")
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--tag", default="sample100")
    a = p.parse_args()

    hot, profile_ids = hot_profile(a.dataset, a.seed, a.profile_requests)
    total = len(json.loads(Path(a.dataset).read_text())["requests"])
    n_eval = a.max_requests or total - a.profile_requests
    base = dict(dataset=a.dataset, output=str(ROOT / "runs/policies"), seed=a.seed, hot=hot,
                profile_ids=profile_ids, offset=a.profile_requests, max_requests=n_eval, n_eval=n_eval,
                max_tokens=a.max_tokens)
    jobs = [{**base, "k": k, "batch": b, "policy": pol} for k in a.slots for b in a.batch_sizes for pol in a.policies]
    jobs.sort(key=lambda j: j["batch"])
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(run_one, jobs))

    by = {(r["k"], r["batch"], r["policy"]): r for r in rows}
    lines = [
        "# Replacement policies under Paged Experts' K slots", "",
        f"Shuffled requests (seed {a.seed}): the first {a.profile_requests} build the hot-expert profile, the next "
        f"{n_eval} are evaluated ({a.max_tokens or 512} decode tokens each), FIFO with all requests ready. Every "
        "policy keeps K slots per layer.", "",
        "- **lru**: SGLang today. **pin_lru**: K/3 slots pinned to profiled hot experts, LRU on the rest.",
        "- **diffmoe**: Diff-MoE (SC '25) with K/3 pinned, 2K/3 by priority score, bypass for cold experts. "
        "**diffmoe_nopin**: the same without pinning.",
        "- **belady** / **belady_bypass**: clairvoyant bounds without / with bypass.",
        "- Gap closed: share of the LRU-to-Belady gap a policy recovers, against the bound for its class "
        "(belady for no-bypass policies, belady_bypass for bypass policies).", "",
        "| K (K/E) | batch | " + " | ".join(a.policies) + " | gap closed: pin_lru / diffmoe_nopin / diffmoe |",
        "|---|---:|" + "---:|" * len(a.policies) + "---:|",
    ]
    for k in a.slots:
        for b in a.batch_sizes:
            cells = []
            lru = by.get((k, b, "lru"))
            for pol in a.policies:
                r = by.get((k, b, pol))
                if not r:
                    cells.append("-")
                    continue
                v = r["page_ins_per_token"]
                cells.append(f"{v:.1f}" if pol == "lru" or not lru else f"{v:.1f} ({v / lru['page_ins_per_token'] - 1:+.0%})")

            def closed(pol, bound):
                r, bd = by.get((k, b, pol)), by.get((k, b, bound))
                if not (r and bd and lru):
                    return "-"
                gap = lru["page_ins_per_token"] - bd["page_ins_per_token"]
                return f"{(lru['page_ins_per_token'] - r['page_ins_per_token']) / gap:.0%}" if gap > 0 else "-"

            lines.append(f"| {k} ({k / 256:.0%}) | {b} | " + " | ".join(cells) + " | "
                         f"{closed('pin_lru', 'belady')} / {closed('diffmoe_nopin', 'belady_bypass')} / "
                         f"{closed('diffmoe', 'belady_bypass')} |")
    lines += ["", "Values: page-ins per output token over all routed layers (in parentheses: vs lru). Bypassed "
              "experts count as page-ins: they are copied for one step. Offline counts only.", ""]
    out = ROOT / "results" / f"policies-{a.tag}"
    out.with_suffix(".json").write_text(json.dumps({"profile_requests": profile_ids, "rows": rows}, indent=2) + "\n")
    out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
