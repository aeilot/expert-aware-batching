"""Scheduling Oracle sweeps: how much can regrouping requests save over FIFO?

- ``subbatch``: ``pool`` requests hold KV, ``batch`` decode per step (the RFC's "8 ready, pick
  4"). Round robin vs the clairvoyant greedy Oracle at several max-skip caps; "all" decodes
  the whole pool every step (what SGLang does with every KV-resident request).
- ``admission``: ``batch`` requests decode every step; FIFO admission vs the Oracle choosing
  among the ``batch`` oldest waiting requests by their next ``horizon`` tokens.

    python scripts/sweep_oracle.py subbatch
    python scripts/sweep_oracle.py admission
"""

import argparse
import math
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIB = 2**20


def run_one(job):
    from expertcache.data import Dataset
    from expertcache.runner import Benchmark

    from eab.config import paged_config
    from eab.expert_bytes import DEEPSEEK_V4_FLASH, expert_bytes
    from eab.oracle import AdmissionScheduler, RouteMasks, SubBatchScheduler
    from eab.policies import PagedLRU

    config = paged_config(job["dataset"], job["k"], batch_size=1, seed=job["seed"],
                          max_requests=job["max_requests"], max_tokens=job["max_tokens"])
    policy = PagedLRU(job["k"])
    masks = RouteMasks(Dataset(config.dataset))
    v = job["variant"]
    if job["mode"] == "strong":
        if v == "all":
            sched = AdmissionScheduler(masks, policy, batch=job["pool"], mode="fifo")
        else:
            sched = SubBatchScheduler(masks, policy, pool=job["pool"], batch=job["batch"], **job["kwargs"])
    elif job["mode"] == "subbatch":
        if v == "all":
            sched = AdmissionScheduler(masks, policy, batch=job["pool"], mode="fifo")
        elif v == "round_robin":
            sched = SubBatchScheduler(masks, policy, pool=job["pool"], batch=job["batch"], mode="round_robin")
        else:
            sched = SubBatchScheduler(masks, policy, pool=job["pool"], batch=job["batch"], mode="oracle",
                                      max_skip=job["max_skip"])
    else:
        if v == "fifo":
            sched = AdmissionScheduler(masks, policy, batch=job["batch"], mode="fifo")
        else:
            sched = AdmissionScheduler(masks, policy, batch=job["batch"], mode="oracle",
                                       window=job["batch"], horizon=job["horizon"])

    run_dir = Path(job["output"]) / job["name"]
    if run_dir.exists():
        shutil.rmtree(run_dir)
    Benchmark(config, policy=policy, scheduler=sched).run(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    shutil.rmtree(run_dir / "detail")

    meta = manifest["policy_metadata"]
    tokens = summary["hit_rate"]["count"] // len(manifest["dataset"]["valid_layers"])
    page_ins = summary["transfer"]["phases"]["evaluation"]["load_count"]
    return {
        **{k: job.get(k) for k in ("mode", "k", "pool", "batch", "variant", "max_skip", "horizon", "seed")},
        "output_tokens": tokens,
        "hit_rate_mean": summary["hit_rate"]["mean"],
        "page_ins_per_token": page_ins / tokens,
        "mib_per_token_mxfp4": page_ins / tokens * expert_bytes(DEEPSEEK_V4_FLASH, "mxfp4") / MIB,
        "multi_wave_fraction": meta["multi_wave_layer_steps"] / meta["layer_steps"],
        "schedule": sched.summary(),
    }


def strong_variants(pool, batch):
    """(label, SubBatchScheduler kwargs). Oracles may skip a request 4 steps, or two holds."""
    rr = lambda hold: {"mode": "round_robin", "hold": hold}
    orc = lambda h, hold=1, search="greedy": {"mode": "oracle", "max_skip": max(4, 2 * hold),
                                            "horizon": h, "hold": hold, "search": search}
    out = [("all", {}), ("rr", rr(1)), ("rr-hold4", rr(4)), ("rr-hold16", rr(16)),
           ("greedy-h1", orc(1)), ("greedy-h4", orc(4)), ("greedy-h16", orc(16)),
           ("greedy-h4-hold4", orc(4, 4)), ("greedy-h16-hold16", orc(16, 16))]
    if math.comb(pool, batch) <= 1000:
        out += [("exh-h1", orc(1, search="exhaustive")), ("exh-h4", orc(4, search="exhaustive"))]
    return out


def jobs_for(a):
    base = dict(dataset=a.dataset, output=str(ROOT / "runs" / f"oracle-{a.mode}"), mode=a.mode,
                max_requests=a.max_requests, max_tokens=a.max_tokens)
    jobs = []
    for k in a.slots:
        for s in a.seeds:
            if a.mode == "strong":
                for pool, batch in ((8, 4), (16, 8)):
                    for v, kw in strong_variants(pool, batch):
                        jobs.append({**base, "k": k, "pool": pool, "batch": batch, "variant": v, "kwargs": kw,
                                     "max_skip": kw.get("max_skip"), "seed": s,
                                     "name": f"k{k}-p{pool}b{batch}-{v}-seed{s}"})
            elif a.mode == "subbatch":
                for pool, batch in ((8, 4), (16, 8)):
                    variants = [("all", None), ("round_robin", None)] + [("oracle", m) for m in a.max_skips]
                    for v, m in variants:
                        name = f"k{k}-p{pool}b{batch}-{v}{'' if m is None else m}-seed{s}"
                        jobs.append({**base, "k": k, "pool": pool, "batch": batch, "variant": v,
                                     "max_skip": m, "seed": s, "name": name})
            else:
                for batch in (4, 8):
                    for v, h in [("fifo", None)] + [("oracle", h) for h in a.horizons]:
                        name = f"k{k}-b{batch}-{v}{'' if h is None else h}-seed{s}"
                        jobs.append({**base, "k": k, "batch": batch, "variant": v, "horizon": h,
                                     "seed": s, "name": name})
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["subbatch", "admission", "strong"])
    p.add_argument("--dataset", default=str(ROOT / "dataset/router_results_sample100/benchmark.json"))
    p.add_argument("--slots", type=int, nargs="+", default=[26, 64, 128])
    p.add_argument("--max-skips", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--horizons", type=int, nargs="+", default=[16, 128])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--max-requests", type=int)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tag", default="sample100")
    a = p.parse_args()

    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(run_one, jobs_for(a)))
    spec = json.loads(Path(a.dataset).read_text())
    payload = {"dataset": Path(a.dataset).resolve().relative_to(ROOT).as_posix(), "model_id": spec["model_id"],
               "num_experts": spec["num_experts"], "mode": a.mode, "max_requests": a.max_requests,
               "max_tokens": a.max_tokens, "rows": rows}
    out = ROOT / "results" / f"oracle-{a.mode}-{a.tag}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".md").write_text(render(payload))
    print(render(payload))


def render(p):
    e = p["num_experts"]
    groups = {}
    strong = p["mode"] == "strong"
    sub = p["mode"] in ("subbatch", "strong")
    for r in p["rows"]:
        shape = (r["pool"], r["batch"]) if sub else (None, r["batch"])
        knob = None if strong else (r["max_skip"] if sub else r["horizon"])
        groups.setdefault((r["k"], shape, r["variant"], knob), []).append(r)
    mean = lambda rs, f: sum(f(r) for r in rs) / len(rs)
    seeds = sorted({r["seed"] for r in p["rows"]})
    scope = f"{p['max_requests'] or 'all'} requests x {p['max_tokens'] or 512} decode tokens, shuffled"
    if strong:
        lines = [f"# Stronger Oracles, sub-batching: {p['model_id']}", "",
                 f"`pool` requests hold KV (admitted FIFO, all ready at the start); `batch` of them decode per "
                 f"step. {scope}; mean of seeds {', '.join(map(str, seeds))}.", "",
                 "- **all**: the whole pool decodes every step. **rr**: round robin; **rr-holdL** keeps each "
                 "group for L steps.",
                 "- **greedy-hH**: clairvoyant greedy, scoring requests by the experts of their next H tokens "
                 "(H=1: the current token). **exh-hH**: scores every group exhaustively instead.",
                 "- **greedy-hH-holdL**: keeps the chosen group for L steps (time slicing).",
                 "- Oracles must run a request skipped max(4, 2L) steps in a row.", "",
                 "| K (K/E) | pool / batch | variant | page-ins / token | vs round robin | MiB / token MXFP4 | hit rate | token gap mean / p99 / max | multi-wave |",
                 "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        base_variant = "rr"
    elif p["mode"] == "subbatch":
        lines = [f"# Oracle, sub-batching: {p['model_id']}", "",
                 f"`pool` requests hold KV (admitted FIFO, all ready at the start); `batch` of them decode per "
                 f"step. {scope}; mean of seeds {', '.join(map(str, seeds))}.", "",
                 "- **all**: the whole pool decodes every step (SGLang today).",
                 "- **round_robin**: the `batch` longest-waiting requests decode.",
                 "- **oracle(s)**: clairvoyant greedy, adding the request whose current token adds the fewest "
                 "non-resident experts; a request skipped `s` steps in a row must run.", "",
                 "| K (K/E) | pool / batch | variant | page-ins / token | vs round robin | MiB / token MXFP4 | hit rate | token gap mean / p99 / max | multi-wave |",
                 "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        base_variant = "round_robin"
    else:
        lines = [f"# Oracle, admission: {p['model_id']}", "",
                 f"`batch` requests decode every step; a freed slot admits a waiting request (all ready at the "
                 f"start). {scope}; mean of seeds {', '.join(map(str, seeds))}.", "",
                 "- **fifo**: the oldest waiting request.",
                 "- **oracle(h)**: clairvoyant greedy among the `batch` oldest waiting requests, by the experts "
                 "their first `h` tokens add beyond the running requests' next `h` tokens and the resident set.", "",
                 "| K (K/E) | batch | variant | page-ins / token | vs fifo | MiB / token MXFP4 | hit rate | admitted out of order | admission wait mean / p95 |",
                 "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        base_variant = "fifo"
    for (k, shape, v, knob), rs in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1][1], x[0][2] != "all",
                                                                        x[0][2] != base_variant, x[0][3] or 0)):
        base = groups.get((k, shape, base_variant, None))
        ppt = mean(rs, lambda r: r["page_ins_per_token"])
        rel = ppt / mean(base, lambda r: r["page_ins_per_token"]) - 1 if base else 0.0
        label = v if knob is None else f"{v}({knob})"
        sh = f"{shape[0]} / {shape[1]}" if sub else f"{shape[1]}"
        row = (f"| {k} ({k / e:.0%}) | {sh} | {label} | {ppt:.1f} | {rel:+.1%} | "
               f"{mean(rs, lambda r: r['mib_per_token_mxfp4']):.0f} | {mean(rs, lambda r: r['hit_rate_mean']):.1%} | ")
        sc = lambda f: mean(rs, lambda r: r["schedule"][f])
        if sub:
            row += (f"{sc('token_gap_mean'):.2f} / {sc('token_gap_p99'):.0f} / {sc('token_gap_max'):.0f} | "
                    f"{mean(rs, lambda r: r['multi_wave_fraction']):.0%} |")
        else:
            row += f"{sc('admitted_out_of_order'):.0f} | {sc('admission_wait_mean'):.0f} / {sc('admission_wait_p95'):.0f} |"
        lines.append(row)
    lines += ["", "- page-ins / token: host-to-device expert copies over all routed layers, per output token.",
              "- token gap: decode steps between a request's consecutive tokens (1 = every step).",
              "- The Oracle is a clairvoyant greedy heuristic, not a proven optimum. Offline counts only: no timing, "
              "no pre-copy, no MTP.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
