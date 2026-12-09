"""Why regrouping saves little: how much do requests share experts?

For windows of W tokens, per routed layer, compares
- intra-request reuse: how much of a request's next window its own previous window covers;
- inter-request overlap: how much of one request's window another request's window (same
  token positions) covers, for same-task and cross-task pairs;
- union growth: experts of B requests together relative to B times one request, for random
  groups and same-task groups.

    python scripts/overlap.py
"""

import argparse
import random
from pathlib import Path

import numpy as np
from expertcache.data import Dataset

from eab.oracle import RouteMasks

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=str(ROOT / "dataset/router_results_sample100/benchmark.json"))
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--pairs", type=int, default=3000)
    p.add_argument("--groups", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=str(ROOT / "results/overlap-sample100.md"))
    a = p.parse_args()

    ds = Dataset(a.dataset)
    masks = RouteMasks(ds)
    layers = len(ds.spec.valid_layers)
    ids = [r.request_id for r in ds.spec.requests]
    task = {r.request_id: r.metadata.get("task_type", "unknown") for r in ds.spec.requests}
    tokens = min(r.token_count for r in ds.spec.requests)
    w = a.window
    starts = list(range(0, tokens - 2 * w + 1, w))
    rng = random.Random(a.seed)

    def win(rid, t):
        return np.bitwise_or.reduce(masks.get(rid)[t : t + w], axis=0)

    def size(m):
        return int(np.bitwise_count(m).sum())

    def cover(x, y):
        return size(x & y) / size(y)

    single = np.mean([size(win(i, t)) for i in ids for t in starts[:4]])
    intra = [cover(win(i, t), win(i, t + w)) for i in ids for t in rng.sample(starts, min(6, len(starts)))]
    same, cross = [], []
    for _ in range(a.pairs):
        x, y = rng.sample(ids, 2)
        t = rng.choice(starts)
        (same if task[x] == task[y] else cross).append(cover(win(x, t), win(y, t)))
    chance = single / layers / ds.spec.num_experts

    growth = []
    tasks = sorted(set(task.values()))
    for b in (2, 4, 8):
        rand, same_task = [], []
        for _ in range(a.groups):
            t = rng.choice(starts)
            rand.append(size(np.bitwise_or.reduce(np.stack([win(i, t) for i in rng.sample(ids, b)]), axis=0)))
            pool = [i for i in ids if task[i] == rng.choice(tasks)]
            if len(pool) >= b:
                grp = rng.sample(pool, b)
                same_task.append(size(np.bitwise_or.reduce(np.stack([win(i, t) for i in grp]), axis=0)))
        growth.append((b, np.mean(rand) / (b * single), np.mean(same_task) / (b * single)))

    lines = [
        f"# Expert overlap within and between requests: {ds.spec.model_id}", "",
        f"{len(ids)} requests; windows of {w} tokens; per routed layer ({layers} layers), "
        f"{ds.spec.num_experts} experts, top-{ds.spec.top_k}. A window uses {single / layers:.1f} distinct "
        f"experts per layer on average, so two unrelated windows would share {chance:.0%} by chance.", "",
        "| Coverage of a request's window by | share |",
        "|---|---:|",
        f"| its own previous window (intra-request reuse) | {np.mean(intra):.1%} |",
        f"| another request's window, same task | {np.mean(same):.1%} |",
        f"| another request's window, different task | {np.mean(cross):.1%} |",
        f"| chance (uniform routing) | {chance:.1%} |", "",
        "| Group of B requests | union / (B x one request), random group | same-task group |",
        "|---|---:|---:|",
    ]
    lines += [f"| B={b} | {r:.2f} | {s:.2f} |" for b, r, s in growth]
    lines += [
        "",
        "A request mostly reuses its own experts; other requests, even of the same task, share far less. "
        "Groups of requests use nearly as many experts whether they are chosen at random or by task, so "
        "regrouping has little to work with.", "",
    ]
    Path(a.output).write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
