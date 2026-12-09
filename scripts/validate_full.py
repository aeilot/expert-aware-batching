"""Validate candidate policies on the full ECB release (4,000 requests), overall and per task.

Workloads: the 3,900 requests outside sample100 (where policies were tuned), shuffled (seed 0),
and each task type alone (967-990 requests each).
Every ``--layer-stride``-th routed layer (default 4: 10 of 40); replacement is per layer, so this
changes cost, not the comparison. Policies come from sweep_candidates.CANDIDATES.

Results go one line per (workload, policy, K, batch) to results/full4k.jsonl, so an interrupted
run resumes. The Markdown report is rebuilt from that file.

    python scripts/validate_full.py
    python scripts/validate_full.py --labels lru lfu_u2 --report
"""

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_candidates import BYPASS, CANDIDATES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset/cascade_balanced_4k/router_results_uint8/benchmark.json"
WORKLOADS = ["all", "math", "chat", "agent", "coding_swe"]
DEFAULT = ["lru", "belady", "lfu_h8", "lfu_h16", "lfu_h32", "slru_p80"]


def sample_ids():
    """The 100 sample requests (where policies were tuned) are excluded: validation is held out."""
    sample = ROOT / "dataset/router_results_sample100/benchmark.json"
    return {r["request_id"] for r in json.loads(sample.read_text())["requests"]}


def job(args):
    wl, label, k, batch, stride = args
    from eab.fastsim import load_workload, run

    name, params = CANDIDATES[label]
    w = load_workload(str(DATASET), batch, offset=0, task=None if wl == "all" else wl, layer_stride=stride,
                      exclude=sample_ids())
    r = run(name, params, w, k)
    return {"workload": wl, "label": label, "k": k, "batch": batch, "requests": len(w.requests),
            "layer_stride": stride, **r}


def load(path):
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["workload"], r["label"], r["k"], r["batch"])] = r
    return done


def report(done, labels, slots, batches, out):
    lines = ["# Full release (3,900 held-out requests): candidate policies vs LRU", "",
             "ECB `cascade_balanced_4k` (DeepSeek-V4-Flash-w8a8-mtp; math, chat, agent, coding/SWE; 512 decode "
             "tokens each), without the 100 sample100 requests the policies were tuned on (held out). FIFO, all "
             "requests ready, every 4th routed layer. Cells: change "
             "in page-ins per token vs SGLang's LRU (in parentheses: share of the gap to Belady recovered). "
             "**Worst** is the worst cell over all workloads.", ""]
    cells = [(k, b) for k in slots for b in batches]
    worst = {l: -math.inf for l in labels}
    for wl in WORKLOADS:
        if not any(key[0] == wl for key in done):
            continue
        lines += [f"## {wl}", "", "| policy | " + " | ".join(f"K={k} b={b}" for k, b in cells) + " |",
                  "|---|" + "---:|" * len(cells)]
        for l in labels:
            row = []
            for k, b in cells:
                x, lru = done.get((wl, l, k, b)), done.get((wl, "lru", k, b))
                if not x or not lru:
                    row.append("…")
                    continue
                xv, lv = x["page_ins_per_token"], lru["page_ins_per_token"]
                if l == "lru":
                    row.append(f"{lv:.1f}")
                    continue
                rel = xv / lv - 1
                if l not in ("belady", "belady_bypass"):
                    worst[l] = max(worst[l], rel)
                bd = done.get((wl, "belady_bypass" if l in BYPASS else "belady", k, b))
                gap = lv - bd["page_ins_per_token"] if bd else 0
                closed = f" ({(lv - xv) / gap:.0%})" if gap > 0 and l not in ("belady", "belady_bypass") else ""
                row.append(f"{rel:+.1%}{closed}")
            lines.append(f"| {l} | " + " | ".join(row) + " |")
        lines.append("")
    lines += ["## Worst cell per policy (all workloads)", "", "| policy | worst vs LRU |", "|---|---:|"]
    lines += [f"| {l} | {worst[l]:+.1%} |" for l in labels if l not in ("lru", "belady", "belady_bypass")
              and worst[l] > -math.inf]
    lines.append("")
    out.write_text("\n".join(lines))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", nargs="+", default=DEFAULT)
    p.add_argument("--workloads", nargs="+", default=WORKLOADS)
    p.add_argument("--slots", type=int, nargs="+", default=[26, 64, 128])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--layer-stride", type=int, default=4)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()

    path = ROOT / "results/full4k.jsonl"
    done = load(path)
    todo = [(wl, l, k, b, a.layer_stride) for wl in a.workloads for b in a.batch_sizes for k in a.slots
            for l in a.labels if (wl, l, k, b) not in done]
    # big workloads first, so the slowest jobs do not end up last
    todo.sort(key=lambda t: (t[0] != "all", t[3]))
    if not a.report and todo:
        print(f"{len(done)} done, {len(todo)} to run", flush=True)
        with ProcessPoolExecutor(a.workers) as pool, path.open("a") as f:
            futs = [pool.submit(job, t) for t in todo]
            for i, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[(r["workload"], r["label"], r["k"], r["batch"])] = r
                print(f"[{i}/{len(todo)}] {r['workload']} {r['label']} K={r['k']} b={r['batch']}: "
                      f"{r['page_ins_per_token']:.2f}", flush=True)
    labels = list(dict.fromkeys(["lru"] + a.labels + [l for (_, l, _, _) in done]))
    print(report(done, labels, a.slots, a.batch_sizes, ROOT / "results/full4k.md"))


if __name__ == "__main__":
    main()
