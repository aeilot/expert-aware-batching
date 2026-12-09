"""Candidate replacement policies for paged_experts_decide, against LRU and the Belady bounds.

Uses the fast replay (src/eab/fastsim.py; matches ECB exactly on LRU and Belady). Same split as
sweep_policies.py: shuffled seed 0, the 80 requests after the first 20, FIFO, all ready.

Results are appended one line per (policy, K, batch) to results/candidates-<tag>.jsonl, so an
interrupted sweep resumes where it stopped. The Markdown table is rebuilt from that file.

    python scripts/sweep_candidates.py              # run what is missing, then write the table
    python scripts/sweep_candidates.py --report     # only rebuild the table
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INF = math.inf

# label -> (fastsim policy name, params)
CANDIDATES = {
    "lru": ("lru", {}),
    "belady": ("belady", {}),
    "belady_bypass": ("belady_bypass", {}),
    "lru_scored": ("scored", {"kind": "lru"}),
    **{f"lfu_h{h}": ("scored", {"kind": "lfu", "half_life": h}) for h in (4, 8, 16, 32, 64, 128, 256)},
    "lfu": ("scored", {"kind": "lfu", "half_life": INF}),
    "lru_cold": ("scored", {"kind": "lru", "admit": "cold"}),
    "slru_p50": ("scored", {"kind": "slru", "protected": 0.5}),
    "slru_p80": ("scored", {"kind": "slru", "protected": 0.8}),
    **{f"lru_2nd_w{w}": ("scored", {"kind": "lru", "admit": "second", "window": w}) for w in (16, 64, 256)},
    "lru_2nd": ("scored", {"kind": "lru", "admit": "second", "window": INF}),
    "lfu_h32_2nd_w64": ("scored", {"kind": "lfu", "half_life": 32, "admit": "second", "window": 64}),
    "lfu_h128_2nd_w256": ("scored", {"kind": "lfu", "half_life": 128, "admit": "second", "window": 256}),
    # adaptive decay: half-life in units of K distinct uses (u) or K page-ins (m)
    **{f"lfu_u{a}": ("scored", {"kind": "lfu", "half_life": a, "clock": "usage"}) for a in (0.5, 1, 2, 3, 4, 6, 8)},
    **{f"lfu_m{a}": ("scored", {"kind": "lfu", "half_life": a, "clock": "miss"}) for a in (0.25, 0.5, 1, 2, 4, 8)},
}
BYPASS = {l for l, (_, p) in CANDIDATES.items() if p.get("admit") == "second"} | {"belady_bypass"}


def job(args):
    label, k, batch, dataset, max_tokens = args
    from eab.fastsim import load_workload, run

    name, params = CANDIDATES[label]
    w = load_workload(dataset, batch, max_tokens=max_tokens)
    r = run(name, params, w, k)
    return {"label": label, "k": k, "batch": batch, **r}


def load(path):
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["label"], r["k"], r["batch"])] = r
    return done


def report(done, slots, batches, labels, out):
    def v(l, k, b):
        r = done.get((l, k, b))
        return r["page_ins_per_token"] if r else None

    lines = ["# Candidate replacement policies for Paged Experts", "",
             "80 held-out requests x 512 decode tokens, FIFO, all ready (fast replay; identical to ECB on LRU "
             "and Belady). Every policy keeps K slots per layer. Cells: page-ins per output token change vs "
             "SGLang's LRU, then the share of the gap to the matching Belady bound it recovers (no-bypass "
             "policies vs `belady`, bypass policies vs `belady_bypass`). **Worst** is the policy's worst cell "
             "vs LRU: the bar is to never be worse than LRU.", ""]
    cells = [(k, b) for k in slots for b in batches]
    head = "| policy | " + " | ".join(f"K={k} b={b}" for k, b in cells) + " | worst |"
    lines += [head, "|---|" + "---:|" * (len(cells) + 1)]
    for l in labels:
        row, worst = [], -INF
        for k, b in cells:
            x, lru = v(l, k, b), v("lru", k, b)
            if x is None or lru is None:
                row.append("…")
                continue
            rel = x / lru - 1
            worst = max(worst, rel)
            bound = v("belady_bypass" if l in BYPASS else "belady", k, b)
            gap = lru - bound if bound is not None else 0
            closed = f" ({(lru - x) / gap:.0%})" if gap > 0 and l not in ("belady", "belady_bypass", "lru") else ""
            row.append(f"{x:.1f}" if l == "lru" else f"{rel:+.1%}{closed}")
        lines.append(f"| {l} | " + " | ".join(row) + f" | {'-' if l == 'lru' or worst == -INF else f'{worst:+.1%}'} |")
    lines += ["", "- lru: SGLang today (device and host paths); its row gives page-ins per token.",
              "- lfu_hH: decayed frequency with a half-life of H steps (lfu: no decay); lru_scored: LRU as a slot "
              "priority, a tie-breaking check against lru.",
              "- lru_cold: new experts enter at the lowest priority (kept only if reused). slru_pP: segmented LRU "
              "with P% protected.",
              "- lfu_uA / lfu_mA: decayed LFU whose clock advances by the step's distinct experts / K (u) or "
              "page-ins / K (m); A is the half-life in those units.",
              "- *_2nd_wW: bypass an expert's first miss within W steps, admit it on the second. Bypassed experts "
              "still count as page-ins.", ""]
    out.write_text("\n".join(lines))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=str(ROOT / "dataset/router_results_sample100/benchmark.json"))
    p.add_argument("--slots", type=int, nargs="+", default=[26, 64, 128])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--labels", nargs="+", default=list(CANDIDATES))
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--tag", default="sample100")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()

    path = ROOT / f"results/candidates-{a.tag}.jsonl"
    done = load(path)
    todo = [(l, k, b, a.dataset, a.max_tokens) for b in a.batch_sizes for k in a.slots for l in a.labels
            if (l, k, b) not in done]
    if not a.report and todo:
        print(f"{len(done)} done, {len(todo)} to run", flush=True)
        with ProcessPoolExecutor(a.workers) as pool, path.open("a") as f:
            futs = [pool.submit(job, t) for t in todo]
            for i, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[(r["label"], r["k"], r["batch"])] = r
                print(f"[{i}/{len(todo)}] {r['label']} K={r['k']} b={r['batch']}: {r['page_ins_per_token']:.2f}",
                      flush=True)
    print(report(done, a.slots, a.batch_sizes, a.labels, ROOT / f"results/candidates-{a.tag}.md"))


if __name__ == "__main__":
    main()
