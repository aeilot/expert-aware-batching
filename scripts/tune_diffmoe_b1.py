"""Stage 1 of tune_diffmoe.py (tuning on the 20 profile requests) for batch 1 only.

Same grid (162 settings) and cache file (runs/tune-diffmoe-sample100.jsonl), so tune_diffmoe.py can
resume from it. Writes results/diffmoe-tuning-b1-sample100.md.

    cd scripts && ../.venv/bin/python tune_diffmoe_b1.py [workers]
"""
import itertools, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from tune_diffmoe import DEC_IN, THRESHOLD, MAX_P, HPC_FRAC, PAPER, label, params, run_all
from sweep_policies import hot_profile


def main():
    ds = str(ROOT / "dataset/router_results_sample100/benchmark.json")
    hot, profile_ids = hot_profile(ds, 0, 20)
    grid = [dict(zip(["hpc_frac", "dec_in", "threshold", "max_p"], v)) for v in itertools.product(HPC_FRAC, DEC_IN, THRESHOLD, MAX_P)]
    print(len(grid), "settings", flush=True)
    tune = dict(dataset=ds, seed=0, hot=hot, profile_ids=profile_ids, max_tokens=None, output=str(ROOT / "runs/tune"),
                offset=0, max_requests=20, n_eval=20, held_out=False)
    cells = [(k, 1) for k in (26, 64, 128)]
    jobs = [dict(tune, k=k, batch=b, policy="lru") for k, b in cells]
    jobs += [dict(tune, k=k, batch=b, policy="diffmoe", label=label(s), params=params(s, k)) for s in grid for k, b in cells]
    t = run_all(jobs, ROOT / "runs/tune-diffmoe-sample100.jsonl", int(sys.argv[1]) if len(sys.argv) > 1 else 6)
    lines = ["# Re-tuned Diff-MoE, batch 1 (tuning requests)", "",
             "The 20 tuning/profile requests (shuffled seed 0), batch 1, 512 decode tokens, inside K slots per layer. "
             f"{len(grid)} settings per K: pinned share in {{0, K/6, K/3}}, idle decrement in {DEC_IN} (other "
             f"experts decay at half that), threshold in {THRESHOLD}, max score in {MAX_P}.", "",
             "| K (K/E) | LRU page-ins/token | best setting | best vs LRU | paper setting vs LRU | best pinned | best unpinned |",
             "|---|---:|---|---:|---:|---:|---:|"]
    for k, b in cells:
        lru = t[(k, b, "lru")]["page_ins_per_token"]
        rs = sorted(((t[(k, b, label(s))]["page_ins_per_token"] / lru - 1, s) for s in grid), key=lambda x: x[0])
        paper = t[(k, b, label(PAPER))]["page_ins_per_token"] / lru - 1
        best, s = rs[0]
        pin_best = min(r for r, x in rs if x["hpc_frac"]); nopin_best = min(r for r, x in rs if not x["hpc_frac"])
        pin = f"K/{s['hpc_frac']}" if s["hpc_frac"] else "0"
        lines.append(f"| {k} ({k / 256:.0%}) | {lru:.2f} | pin {pin}, "
                     f"dec {s['dec_in']}, thr {s['threshold']:g}, max {s['max_p']:g} | {best:+.1%} | {paper:+.1%} | "
                     f"{pin_best:+.1%} | {nopin_best:+.1%} |")
        print(f"K={k}: lru {lru:.2f} | best {best:+.1%} {s} | paper {paper:+.1%} | best with pinning {pin_best:+.1%}, without {nopin_best:+.1%}")
    lines += ["", "Tuning-set numbers (not held out). Page-ins per output token over all routed layers.", ""]
    (ROOT / "results/diffmoe-tuning-b1-sample100.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
