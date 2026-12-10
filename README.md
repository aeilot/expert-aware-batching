# expert-aware-batching

English | [简体中文](README.zh-CN.md)

**How many expert copies could smarter decode batching save in SGLang Paged Experts? Little.
The cache's replacement policy matters more.**

[SGLang Paged Experts](https://docs.sglang.io/docs/advanced_features/paged_experts) keeps only K
of each MoE layer's experts on the GPU and copies the rest from host memory on demand. When
concurrent decode requests are batched together, their experts add up, the K slots thrash, and
host-to-device copies stall decode.
[sglang#55997](https://github.com/sgl-project/sglang/issues/55997) proposes grouping requests
that use similar experts into the same batch.

This repository is the RFC's **M0: an offline trace replay**. Before anyone changes SGLang's
scheduler, it measures how many expert copies different batching policies would save, using
real routing traces and a faithful model of Paged Experts' cache. It then asks the same
question of the cache's replacement policy.

## Summary

All numbers count expert page-ins (host-to-device copies) per output token, against SGLang's
LRU. The data is DeepSeek-V4-Flash routing traces from
[ExpertCacheBenchmark](https://github.com/pachi-33/ExpertCacheBenchmark). K/E is the share of a
layer's 256 experts kept on the GPU.

1. **Batching is expensive for the cache.** With 4 concurrent requests, page-ins per token rise
   by 40–88% over one request at a time; with 16, by 53–161% (K/E 10–50%).
   [→](#detailed-results)
2. **Expert-aware batching recovers little, even with perfect foresight.**
   - A scheduling Oracle that sees every request's future routes saves only 3–12% when it
     chooses among the next few waiting requests.
   - It saves at most 23–28% when it may pick any waiting request. Then some requests are
     passed over by 75–90 others.
   - With requests arriving over time and the system below full utilization, it saves at
     most 4%.
   - Splitting the running batch (sub-batching) saves 4–14% at best, and doubles each
     request's time per token.
3. **Why: locality lives inside requests.** A request reuses about half of its own recent
   experts, but another request covers only 24% of them. Grouping requests by task does not
   shrink their expert union. [→](results/overlap-sample100.md)
4. **The replacement policy has far more room.** Under the same constraints (K slots per
   layer, no bypass) and with up to 8 concurrent requests, clairvoyant Belady replacement
   saves 36–59% at K/E 25–50%. The best batching Oracle saves 14–28%.
   [→](results/cache-belady-sample100.md)
5. **Published policies do not capture it here.** Diff-MoE (SC '25) is much worse than LRU
   with its paper's parameters. Re-tuned, it only matches LRU. Pinning hot experts hurts at
   every K. [→](results/policies-sample100.md), [→](results/diffmoe-tuning-b1-sample100.md)
6. **A small, safe change does help: decayed LFU with a 16-step half-life.** It keeps one
   priority per slot, so it fits the existing `paged_experts_decide` kernel and its step
   counter. Held-out validation used 3,900 requests, all together and per task (math, chat,
   agent, coding), over K/E 10/25/50% and batch 1/4/16: 45 cells in all. It is **never
   worse than LRU**, saves **5.0% on average** (5.2–6.4% per task), and saves up to 16% at
   K/E 50% and batch 16. [→](results/full4k.md)

**What to avoid.** Half-lives of 64 steps or more, and plain LFU, keep stale experts. They are
much worse than LRU at large K, by up to +163% on the sample. "Admit on the second miss" and
cold insertion are not safe either. [→](results/candidates-sample100.md)

**What is still open.**
- Belady saves about 37% on average, so decayed LFU recovers only about a seventh of the gap.
- The largest remaining room is bypass (using an expert for one step without giving it a slot)
  at large batch and small K: Belady with bypass saves 12–33% at batch 16, K/E 10–25%. No
  deployable rule tried so far captures it. [→](results/gap-breakdown-sample100.md)

**Limits.** One model; decode only, with replies capped at 512 tokens; FIFO with all requests
ready (arrival tests used synthetic arrivals); page-in counts rather than measured throughput or
TPOT. The traces come from a single source; see [Data](#data) for where they come from and what
they lack.

## How it works

A token's routing depends only on that token, not on which other requests share its batch. So
routes recorded once can be regrouped into any batch composition offline:

```
recorded routes ──▶ scheduler ──▶ Paged Experts cache model ──▶ expert copies per token
(per request,       (FIFO, expert-aware,   (K slots per layer,          (count and bytes)
 token, layer)       Oracle, ...)            SGLang's LRU rules)
```

It runs on CPU in minutes, with no GPU and no model. It is built on
[ExpertCacheBenchmark](https://github.com/pachi-33/ExpertCacheBenchmark) (ECB), a trace-replay
harness used here as a pinned dependency. This repository adds the pieces specific to Paged
Experts and batching as ECB plugins.

## Concepts

**Page-ins per output token.** One page-in is one expert copied from host memory to a GPU slot.
The metric adds up every page-in of a replay over all routed layers, and divides by the number of
tokens generated. Multiplied by the size of one expert (13.4 MB in MXFP4), it gives bytes per
token. It is per token, not per step: a step that decodes 16 requests produces 16 tokens.

**Fixed concurrency vs. arrivals.**
- **Fixed concurrency:** every request is queued at the start, and exactly N decode together.
  When one finishes, the next in line takes its place.
- **Arrivals:** requests come over time, either one by one (Poisson) or four at once (bursts,
  like a subagent fan-out).
  - **Offered load** is the number of requests that would be active on average without a limit.
    Load 16 means one request every 32 steps, each lasting 512 steps.
  - When load equals the batch limit, random clusters of arrivals still make requests queue.

**Oracle.** A scheduler that reads every request's future routes from the trace and uses them to
choose. A real scheduler cannot know the future, so whatever the Oracle saves is an upper bound
on what any batching policy could save.

**Admission vs. sub-batching.**
- **Admission:** a fixed number of requests decode every step. When one finishes, the scheduler
  chooses which waiting request takes its place. It costs no speed, because every admitted
  request still decodes every step.
- **Sub-batching:** more requests hold KV than decode per step. Each step, the scheduler chooses
  which half runs, and the other half waits. Each request therefore gets a token only every
  ~2 steps.

**Window.** How far down the waiting queue admission may choose from. With a window of 1 it is
FIFO. The larger the window, the more it can save, and the more often old requests are passed
over.

**Waves.** If one step needs more distinct experts than the K slots hold, Paged Experts runs it
in several waves of at most K experts. Later waves evict experts of earlier ones. Once most steps
need several waves, nearly every expert is copied again every step: the slots thrash.

**Replacement policies.** When a missing expert needs a slot and all K are full, the policy
chooses which resident expert to evict. Every candidate below keeps one number per slot and
evicts the slot with the lowest number among those the step does not use. This is what
`paged_experts_decide` already does with LRU, so the kernel change stays small.

- **LRU** (SGLang today): evict the expert that was used least recently. It ignores how often an
  expert is used. An expert used a hundred times can be pushed out by one used once, if it
  happened to be idle for a few steps.
- **LFU:** evict the expert used the fewest times. Counts only grow, so an expert that was popular
  early keeps its slot long after requests stop using it.
- **Decayed LFU:** like LFU, but counts halve every *half-life* steps. Frequently and recently used
  experts stay; experts that were popular and then went idle fade out; one-off experts leave
  quickly. Too short a half-life behaves like LRU, and too long behaves like LFU. 8–16 steps
  works best here.
  - It needs no per-step decay pass. Each slot stores log2(count) + step / half-life, and
    comparing these values gives the same order as comparing the decayed counts.
- **SLRU (segmented LRU):** new experts enter a probation segment. An expert used again there
  moves to a protected segment (80% of the slots here). Victims come from probation first.
  Experts used only once never reach the protected segment.
- **LIP (cold insertion):** a new expert enters at the lowest priority. It is evicted next unless it
  is used again first. This protects residents from one-off experts, but evicts experts that
  would have been reused a few steps later.
- **Bypass, and "admit on the second miss":** a bypassed expert is copied for one step and then
  dropped, so it takes no slot and evicts nobody. The bytes still cross PCIe. "Admit on the
  second miss" bypasses an expert's first miss and admits it only if it misses again within a
  window. When the expert was not one-off, that costs an extra copy.
- **Belady:** evict the expert whose next use is farthest in the future. It needs the future, so
  it is only a bound. With bypass, it also skips caching an expert whose next use is later than
  every resident's.

## Quick start

Requires Python 3.11 or later.

```bash
python -m venv .venv
.venv/bin/pip install -e . huggingface_hub

# 100-request sample of the ECB traces (14 MB)
.venv/bin/hf download pachi33/ExpertCacheBenchmark --repo-type dataset \
  --revision e57d183b4bf9f0b6bc083c7cf804843b4a7d60a0 \
  --include "router_results_sample100/**" --local-dir dataset

.venv/bin/python -m unittest discover -s tests       # 40 tests
.venv/bin/python scripts/sweep_fifo.py closed        # FIFO baseline, fixed concurrency 1/2/4/8/16
.venv/bin/python scripts/sweep_candidates.py         # replacement candidates (fast replay, resumable)
```

Results are written to `results/`. The held-out validation (`scripts/validate_full.py`) also needs
the full release: the same `hf download` with
`--include "cascade_balanced_4k/router_results_uint8/benchmark.json" --include "cascade_balanced_4k/router_results_uint8/routes/*"`
(about 0.5 GB).

## Status

| Step | |
|---|---|
| Paged Experts cache model, matching SGLang's GPU and host decision paths | ✅ |
| Request arrivals: all at once, Poisson, bursts (subagent fan-out) | ✅ |
| Bytes per expert copy (DeepSeek-V4-Flash: MXFP4, INT8, FP8, BF16) | ✅ |
| FIFO baselines: how much does mixing requests cost? | ✅ |
| Scheduling Oracles: admission and sub-batching, with horizon, time slicing and exhaustive search | ✅ |
| Cache-side reference: Belady replacement under Paged Experts' constraints | ✅ |
| Deployable replacement: pinned hot experts and Diff-MoE inside K slots, Belady with bypass | ✅ |
| Fast replay (`src/eab/fastsim.py`, identical to ECB) and kernel-friendly candidate policies | ✅ |
| Where the Belady gap comes from, by batch size | ✅ |
| Adaptive decay clocks; held-out validation on the full 4K release, per task | ✅ |
| Open (arrival-driven) admission over seeds and utilizations, on the full release | ✅ |
| A bypass rule that captures Belady's large-batch gains | ⏳ |
| Prototype decayed LFU in SGLang Paged Experts (host path, then `paged_experts_decide`) | ⏳ |
| Deployable expert-aware schedulers | dropped: the Oracles bound them too low (summary, point 2) |

## Detailed results

In the order the work was done, from batching to replacement.

FIFO baselines on the 100-request sample. Full tables:
[closed](results/fifo-closed-sample100.md) and [open](results/fifo-open-sample100.md).

**Mixing concurrent requests is expensive.** At fixed concurrency (all requests ready, FIFO),
expert page-ins per output token grow as follows, relative to one request at a time:

| K / E | 2 requests | 4 requests | 8 requests | 16 requests |
|---|---:|---:|---:|---:|
| 10% (K=26) | +21% | +40% | +62% | +53% |
| 25% (K=64) | +33% | +64% | +88% | +104% |
| 50% (K=128) | +37% | +88% | +133% | +161% |

At K=25% and 16 requests, this is 1.16 GiB of MXFP4 expert copies per output token (570 MiB for
a single request). At K=10%, going from 8 to 16 requests lowers the cost slightly: almost every
step then needs several waves and reloads most experts anyway, so more requests share each copy.

**There is room to choose.** With Poisson or burst arrivals at an offered load of 16 and at most
16 requests decoding, 35–49% of decode steps have more requests ready than can run. Those are
the steps where a batching policy can choose which requests to run.

The gap to a single request is not all recoverable: running one request at a time costs
throughput.

**Clairvoyant Oracles recover little of it.** The Oracles below see every request's future
routes, so a deployable scheduler can only do worse. Full tables:
[admission](results/oracle-admission-sample100.md),
[sub-batching](results/oracle-subbatch-sample100.md),
[stronger sub-batching Oracles](results/oracle-strong-sample100.md).

The table gives page-ins per token relative to what SGLang does today. Admission is compared
with FIFO admission. Sub-batching is compared with decoding the whole pool every step.

| K / E | Admission Oracle (batch 4 / 8) | Best sub-batching Oracle (8→4 / 16→8) |
|---|---:|---:|
| 10% | −3% / −3% | −14% / +3% |
| 25% | −6% / −6% | −9% / −9% |
| 50% | −10% / −11% | −4% / −6% |

- **Admission** costs no latency: every admitted request decodes every step. The Oracle only
  reorders the next `batch` waiting requests, using their next 128 tokens.
- **Sub-batching** decodes half the pool per step. Each request therefore gets a token every
  ~2 steps instead of every step. The best variants also hold a group for 16 steps, which
  stalls requests for up to 33 steps. Decoding a smaller group in round robin costs more than
  decoding the whole pool. Exhaustive group search matches greedy. Scoring by future tokens
  helps at K=50% but not at K=10%. At K=10–25%, most of the time-slicing gain also appears
  without any expert awareness (round robin with the same hold).

**Wider admission windows help, at a fairness cost.** Full tables:
[window](results/admission-window-sample100.md) and [open](results/admission-open-sample100.md).
With all requests ready at the start, the table shows the admission Oracle against FIFO as it
may look further down the queue:

| K / E | window = batch | 16 | 32 | all waiting |
|---|---:|---:|---:|---:|
| 10% (batch 4 / 8) | −3% / −4% | −6% / −6% | −8% / −8% | −10% / −11% |
| 25% (batch 4 / 8) | −5% / −6% | −9% / −9% | −12% / −12% | −14% / −16% |
| 50% (batch 4 / 8) | −9% / −12% | −15% / −18% | −22% / −22% | −23% / −28% |

Only at K=50%, and only with windows of 32 or more, does the Oracle reach the RFC's 20–30%
target. Even then it reorders almost every admission, and some requests are passed by 75–90
others.

**With arrivals, admission saves almost nothing unless the system is overloaded.** These runs
replay requests arriving over time, Poisson or in bursts of 4, with at most 16 decoding. They
use the 3,900 held-out requests of the full release (every 4th layer) and 3 seeds, on the fast
step-by-step replay (`src/eab/fastsched.py`), which matches the ECB runs exactly. See
[open, full data](results/open-full3900.md) (`scripts/sweep_open.py`). Utilization is offered
load ÷ 16:

| utilization | steps with requests waiting (Poisson / bursts) | Oracle, window 32, vs FIFO | queue wait p95, FIFO → Oracle (Poisson / bursts) |
|---|---:|---:|---:|
| 75% | 12% / 32% | −0.0% to −1.6% | 102 → 86 / 538 → 630 steps |
| 87.5% | 38% / 57% | −0.3% to −4.1% | 264 → 300 / 1010 → 1385 steps |
| 100% | 89–91% | −3.0% to −10.3% | 1236 → 2200 / 3627 → 4240 steps |

Seeds agree to within about a point here. Below full utilization, even a clairvoyant admission
policy saves at most 4% (0.0–0.8% with Poisson arrivals). At 100% the queue keeps growing with
the number of requests, so that row depends on how many requests are replayed.

**The earlier single-seed result was noisy.** The first open runs used 100 requests and one
seed. They reported 0–1% savings at load 16 with at most 16 decoding. Rerun over 10 seeds
([open, sample](results/open-sample100-seeds.md)):
- The share of steps with requests waiting ranges from 4% to 78% between seeds.
- The Oracle saves 0.4–3.8% on average (up to 12% on queue-heavy seeds). Its p95 queue wait is
  about 1.5× FIFO's.
- With at most 8 decoding (overloaded), the results are stable: 3–9% with a window of 8 and
  6–17% with a window of 32, as first reported.

**Why regrouping has little to work with.** A request reuses about half of its own recent
experts, but another request's window covers only 24% of them (31% for the same task, 16% by
chance). Four requests chosen by task use as many experts as four chosen at random (0.73 vs
0.72 of four separate requests). Most of the overlap is likely the hot experts that every
request uses, which no grouping can exploit (inferred, not measured directly). See [overlap](results/overlap-sample100.md)
(`scripts/overlap.py`).

**The cache side has more room than scheduling.** Under the same FIFO schedule and the same
Paged Experts constraints (K slots per layer, waves, no bypass), the table below compares
clairvoyant replacement (Belady) with LRU. Like the scheduling Oracles, Belady sees the future.
See [cache](results/cache-belady-sample100.md).

| K / E | batch 1 | 4 | 8 | 16 | best scheduling Oracle (batch 4 / 8) |
|---|---:|---:|---:|---:|---:|
| 10% | −40% | −14% | −16% | −6% | −10% / −11% |
| 25% | −51% | −46% | −36% | −13% | −14% / −16% |
| 50% | −57% | −59% | −57% | −49% | −23% / −28% |

At K=25–50%, better victim choice saves 2–3× more than the best admission Oracle, with no
fairness cost. At K=10% the two are comparable, and with 16 requests the slots thrash and
neither helps much. A deployable policy will capture only
part of the Belady gap; frequency-based or router-predicted replacement is the next thing to
measure.

**Deployable replacement does not close the gap yet.** Diff-MoE (SC '25) is the closest
published policy for batched inference: it pins hot experts, ranks the rest by a priority
score, and bypasses cold experts. We ran it with the paper's parameters inside the same K slots
per layer, on 80 requests, using 20 held-out requests to profile hot experts. See
[policies](results/policies-sample100.md).

| K / E | batch | pin hot + LRU | Diff-MoE | Belady (no bypass / bypass) |
|---|---:|---:|---:|---:|
| 10% | 1 / 4 / 16 | +8% / +6% / −3% | +7% / −0% / −6% | −40% / −14% / −6% · −42% / −32% / −13% |
| 25% | 1 / 4 / 16 | +13% / +4% / +1% | +68% / +0% / −4% | −51% / −46% / −12% · −51% / −49% / −33% |
| 50% | 1 / 4 / 16 | +11% / +5% / +0% | +196% / +53% / −7% | −57% / −59% / −49% · −57% / −60% / −53% |

Diff-MoE helps only at batch 16, by 4–7%, and is much worse than LRU at batch 1. Two
plausible reasons:

- Its score keeps an idle expert hot for only 1–3 steps. LRU over K = 64–128 slots keeps
  experts far longer.
- DeepSeek-V4-Flash's hot experts are far less concentrated than Switch's. The top 6 of 256
  experts take 13% of activations here, against 33–83% for the top 6 of 128 in Switch (as
  reported by Diff-MoE). Pinning them therefore helps little.

Diff-MoE's parameters were tuned for its own setting, so a re-tuned version may do better. The
gap between LRU and Belady remains open.

**Where the Belady gap comes from.** Every page-in is classified by how the expert was last
used. See [gap breakdown](results/gap-breakdown-sample100.md) (`scripts/gap_breakdown_batched.py`).
Belady's savings are always reuse just beyond what LRU can hold, and that horizon shrinks as the
batch grows:

| batch | K=10% | K=25% | K=50% |
|---|---|---|---|
| 1 | same request, 5–16 steps later (76%) | 17–64 steps later (79%) | >64 steps later (56%), other requests (43%) |
| 4 | same request, 1–4 steps later (65%), other requests (34%) | 5–16 steps later (53%), other requests (46%) | other requests (52%), 17–64 steps later (40%) |
| 16 | same request, 1–4 steps later (58%), other requests (42%) | 1–4 steps later (62%), other requests (38%) | other requests (71%) |

Bypass adds the most where the batch is large and K small. At batch 4 and K=10%, Belady saves
13% without bypass and 32% with it.

**Candidate policies for `paged_experts_decide`.** Each keeps one priority value per slot, so it
fits the kernel, and a missing expert takes the lowest-priority slot the step does not use. See
[candidates](results/candidates-sample100.md) (`scripts/sweep_candidates.py`, on the fast replay).
The bar is to be no worse than LRU in any of the nine (K, batch) cells:

| policy | change vs LRU across the 9 cells | mean | worst cell |
|---|---|---:|---:|
| decayed LFU, half-life 16 steps | −0.2% to −11.2% | −5.2% | −0.2% |
| decayed LFU, half-life 8 steps | −0.2% to −12.0% | −4.7% | −0.2% |
| SLRU, 80% protected | −0.2% to −6.2% | −3.6% | −0.2% |
| decayed LFU, half-life ≥ 64 steps; plain LFU | | | up to +163% |
| new experts enter cold (LIP) | | | up to +53% |
| bypass the first miss, admit the second (window 16–256) | | | up to +41% |

Short half-lives (8–16 steps) and SLRU are never worse than LRU. They save up to 12% and
recover up to about a quarter of the gap to Belady. Long half-lives keep stale experts and are
much worse at large K.

"Admit on the second miss" only helps at batch 16 with small K (−2.5%), and hurts elsewhere.
Bypass is clearly worth something at batch 16 with K=10–25%: Belady saves 12–33% with bypass,
against 6–12% without. This filter does not capture that.

At batch 16 with K=10–25%, most steps run in several waves and every policy lands within a few
percent. There, the LRU variant that differs only in tie-breaking already moves the result by
2% at K=25%. The deployable policies remain far from Belady.

**Held-out validation on the full release.** The candidates were chosen on sample100. They were
then validated on the other 3,900 requests of ECB's full release: all of them together, and each
task type on its own. That gives 45 cells: 5 workloads × 3 K × 3 batch sizes. Every 4th routed
layer is used. See [full4k](results/full4k.md) (`scripts/validate_full.py`).

| policy | mean change vs LRU (all / math / chat / agent / coding) | worst of 45 cells |
|---|---|---:|
| decayed LFU, half-life 16 steps | −5.0% / −6.4% / −5.2% / −5.4% / −6.1% | −0.1% |
| decayed LFU, usage clock (half-life 2 K-uses) | −4.9% / −5.8% / −5.1% / −5.3% / −5.8% | −0.1% |
| decayed LFU, half-life 8 steps | −4.5% / −5.3% / −4.7% / −5.0% / −5.0% | −0.1% |
| SLRU, 80% protected | −3.7% / −3.8% / −3.8% / −3.9% / −3.9% | −0.1% |
| decayed LFU, half-life 32 steps | −3.1% / −5.6% / −3.0% / −3.0% / −5.5% | −0.1% |

All five are never worse than LRU, in any task, K or batch. The sample's results carry over:
the 16-step half-life averages −5.2% on the sample and −5.0% held out. Savings reach about 16%
at K=50% and batch 16 (math, coding).

A fixed 16-step half-life is the simplest choice. It needs only the step counter the kernel
already has. The usage clock is no better on this data. Belady still saves about 37% on
average, so these policies recover about a seventh of the gap.

The data has the limitations listed under [Limitations](#limitations): decode only, one model,
and FIFO with all requests ready.

## Related work

A fuller review, with numbers and what each paper does not cover, is in
[`docs/related-work.md`](docs/related-work.md).

**Papers.**
- **Diff-MoE** (SC '25): batched MoE offloading with pinned hot experts, a priority-scored cache
  and bypass for cold experts. It shows that batching raises misses (our finding 1). In our
  replay, inside Paged Experts' slots, it does not beat LRU.
- **Expert eviction for MoE offloading** (arXiv 2611.15842): farthest-next-use eviction copies
  2.1× fewer experts than LRU at batch 1, without changing routing. Batching is left as future
  work; our batched Belady results extend it.
- **Kernel-managed expert tiering** (arXiv 2608.12103): compares LRU, LFU and Belady on
  trillion-parameter router traces. Merging four request streams dedups only 1.08×.
- **CECAR** (arXiv 2611.20119) and **local routing consistency** (Liang et al., ICLR 2026):
  single-request locality and cache-aware routing.
- **ExpertFlow** (arXiv 2410.17954), **ELDR** (arXiv 2607.00466) and **Bevy**
  (arXiv 2611.04794): batching or routing requests by expert locality. They are the closest
  prior work to the RFC's batching idea.

None of these evaluates a clairvoyant bound on expert-aware batching or admission, and none
compares that bound with replacement headroom (our findings 2–4).

**Engineering context.**
- **SGLang:** Paged Experts ([#42557](https://github.com/sgl-project/sglang/pull/42557)) uses
  LRU only, hard-coded in `residency.py` and `paged_experts_decide`. An earlier PR with an
  LRU/LFU switch ([#29971](https://github.com/sgl-project/sglang/pull/29971)) was closed without
  merging.
- **The XPU Paged Experts RFC** ([#46520](https://github.com/sgl-project/sglang/issues/46520)):
  - The Paged Experts author reports that decayed LFU (half-life ~8–64 tokens) cuts page-ins by
    4–7% on Qwen3-Next and 8–16% on DeepSeek-V4.1-Flash at low residency, and that long
    half-lives hurt mixed workloads.
  - The RFC plans a device-neutral LFRU behind a switch, with half-life sensitivity as a
    priority experiment.
  - It also plans "read in place on first touch, page in on second touch".
  - Our results bear directly on both plans: decayed LFU with 8–16 steps is never worse than
    LRU, and second-miss admission is not safe.
- **vLLM:** an open PR ([vllm#37190](https://github.com/vllm-project/vllm/pull/37190)) adds
  expert CPU offloading with an LFRU GPU cache.

## What is modeled

### Paged Experts cache (`src/eab/policies/paged_lru.py`)

The model follows SGLang at commit `3b46a0c`. Every layer has K slots, starting with experts
0..K-1. SGLang chooses one of two decision paths for each step, and the model does the same:

| Path | When | Rule |
|---|---|---|
| GPU kernel (`paged_experts_decide`) | CUDA graphs on (default) and `tokens × top_k ≤ K` | Missing experts are handled in routed order. Each takes the slot with the oldest last-use step that this step does not use; the lowest slot wins ties. |
| Host (`EagerExecutor`) | Larger steps, or graphs off | The step's experts are split into waves of at most K (resident experts first), and each wave runs LRU. A step with more than K experts evicts its own earlier waves. |

Every missing expert is copied into a slot. Paged Experts has no bypass, so each copy counts as
one host-to-device transfer. The tests check the model against SGLang's own LRU code and check
that ECB's accounting matches an independent replay.

Not modeled: pre-copy, the disk tier, timing, and the copy-compute overlap. The replay counts
copies; it does not measure throughput.

### Arrivals (`src/eab/arrivals.py`)

A FIFO continuous-batching scheduler admits requests as they arrive, up to a batch limit. Time
is measured in decode steps: each step generates one token for every active request.

### Bytes (`src/eab/expert_bytes.py`)

A DeepSeek-V4-Flash routed expert is 3 × 4096 × 2048 parameters:

- **MXFP4**, the official expert format: 13.4 MB per expert. This matches the 137 GiB expert
  total in SGLang's docs.
- **INT8**, the traced W8A8 checkpoint: 24.1 MB per expert.

## Data

### Where the traces come from

None of the traces were recorded by us. They come from the Hugging Face dataset
[`pachi33/ExpertCacheBenchmark`](https://huggingface.co/datasets/pachi33/ExpertCacheBenchmark),
pinned at revision `e57d183`. It is the companion data of ECB, published by pachi-33, the
author of RFC #55997.

**Recording.**
- **Model:** `DeepSeek-V4-Flash-w8a8-mtp`, a W8A8 quantization of DeepSeek-V4-Flash with an MTP
  draft layer.
- **How the routes were dumped:** the conversion metadata names the source dump directory
  `sglang_exprt_dump`, and the prompts were rendered with SGLang's DeepSeek-V4 encoder
  (`sglang.srt.entrypoints.openai.encoding_dsv4.encode_messages`). So the routes were most
  likely dumped from SGLang serving the model. The hardware and SGLang version are not
  documented.
- **Date:** the routes were converted to uint8 on 2026-10-18.

**Sets.**
- The full set, `cascade_balanced_4k`, has 4,000 requests: 1,000 each of math, chat, agent and
  coding/SWE.
- `sample100` is 100 of those requests, drawn without replacement with seed 20261018. The
  dataset author checked that its arrays are identical to the full set's.

**Sources.** The requests come from 11 files:
- math: 400 without tools, 300 proofs, 300 with tools;
- chat: 4 files of 250;
- agent: 500 conversational, 500 terminal;
- coding/SWE: 500 agentic, 500 agentless.

The original `samples.jsonl`, and which public datasets it was built from, are not released.

**Each request.**
- **Prompt:** every message before the final assistant turn. Prompts average 20 messages and
  about 47k characters, with a maximum of 553k characters.
- **What is recorded:** the routes of the 512 tokens the model generated in reply. For each
  token and layer, the top-6 of 256 experts is stored as a uint8 array of shape (512, 43, 6).
- **Layers:** layers 0–2 route by token id (hash layers) and are excluded, so the routed
  layers are 3–42.

**How we use them.**
- **Development:** sample100, shuffled with seed 0. The first 20 requests profile or tune; the
  other 80 are evaluated.
- **Validation:** held out, on the 3,900 requests outside sample100, all together and per task.
- **Checks:** both sets pass `expertcache validate` (shapes, expert-id range, no duplicate
  top-k). The per-file `SHA256SUMS` were not verified.

### Limitations

- **Decode only.** There are no prefill routes. Prompts are long, and their prefill pages in
  many experts; none of that is measured here. Prefill-based signatures cannot be evaluated.
- **Exactly 512 generated tokens per request.** Generation appears to be capped at 512 tokens.
  Longer replies, common for agents, may show different locality.
- **MTP.** Only the routes of accepted tokens are recorded. Rejected drafts, and the experts of
  the MTP draft layer, are missing.
- **No timing.** Neither the capture concurrency (4) nor any arrival times are kept. Batches
  are formed at replay, and the arrival experiments use synthetic arrivals.
- **One model.** Whether the results hold for other MoE models (Qwen3 MoE, gpt-oss, …) is
  untested.
- **Grouped by task in the file.** The requests are stored grouped by task type, so the sweeps
  shuffle them. Unshuffled FIFO would group similar requests by accident and inflate the
  baseline.
- **Terms of use.** The dataset states no license, and its upstream sources are not given. Ask
  the dataset author before redistributing the data or citing it formally.

## Repository layout

```
src/eab/
  policies/paged_lru.py   Paged Experts cache model (ECB cache policy)
  policies/belady.py      Belady bounds, with and without bypass
  policies/diffmoe.py     Diff-MoE and pinned-hot-experts + LRU
  fastsim.py              fast per-layer replay (identical to ECB) and kernel-friendly candidates
  oracle.py               scheduling Oracles (admission, sub-batching)
  fastsched.py            fast step-by-step replay of admission with arrivals
  arrivals.py             arrival processes + FIFO scheduler
  expert_bytes.py         bytes per expert copy
  config.py               ECB run configs
scripts/                  sweeps (FIFO, Oracles, policies, candidates, validation) and analyses
tests/                    model, scheduler, policy and accounting tests
results/                  sweep outputs (Markdown + JSON/JSONL)
docs/related-work.md      literature review
```

## License

MIT. ECB is used as a dependency and is not included in this repository.
