# expert-aware-batching

Offline replay for [sgl-project/sglang#55997](https://github.com/sgl-project/sglang/issues/55997)
(Expert-Aware Decode Batching for Paged Experts), milestone **M0**: before changing SGLang's
scheduler, estimate how many host-to-device expert copies different decode batching policies
would save under a fixed per-layer expert cache.

It builds on [ExpertCacheBenchmark](https://github.com/pachi-33/ExpertCacheBenchmark) (ECB),
used as a pinned dependency. ECB replays recorded expert routes; this repository adds plugins:

| Piece | Status |
|---|---|
| `eab.policies:PagedLRU`: SGLang Paged Experts residency (device and host decision paths) | done |
| `eab.arrivals`: arrivals (all at once, Poisson, bursts) and a FIFO scheduler that honours them | done |
| `eab.expert_bytes`: bytes per expert page-in (DeepSeek-V4-Flash, several formats) | done |
| FIFO baselines (`scripts/sweep_fifo.py closed` / `open`) | done |
| Scheduling Oracle (future routes) | planned |
| Expert-aware schedulers (decode-history signatures, admission / sub-batching, wait caps) | planned |
| cc-traces arrival timelines | planned |

## Why replay works

A token's routing depends only on that token, not on which other requests share its batch.
Routes recorded once can therefore be regrouped into any batch composition offline, and the
cache simulator counts the experts each composition would have to page in.

## Setup

Python 3.11 or later.

```bash
python -m venv .venv
.venv/bin/pip install -e . huggingface_hub
.venv/bin/hf download pachi33/ExpertCacheBenchmark --repo-type dataset \
  --revision e57d183b4bf9f0b6bc083c7cf804843b4a7d60a0 \
  --include "router_results_sample100/**" --local-dir dataset
.venv/bin/expertcache validate dataset/router_results_sample100/benchmark.json
.venv/bin/python -m unittest discover -s tests -v
```

## Paged Experts model (`PagedLRU`)

Follows SGLang at `3b46a0c`. Each layer keeps its K slots' experts, their last-use step
stamps, and a step counter (`DeviceResidency` in
`python/sglang/srt/layers/moe/paged_experts/residency.py`). `PagedExpertsMoEMethod.apply`
(`method.py`) picks the decision path for each step:

- **Device path**: decode CUDA graphs are on (the default) and the step's routed entries
  `T = tokens * top_k` are at most K. The step runs the `paged_experts_decide` kernel
  (`python/sglang/kernels/jit/csrc/moe/paged_experts.cuh`). The kernel advances the step
  counter and stamps every resident expert the step uses. It then walks the missing experts in
  routed-entry order. Each one takes the slot with the oldest stamp among slots the step does
  not use, with the lowest slot winning ties.
- **Host path**: `T > K`, or graphs are off. The step runs `EagerExecutor`, which works in
  four stages:
  1. load the state into `LRUPolicy`, with slots ordered by `(stamp, slot)`;
  2. split the step's distinct experts, resident ones first, into waves of at most K;
  3. place each wave: resident experts become most recently used, and each missing expert
     takes the least recently used slot;
  4. store the order back as strict stamps.

There is no bypass: a step with more than K distinct experts evicts experts of its own earlier
waves. Slots start with experts 0..K-1, as in SGLang, and that initial load is counted apart
from evaluation. Each page-in is one evaluation transfer in ECB.

The two paths break ties differently. Experts last used in the same step tie on the device,
where the lowest slot is evicted first. On the host they are ordered by the order the step
marked them. `tests/test_paged_lru.py` covers four things:

- the host path against a copy of SGLang's `LRUPolicy` / `plan_waves`;
- the device path's tie-breaking and entry order;
- the path switches;
- ECB's transfer accounting, which must equal an independent replay of the same schedule.

Not modeled: pre-copy, the disk tier, timing, and CUDA-graph batch padding (padding entries
route nowhere).

## Arrivals

`ArrivalFIFOScheduler` admits arrived requests first come, first served, up to the batch limit.
Time is counted in decode steps: one step gives one token to every active request, and idle
gaps are skipped. With every arrival at 0 it is ECB's `DecodeScheduler` (tested). At an arrival
rate of `r` requests per step, the offered load is `r * 512` active requests, since a request
decodes 512 tokens.

## Bytes per page-in

DeepSeek-V4-Flash routed experts have three projections, 4096 x 2048 each. Two formats are
reported:

- MXFP4 is the official expert format: 13.4 MB per expert. Over 43 layers x 256 experts this
  gives 137 GiB, the figure in SGLang's Paged Experts docs.
- INT8 per-channel is the traced W8A8 checkpoint: 24.1 MB per expert. This assumes a float32
  scale and a float32 offset per output channel.

## FIFO baselines

```bash
.venv/bin/python scripts/sweep_fifo.py closed   # fixed concurrency 1/2/4/8/16
.venv/bin/python scripts/sweep_fifo.py open     # Poisson / bursts of 4, load 1..16, at most 16 decoding
```

Results: [`results/fifo-closed-sample100.md`](results/fifo-closed-sample100.md),
[`results/fifo-open-sample100.md`](results/fifo-open-sample100.md).

## Data caveats

The ECB traces come from DeepSeek-V4-Flash-w8a8-mtp, routing top-6 of 256 experts on layers
3-42 (layers 0-2 are hash-routed). They record 512 decode positions per request. They have no
prefill routes, so prefill signatures cannot be evaluated yet. They also have no arrival times
and no rejected MTP drafts. In dataset order the requests are grouped by task type, so the
sweeps shuffle them.

## License

MIT. ECB is used as a dependency and is not vendored.
