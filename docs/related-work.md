# Related work

A survey of work on MoE expert offloading and expert caching, as it bears on this repository's
findings. Read in December 2026. Numbers are quoted from the papers; "not in the paper" means we
looked for it and did not find it.

## Our findings, for reference

1. Batching concurrent decode requests raises expert page-ins per output token by +40–161% over
   one request at a time (FIFO, K/E = 10–50%).
2. Clairvoyant expert-aware scheduling recovers little of that:
   - Sub-batching saves 4–14% versus decoding the whole pool, and is sometimes worse.
   - Admission saves 3–11% when choosing among the next `batch` waiting requests, and up to 28%
     when choosing among all waiting requests, at a large fairness cost.
3. Within a request, about 51% of the next 16-token window's experts were already in the
   previous window. Across requests the overlap is only 24–31%. Grouping requests by task does
   not shrink their expert union.
4. Under the same Paged Experts constraints (K slots per layer, waves, no bypass), Belady
   replacement cuts page-ins by 36–59% versus LRU at K/E = 25–50%, for batches of 4 and 8.

## Closest papers

### Diff-MoE (Li et al., SC '25)

*Diff-MoE: Efficient Batched MoE Inference with Priority-Driven Differential Expert Caching.*
DOI 10.1145/3712285.3759903; code: <https://github.com/ceciliawinter/Diff-MoE>.

**Setting.** Host-GPU offloading for batched inference, batch sizes 1–128. Switch-Base and
Switch-Large (top-1, 128 experts per layer, encoder-decoder). Built on FasterTransformer and run
on an H200, with 2%, 5% and 10% of experts cached.

**Motivation.** This matches our finding 1.
- Pre-gated MoE communication grows 6.53× from batch 1 to 16.
- MoE-Infinity's miss rate rises from 6.91% (batch 1) to 68.84% (batch 16) with 5% of experts
  cached.
- Two observations drive the design:
  - Global locality: the top 6 of 128 experts per layer take 33–83% of activations.
  - Temporal locality: an activated expert is reactivated 1.13–2.40× within the next 3–6 steps.

**Method.**
- A per-layer high-priority cache pins globally hot experts, identified from an offline profile.
- A per-layer medium-priority cache holds locally hot experts, chosen by a priority score:
  - activated experts gain 1;
  - resident experts that are not activated lose 0.4;
  - other experts lose 0.2;
  - scores are clipped to [0, 2], and the hot threshold is 1.
- A shared low-priority cache serves cold experts for one step and then drops them. This is a
  bypass.
- A GRU predicts the next layer's top 1–2 experts and prefetches them.

**Results.**
- Throughput is 2.74×, 2.22× and 1.55× that of DeepSpeed, Pre-gated MoE and MoE-Infinity.
- Hit rate is 1.03–7.28× LRU's at batch ≥ 8. At batch 128, LRU falls below 0.1% while Diff-MoE
  keeps 28.5%.
- Their LRU is one cache shared by all layers, not Paged Experts' fixed K slots per layer.

**Not in the paper:**
- any scheduling or admission change, and any Oracle;
- any Belady bound;
- any split of intra- versus inter-request reuse;
- any modern top-k > 1 model.

**Run in our replay.** With the paper's parameters, inside Paged Experts' K slots per layer on
DeepSeek-V4-Flash, it helps only at batch 16 (−4% to −7% versus LRU). At batch 1 and 4 with
K/E ≥ 25% it is much worse, by up to +196%. Its score keeps idle experts for only a few steps,
and the hot experts here are far less concentrated: the top 6 of 256 take 13% of activations.
See [`results/policies-sample100.md`](../results/policies-sample100.md).

**Relation to us.** It covers finding 1. It also establishes that a deployable replacement policy
for batched inference can beat LRU by a wide margin, the practical side of finding 4. Findings 2
and 3 are not in it. Finding 3 explains why its signals (global hotness, temporal locality)
work: locality lives inside requests and in globally hot experts, not across requests.

### Fewer Expert Transfers Without Changing Routing (Bacon et al., 2026)

*Fewer Expert Transfers Without Changing Routing: Expert Eviction for MoE Offloading.*
arXiv 2611.15842, NeurIPS 2026 AXIOM workshop.

**Setting.** OLMoE-1B-7B on an L40S. Half of the MoE layers are offloaded, each keeping 32 of
64 experts on the GPU (K/E = 50%). Batch size 1.

**Results.**
- Evicting the expert used farthest in the future copies 4.6 experts per token, against 9.6 for
  LRU (2.1× fewer), with no change to routing. That is within 3.5% of their bound.
- How much of that reduction other signals recover:
  - knowing the next 16 tokens' routes: 96%;
  - knowing 4 tokens ahead: 51%; 1 token ahead: 17%;
  - decayed frequency: 27%;
  - a learned scorer: 32–33%.

**Not in the paper:** batching (listed as a limitation: "batching and asynchronous copies may
shrink the gains"), any K/E sweep, any serving engine.

**Relation to us.** Finding 4 at batch 1 is essentially established here; our batch 1, K/E = 50%
result (−57%) agrees. Our addition is the batched setting and the K/E sweep.

### Who Should Own the Expert Cache? (Si et al., 2026)

*Who Should Own the Expert Cache? Kernel-Managed Tiering for Trillion-Parameter MoE Inference.*
arXiv 2608.12103.

**Setting.** Router-trace replay of a trillion-parameter production MoE (896 experts per layer,
top-16), Qwen3-30B-A3B and DeepSeek-V3. The expert tier is the OS page cache on a GH200.

**Results.**
- LRU reaches about 70% of Belady's hit rate (44% vs 62%). LFU, static frequency and MGLRU are
  compared too.
- A batch-4 replay that merges four request streams dedups only 1.08×. At a fixed budget,
  per-token misses rise 1.45–1.54×.
- Within-stream reuse is high: Qwen reuses 95–96% of experts within 64 tokens. Cross-domain
  top-set Jaccard is low (0.07–0.45).

**Not in the paper:** served batches with compute, arrival processes, any scheduling Oracle,
intra- versus inter-request reuse on the same windows.

**Relation to us.** It partly covers findings 1 and 3, through merged traces and cross-domain
overlap.

### CECAR (2026)

*Cache & Expert Co-Aware Routing Accelerates On-Device Inference of MoE LLMs.*
arXiv 2611.20119.

**Setting.** On-device, single request, experts fetched from SSD. Qwen3-30B-A3B with 24 of 128
experts cached per layer.

**Results.** Hit rate is 67% for LRU, 45% for LFU and 80–84% for Belady. The authors conclude
that "further improvements to cache replacement alone are fundamentally insufficient", and change
routing instead.

**Not in the paper:** batching or concurrency.

### Not All Models Suit Expert Offloading (Liang et al., ICLR 2026)

arXiv 2505.16056. Measures local routing consistency across 20 MoE models, single request. It
recommends caches of about 2× the active experts. No batching, no scheduling, no inter-request
overlap.

## Other related work

- **ExpertFlow** (arXiv 2410.17954): predictive expert caching plus a token scheduler that
  rebatches tokens with similar routing paths. It gains 1.03–1.17× throughput on Switch Top-1
  over the same system without rebatching. This is the closest prior result to expert-aware
  batching, at token rather than request granularity.
- **ELDR** (arXiv 2607.00466): routes requests to decode workers by expert locality in
  PD-disaggregated serving, cutting median TPOT by 5.4–14.5% on average. All experts stay
  resident, so there are no host-to-device copies.
- **Bevy** (arXiv 2611.04794): runahead with layer-wise dynamic grouping for concurrent chat and
  agentic coding on edge devices. Static grouping of requests was slower than one batch, and
  prefetching can hurt when there is an expert cache.
- **MoE-Infinity**, **Pre-gated MoE**, **HOBBIT** (arXiv 2411.01433), **DALI**
  (arXiv 2602.03495), **ProMoE**: offloading systems built on LFU or LRU variants,
  mixed-precision, workload-aware replacement or prefetching.

## Where this repository stands

| Finding | Status in the literature |
|---|---|
| 1. Batching raises page-ins per token | Established: Diff-MoE (batched, served) and 2608.12103 (merged traces) |
| 2. Clairvoyant expert-aware scheduling recovers little | Not found in any paper read |
| 3. Intra-request reuse far exceeds inter-request overlap; task grouping does not help | Single-stream locality is well known; the side-by-side split and the grouping test were not found |
| 4. Better replacement has far more room than scheduling | Belady vs LRU is established at batch 1 (2611.15842). Diff-MoE shows deployable batched replacement beats LRU. New here: the Belady bound under Paged Experts' constraints in batches, on the same scale as the scheduling Oracles |
