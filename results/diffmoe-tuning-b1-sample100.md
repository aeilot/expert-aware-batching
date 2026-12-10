# Re-tuned Diff-MoE, batch 1 (tuning requests)

The 20 tuning/profile requests (shuffled seed 0), batch 1, 512 decode tokens, inside K slots per layer. 162 settings per K: pinned share in {0, K/6, K/3}, idle decrement in [0.4, 0.2, 0.1, 0.05, 0.02, 0.01] (other experts decay at half that), threshold in [0.5, 1.0, 1.5], max score in [2.0, 4.0, 8.0].

| K (K/E) | LRU page-ins/token | best setting | best vs LRU | paper setting vs LRU | best pinned | best unpinned |
|---|---:|---|---:|---:|---:|---:|
| 26 (10%) | 92.09 | pin 0, dec 0.1, thr 1, max 2 | -6.1% | +5.6% | -3.7% | -6.1% |
| 64 (25%) | 44.91 | pin 0, dec 0.05, thr 1, max 4 | -6.8% | +59.5% | -1.9% | -6.8% |
| 128 (50%) | 14.07 | pin 0, dec 0.01, thr 1, max 2 | -0.1% | +185.9% | +5.8% | -0.1% |

Tuning-set numbers (not held out). Page-ins per output token over all routed layers.
