# FIFO baseline (closed): DeepSeek-V4-Flash-w8a8-mtp

Every request ready at the start; `batch` requests decode at once (fixed concurrency). all requests x 512 decode tokens, shuffled order.

SGLang Paged Experts residency: K slots per layer, device path for steps with at most K routed entries, host waves otherwise. E=256, top-k=6, 40 routed layers. Mean of seeds 0, 1. MiB/token: page-ins x expert size (MXFP4 13.4 MB, official DeepSeek-V4-Flash experts; INT8 24.1 MB, the traced W8A8 checkpoint).

| K (K/E) | arrivals | batch | mean batch | hit rate | page-ins / token | vs lowest | MiB / token MXFP4 | INT8 | multi-wave | device path |
|---|---|---|---|---|---|---|---|---|---|---|
| 26 (10%) | all | 1 | 1.0 | 61.2% | 93.1 | +0.0% | 1188 | 2241 | 0% | 100% |
| 26 (10%) | all | 2 | 2.0 | 52.4% | 113.0 | +21.3% | 1440 | 2718 | 0% | 100% |
| 26 (10%) | all | 4 | 4.0 | 43.5% | 130.3 | +39.9% | 1661 | 3135 | 0% | 100% |
| 26 (10%) | all | 8 | 7.7 | 27.7% | 151.2 | +62.3% | 1928 | 3639 | 92% | 8% |
| 26 (10%) | all | 16 | 14.3 | 20.6% | 142.9 | +53.4% | 1822 | 3439 | 86% | 14% |
| 64 (25%) | all | 1 | 1.0 | 81.4% | 44.7 | +0.0% | 570 | 1076 | 0% | 100% |
| 64 (25%) | all | 2 | 2.0 | 75.0% | 59.5 | +33.1% | 759 | 1432 | 0% | 100% |
| 64 (25%) | all | 4 | 4.0 | 68.6% | 73.5 | +64.4% | 937 | 1768 | 0% | 100% |
| 64 (25%) | all | 8 | 7.7 | 62.6% | 83.8 | +87.5% | 1068 | 2016 | 0% | 100% |
| 64 (25%) | all | 16 | 14.3 | 53.9% | 90.9 | +103.5% | 1160 | 2188 | 75% | 14% |
| 128 (50%) | all | 1 | 1.0 | 94.0% | 14.5 | +0.0% | 185 | 348 | 0% | 100% |
| 128 (50%) | all | 2 | 2.0 | 91.7% | 19.9 | +37.3% | 253 | 478 | 0% | 100% |
| 128 (50%) | all | 4 | 4.0 | 88.5% | 27.2 | +87.6% | 346 | 654 | 0% | 100% |
| 128 (50%) | all | 8 | 7.7 | 85.3% | 33.8 | +133.2% | 430 | 812 | 0% | 100% |
| 128 (50%) | all | 16 | 14.3 | 82.6% | 37.8 | +160.8% | 481 | 908 | 0% | 100% |

- page-ins / token: host-to-device expert copies summed over all routed layers, per output token.
- vs lowest: relative to the lowest batch/load of the same K and arrivals.
- multi-wave: layer-steps whose distinct experts exceed K. device path: layer-steps with at most K routed entries (decided by the CUDA-graph kernel in SGLang).
- waiting steps: steps at which more requests were ready than could decode (room for a batching policy).
- Offline counts only: no timing, no pre-copy, no MTP.
