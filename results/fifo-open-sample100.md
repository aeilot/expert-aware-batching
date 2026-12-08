# FIFO baseline (open): DeepSeek-V4-Flash-w8a8-mtp

Requests arrive over time at an offered load of `load` concurrently active requests (arrival rate = load / 512 per step); at most 16 decode at once. all requests x 512 decode tokens, shuffled order. Time is in decode steps.

SGLang Paged Experts residency: K slots per layer, device path for steps with at most K routed entries, host waves otherwise. E=256, top-k=6, 40 routed layers. Mean of seeds 0, 1. MiB/token: page-ins x expert size (MXFP4 13.4 MB, official DeepSeek-V4-Flash experts; INT8 24.1 MB, the traced W8A8 checkpoint).

| K (K/E) | arrivals | load | mean batch | hit rate | page-ins / token | vs lowest | MiB / token MXFP4 | INT8 | multi-wave | device path | waiting steps | queue wait p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 26 (10%) | bursts4 | 1 | 4.4 | 40.9% | 133.1 | +0.0% | 1698 | 3204 | 7% | 93% | 0% | 0 / 0 |
| 26 (10%) | bursts4 | 2 | 4.8 | 38.5% | 136.3 | +2.4% | 1738 | 3281 | 15% | 85% | 0% | 0 / 1 |
| 26 (10%) | bursts4 | 4 | 5.8 | 33.5% | 142.6 | +7.1% | 1818 | 3431 | 36% | 64% | 0% | 0 / 1 |
| 26 (10%) | bursts4 | 8 | 7.9 | 27.4% | 146.9 | +10.3% | 1873 | 3535 | 60% | 40% | 0% | 0 / 1 |
| 26 (10%) | bursts4 | 16 | 13.1 | 21.0% | 146.6 | +10.1% | 1869 | 3527 | 89% | 11% | 49% | 80 / 300 |
| 26 (10%) | poisson | 1 | 1.4 | 55.2% | 106.4 | +0.0% | 1357 | 2561 | 0% | 100% | 0% | 0 / 1 |
| 26 (10%) | poisson | 2 | 2.1 | 49.9% | 117.5 | +10.4% | 1498 | 2828 | 2% | 97% | 0% | 0 / 1 |
| 26 (10%) | poisson | 4 | 3.6 | 41.4% | 133.0 | +25.0% | 1696 | 3201 | 24% | 71% | 0% | 0 / 1 |
| 26 (10%) | poisson | 8 | 6.8 | 29.2% | 149.0 | +40.0% | 1900 | 3586 | 79% | 18% | 0% | 0 / 1 |
| 26 (10%) | poisson | 16 | 12.8 | 20.9% | 147.9 | +38.9% | 1885 | 3558 | 94% | 6% | 35% | 28 / 150 |
| 64 (25%) | bursts4 | 1 | 4.4 | 67.3% | 75.4 | +0.0% | 962 | 1815 | 0% | 97% | 0% | 0 / 0 |
| 64 (25%) | bursts4 | 2 | 4.8 | 66.4% | 77.0 | +2.0% | 981 | 1852 | 0% | 96% | 0% | 0 / 1 |
| 64 (25%) | bursts4 | 4 | 5.8 | 64.0% | 81.0 | +7.4% | 1033 | 1950 | 1% | 91% | 0% | 0 / 1 |
| 64 (25%) | bursts4 | 8 | 7.9 | 60.2% | 86.3 | +14.4% | 1101 | 2077 | 6% | 68% | 0% | 0 / 1 |
| 64 (25%) | bursts4 | 16 | 13.1 | 54.1% | 92.4 | +22.5% | 1179 | 2224 | 57% | 23% | 49% | 80 / 300 |
| 64 (25%) | poisson | 1 | 1.4 | 77.0% | 54.9 | +0.0% | 700 | 1321 | 0% | 100% | 0% | 0 / 1 |
| 64 (25%) | poisson | 2 | 2.1 | 73.2% | 63.4 | +15.5% | 809 | 1526 | 0% | 100% | 0% | 0 / 1 |
| 64 (25%) | poisson | 4 | 3.6 | 68.0% | 74.3 | +35.3% | 948 | 1788 | 0% | 99% | 0% | 0 / 1 |
| 64 (25%) | poisson | 8 | 6.8 | 62.2% | 84.4 | +53.7% | 1076 | 2031 | 2% | 91% | 0% | 0 / 1 |
| 64 (25%) | poisson | 16 | 12.8 | 54.6% | 92.3 | +68.0% | 1176 | 2220 | 50% | 25% | 35% | 28 / 150 |
| 128 (50%) | bursts4 | 1 | 4.4 | 87.8% | 28.5 | +0.0% | 363 | 685 | 0% | 100% | 0% | 0 / 0 |
| 128 (50%) | bursts4 | 2 | 4.8 | 87.3% | 29.5 | +3.6% | 376 | 710 | 0% | 100% | 0% | 0 / 1 |
| 128 (50%) | bursts4 | 4 | 5.8 | 86.1% | 32.0 | +12.4% | 408 | 770 | 0% | 100% | 0% | 0 / 1 |
| 128 (50%) | bursts4 | 8 | 7.9 | 84.5% | 35.1 | +23.2% | 447 | 844 | 0% | 100% | 0% | 0 / 1 |
| 128 (50%) | bursts4 | 16 | 13.1 | 82.4% | 38.6 | +35.6% | 492 | 929 | 0% | 100% | 49% | 80 / 300 |
| 128 (50%) | poisson | 1 | 1.4 | 92.1% | 18.8 | +0.0% | 240 | 453 | 0% | 100% | 0% | 0 / 1 |
| 128 (50%) | poisson | 2 | 2.1 | 90.5% | 22.6 | +19.9% | 288 | 544 | 0% | 100% | 0% | 0 / 1 |
| 128 (50%) | poisson | 4 | 3.6 | 88.1% | 28.1 | +48.9% | 358 | 675 | 0% | 100% | 0% | 0 / 1 |
| 128 (50%) | poisson | 8 | 6.8 | 85.2% | 34.2 | +81.3% | 435 | 822 | 0% | 100% | 0% | 0 / 1 |
| 128 (50%) | poisson | 16 | 12.8 | 82.4% | 38.8 | +105.7% | 494 | 932 | 0% | 100% | 35% | 28 / 150 |

- page-ins / token: host-to-device expert copies summed over all routed layers, per output token.
- vs lowest: relative to the lowest batch/load of the same K and arrivals.
- multi-wave: layer-steps whose distinct experts exceed K. device path: layer-steps with at most K routed entries (decided by the CUDA-graph kernel in SGLang).
- waiting steps: steps at which more requests were ready than could decode (room for a batching policy).
- Offline counts only: no timing, no pre-copy, no MTP.
