# Oracle, sub-batching: DeepSeek-V4-Flash-w8a8-mtp

`pool` requests hold KV (admitted FIFO, all ready at the start); `batch` of them decode per step. all requests x 512 decode tokens, shuffled; mean of seeds 0, 1.

- **all**: the whole pool decodes every step (SGLang today).
- **round_robin**: the `batch` longest-waiting requests decode.
- **oracle(s)**: clairvoyant greedy, adding the request whose current token adds the fewest non-resident experts; a request skipped `s` steps in a row must run.

| K (K/E) | pool / batch | variant | page-ins / token | vs round robin | MiB / token MXFP4 | hit rate | token gap mean / p99 / max | multi-wave |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 26 (10%) | 8 / 4 | all | 151.2 | -9.8% | 1928 | 27.7% | 1.00 / 1 / 1 | 92% |
| 26 (10%) | 8 / 4 | round_robin | 167.7 | +0.0% | 2139 | 26.2% | 1.96 / 2 / 2 | 0% |
| 26 (10%) | 8 / 4 | oracle(2) | 148.6 | -11.4% | 1894 | 34.9% | 1.97 / 3 / 3 | 0% |
| 26 (10%) | 8 / 4 | oracle(4) | 137.7 | -17.9% | 1756 | 39.8% | 1.97 / 5 / 5 | 0% |
| 26 (10%) | 8 / 4 | oracle(8) | 132.8 | -20.8% | 1694 | 42.0% | 1.97 / 9 / 9 | 0% |
| 26 (10%) | 16 / 8 | all | 142.9 | -17.3% | 1822 | 20.6% | 1.00 / 1 / 1 | 86% |
| 26 (10%) | 16 / 8 | round_robin | 172.7 | +0.0% | 2202 | 16.2% | 1.96 / 2 / 2 | 92% |
| 26 (10%) | 16 / 8 | oracle(2) | 153.9 | -10.9% | 1963 | 24.7% | 1.95 / 3 / 3 | 97% |
| 26 (10%) | 16 / 8 | oracle(4) | 149.9 | -13.2% | 1911 | 26.7% | 1.95 / 5 / 5 | 99% |
| 26 (10%) | 16 / 8 | oracle(8) | 148.2 | -14.2% | 1889 | 27.6% | 1.95 / 9 / 9 | 99% |
| 64 (25%) | 8 / 4 | all | 83.8 | -5.3% | 1068 | 62.6% | 1.00 / 1 / 1 | 0% |
| 64 (25%) | 8 / 4 | round_robin | 88.5 | +0.0% | 1128 | 62.0% | 1.96 / 2 / 2 | 0% |
| 64 (25%) | 8 / 4 | oracle(2) | 88.5 | -0.0% | 1128 | 61.9% | 1.98 / 3 / 3 | 0% |
| 64 (25%) | 8 / 4 | oracle(4) | 85.9 | -2.9% | 1095 | 63.0% | 1.97 / 5 / 5 | 0% |
| 64 (25%) | 8 / 4 | oracle(8) | 81.2 | -8.2% | 1036 | 65.1% | 1.97 / 9 / 9 | 0% |
| 64 (25%) | 16 / 8 | all | 90.9 | -7.7% | 1160 | 53.9% | 1.00 / 1 / 1 | 75% |
| 64 (25%) | 16 / 8 | round_robin | 98.5 | +0.0% | 1256 | 55.5% | 1.96 / 2 / 2 | 0% |
| 64 (25%) | 16 / 8 | oracle(2) | 100.5 | +2.0% | 1281 | 54.2% | 1.95 / 3 / 3 | 0% |
| 64 (25%) | 16 / 8 | oracle(4) | 91.4 | -7.3% | 1165 | 58.6% | 1.96 / 5 / 5 | 0% |
| 64 (25%) | 16 / 8 | oracle(8) | 86.6 | -12.1% | 1104 | 60.8% | 1.96 / 9 / 9 | 0% |
| 128 (50%) | 8 / 4 | all | 33.8 | -2.9% | 430 | 85.3% | 1.00 / 1 / 1 | 0% |
| 128 (50%) | 8 / 4 | round_robin | 34.8 | +0.0% | 443 | 85.2% | 1.96 / 2 / 2 | 0% |
| 128 (50%) | 8 / 4 | oracle(2) | 35.4 | +1.9% | 452 | 84.9% | 1.98 / 3 / 3 | 0% |
| 128 (50%) | 8 / 4 | oracle(4) | 34.5 | -0.8% | 440 | 85.3% | 1.98 / 5 / 5 | 0% |
| 128 (50%) | 8 / 4 | oracle(8) | 32.9 | -5.5% | 419 | 86.0% | 1.97 / 9 / 9 | 0% |
| 128 (50%) | 16 / 8 | all | 37.8 | -6.4% | 481 | 82.6% | 1.00 / 1 / 1 | 0% |
| 128 (50%) | 16 / 8 | round_robin | 40.3 | +0.0% | 514 | 82.4% | 1.96 / 2 / 2 | 0% |
| 128 (50%) | 16 / 8 | oracle(2) | 41.1 | +1.9% | 524 | 81.9% | 1.95 / 3 / 3 | 0% |
| 128 (50%) | 16 / 8 | oracle(4) | 39.7 | -1.6% | 506 | 82.5% | 1.96 / 5 / 5 | 0% |
| 128 (50%) | 16 / 8 | oracle(8) | 38.9 | -3.6% | 496 | 82.9% | 1.96 / 9 / 9 | 0% |

- page-ins / token: host-to-device expert copies over all routed layers, per output token.
- token gap: decode steps between a request's consecutive tokens (1 = every step).
- The Oracle is a clairvoyant greedy heuristic, not a proven optimum. Offline counts only: no timing, no pre-copy, no MTP.
