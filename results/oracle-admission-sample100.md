# Oracle, admission: DeepSeek-V4-Flash-w8a8-mtp

`batch` requests decode every step; a freed slot admits a waiting request (all ready at the start). all requests x 512 decode tokens, shuffled; mean of seeds 0, 1.

- **fifo**: the oldest waiting request.
- **oracle(h)**: clairvoyant greedy among the `batch` oldest waiting requests, by the experts their first `h` tokens add beyond the running requests' next `h` tokens and the resident set.

| K (K/E) | batch | variant | page-ins / token | vs fifo | MiB / token MXFP4 | hit rate | admitted out of order | admission wait mean / p95 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 26 (10%) | 4 | fifo | 130.3 | +0.0% | 1661 | 43.5% | 0 | 6144 / 11776 |
| 26 (10%) | 4 | oracle(16) | 127.9 | -1.8% | 1631 | 44.3% | 90 | 6144 / 11776 |
| 26 (10%) | 4 | oracle(128) | 126.0 | -3.3% | 1606 | 45.1% | 88 | 6144 / 11776 |
| 26 (10%) | 8 | fifo | 151.2 | +0.0% | 1928 | 27.7% | 0 | 2949 / 5632 |
| 26 (10%) | 8 | oracle(16) | 146.1 | -3.4% | 1863 | 29.1% | 92 | 2949 / 5632 |
| 26 (10%) | 8 | oracle(128) | 146.3 | -3.2% | 1865 | 29.0% | 93 | 2949 / 5632 |
| 64 (25%) | 4 | fifo | 73.5 | +0.0% | 937 | 68.6% | 0 | 6144 / 11776 |
| 64 (25%) | 4 | oracle(16) | 71.3 | -2.9% | 909 | 69.4% | 88 | 6144 / 11776 |
| 64 (25%) | 4 | oracle(128) | 68.9 | -6.2% | 879 | 70.4% | 86 | 6144 / 11776 |
| 64 (25%) | 8 | fifo | 83.8 | +0.0% | 1068 | 62.6% | 0 | 2949 / 5632 |
| 64 (25%) | 8 | oracle(16) | 78.9 | -5.8% | 1006 | 64.7% | 90 | 2949 / 5632 |
| 64 (25%) | 8 | oracle(128) | 78.9 | -5.8% | 1006 | 64.7% | 93 | 2949 / 5632 |
| 128 (50%) | 4 | fifo | 27.2 | +0.0% | 346 | 88.5% | 0 | 6144 / 11776 |
| 128 (50%) | 4 | oracle(16) | 25.5 | -6.2% | 325 | 89.2% | 86 | 6144 / 11776 |
| 128 (50%) | 4 | oracle(128) | 24.4 | -10.3% | 311 | 89.7% | 86 | 6144 / 11776 |
| 128 (50%) | 8 | fifo | 33.8 | +0.0% | 430 | 85.3% | 0 | 2949 / 5632 |
| 128 (50%) | 8 | oracle(16) | 30.7 | -9.1% | 391 | 86.7% | 92 | 2949 / 5632 |
| 128 (50%) | 8 | oracle(128) | 30.1 | -10.8% | 384 | 86.9% | 93 | 2949 / 5632 |

- page-ins / token: host-to-device expert copies over all routed layers, per output token.
- token gap: decode steps between a request's consecutive tokens (1 = every step).
- The Oracle is a clairvoyant greedy heuristic, not a proven optimum. Offline counts only: no timing, no pre-copy, no MTP.
