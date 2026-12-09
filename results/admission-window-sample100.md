# Admission Oracle, window: DeepSeek-V4-Flash-w8a8-mtp

All requests ready at the start; `batch` decode every step. **oracle-wN** admits, among the N oldest waiting requests (all: every waiting request), the one whose first 128 tokens add the fewest experts beyond the resident set and the running requests' next 128 tokens.
all requests x 512 decode tokens, shuffled; seeds 0.

| K (K/E) | arrivals | batch | variant | page-ins / token | vs fifo | MiB / token MXFP4 | hit rate | out of order | most overtaken | queue wait mean / p95 / max | steps with waiting |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 26 (10%) | all | 4 | fifo | 129.3 | +0.0% | 1649 | 43.8% | 0 | 0 | 6144 / 11776 / 12288 | 96% |
| 26 (10%) | all | 4 | oracle-w4 | 125.5 | -2.9% | 1601 | 45.2% | 90 | 33 | 6144 / 11776 / 12288 | 96% |
| 26 (10%) | all | 4 | oracle-w16 | 121.5 | -6.1% | 1549 | 46.8% | 91 | 76 | 6144 / 11776 / 12288 | 96% |
| 26 (10%) | all | 4 | oracle-w32 | 118.8 | -8.2% | 1514 | 47.8% | 95 | 84 | 6144 / 11776 / 12288 | 96% |
| 26 (10%) | all | 4 | oracle-wall | 116.3 | -10.1% | 1483 | 48.8% | 95 | 84 | 6144 / 11776 / 12288 | 96% |
| 26 (10%) | all | 8 | fifo | 150.6 | +0.0% | 1920 | 27.8% | 0 | 0 | 2949 / 5632 / 6144 | 92% |
| 26 (10%) | all | 8 | oracle-w8 | 145.4 | -3.5% | 1853 | 29.2% | 91 | 66 | 2949 / 5632 / 6144 | 92% |
| 26 (10%) | all | 8 | oracle-w16 | 141.0 | -6.4% | 1798 | 30.5% | 92 | 73 | 2949 / 5632 / 6144 | 92% |
| 26 (10%) | all | 8 | oracle-w32 | 138.0 | -8.3% | 1760 | 31.4% | 92 | 74 | 2949 / 5632 / 6144 | 92% |
| 26 (10%) | all | 8 | oracle-wall | 133.9 | -11.1% | 1707 | 32.7% | 94 | 78 | 2949 / 5632 / 6144 | 92% |
| 64 (25%) | all | 4 | fifo | 72.4 | +0.0% | 923 | 69.0% | 0 | 0 | 6144 / 11776 / 12288 | 96% |
| 64 (25%) | all | 4 | oracle-w4 | 68.7 | -5.1% | 876 | 70.5% | 86 | 48 | 6144 / 11776 / 12288 | 96% |
| 64 (25%) | all | 4 | oracle-w16 | 65.7 | -9.3% | 838 | 71.8% | 94 | 67 | 6144 / 11776 / 12288 | 96% |
| 64 (25%) | all | 4 | oracle-w32 | 64.0 | -11.6% | 816 | 72.5% | 96 | 86 | 6144 / 11776 / 12288 | 96% |
| 64 (25%) | all | 4 | oracle-wall | 62.0 | -14.4% | 790 | 73.3% | 98 | 87 | 6144 / 11776 / 12288 | 96% |
| 64 (25%) | all | 8 | fifo | 83.0 | +0.0% | 1059 | 62.9% | 0 | 0 | 2949 / 5632 / 6144 | 92% |
| 64 (25%) | all | 8 | oracle-w8 | 78.4 | -5.6% | 999 | 64.9% | 90 | 63 | 2949 / 5632 / 6144 | 92% |
| 64 (25%) | all | 8 | oracle-w16 | 75.6 | -9.0% | 963 | 66.1% | 93 | 76 | 2949 / 5632 / 6144 | 92% |
| 64 (25%) | all | 8 | oracle-w32 | 72.9 | -12.2% | 929 | 67.3% | 92 | 68 | 2949 / 5632 / 6144 | 92% |
| 64 (25%) | all | 8 | oracle-wall | 69.8 | -16.0% | 889 | 68.7% | 94 | 90 | 2949 / 5632 / 6144 | 92% |
| 128 (50%) | all | 4 | fifo | 26.4 | +0.0% | 336 | 88.8% | 0 | 0 | 6144 / 11776 / 12288 | 96% |
| 128 (50%) | all | 4 | oracle-w4 | 24.1 | -8.6% | 307 | 89.8% | 86 | 33 | 6144 / 11776 / 12288 | 96% |
| 128 (50%) | all | 4 | oracle-w16 | 22.4 | -15.2% | 285 | 90.5% | 94 | 85 | 6144 / 11776 / 12288 | 96% |
| 128 (50%) | all | 4 | oracle-w32 | 20.7 | -21.7% | 263 | 91.2% | 94 | 82 | 6144 / 11776 / 12288 | 96% |
| 128 (50%) | all | 4 | oracle-wall | 20.2 | -23.4% | 258 | 91.4% | 95 | 86 | 6144 / 11776 / 12288 | 96% |
| 128 (50%) | all | 8 | fifo | 33.2 | +0.0% | 423 | 85.6% | 0 | 0 | 2949 / 5632 / 6144 | 92% |
| 128 (50%) | all | 8 | oracle-w8 | 29.3 | -11.7% | 374 | 87.3% | 89 | 39 | 2949 / 5632 / 6144 | 92% |
| 128 (50%) | all | 8 | oracle-w16 | 27.2 | -18.0% | 347 | 88.2% | 92 | 63 | 2949 / 5632 / 6144 | 92% |
| 128 (50%) | all | 8 | oracle-w32 | 25.9 | -22.1% | 330 | 88.7% | 93 | 74 | 2949 / 5632 / 6144 | 92% |
| 128 (50%) | all | 8 | oracle-wall | 24.1 | -27.5% | 307 | 89.5% | 93 | 75 | 2949 / 5632 / 6144 | 92% |

- page-ins / token: host-to-device expert copies over all routed layers, per output token.
- out of order: admissions that skipped an older waiting request. Queue wait: steps from arrival to admission. Most overtaken: the most admissions any request was passed by.
- The Oracle sees future routes; it is a clairvoyant greedy heuristic, not a proven optimum. Offline counts only: no timing, no pre-copy, no MTP.
