# Admission Oracle, open: DeepSeek-V4-Flash-w8a8-mtp

Requests arrive at an offered load of 16 active requests (Poisson, or bursts of 4); at most `batch` decode at once. **oracle-wN** chooses among the N oldest arrived requests, by their first 128 tokens as above. Time is in decode steps.
all requests x 512 decode tokens, shuffled; seeds 0.

| K (K/E) | arrivals | batch | variant | page-ins / token | vs fifo | MiB / token MXFP4 | hit rate | out of order | most overtaken | queue wait mean / p95 / max | steps with waiting |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 26 (10%) | bursts4 | 8 | fifo | 152.3 | +0.0% | 1942 | 27.3% | 0 | 0 | 1418 / 2157 / 2405 | 89% |
| 26 (10%) | bursts4 | 8 | oracle-w8 | 146.7 | -3.7% | 1870 | 28.8% | 91 | 73 | 1418 / 3126 / 5500 | 89% |
| 26 (10%) | bursts4 | 8 | oracle-w32 | 141.3 | -7.2% | 1802 | 30.4% | 93 | 77 | 1418 / 4187 / 5371 | 89% |
| 26 (10%) | bursts4 | 16 | fifo | 147.0 | +0.0% | 1874 | 21.8% | 0 | 0 | 85 / 251 / 321 | 35% |
| 26 (10%) | bursts4 | 16 | oracle-w16 | 146.5 | -0.3% | 1867 | 21.8% | 66 | 19 | 85 / 465 / 643 | 35% |
| 26 (10%) | bursts4 | 16 | oracle-w32 | 146.5 | -0.3% | 1867 | 21.8% | 66 | 19 | 85 / 465 / 643 | 35% |
| 26 (10%) | poisson | 8 | fifo | 152.2 | +0.0% | 1940 | 27.5% | 0 | 0 | 1229 / 2391 / 2432 | 90% |
| 26 (10%) | poisson | 8 | oracle-w8 | 147.4 | -3.1% | 1879 | 28.6% | 85 | 73 | 1229 / 2475 / 5269 | 90% |
| 26 (10%) | poisson | 8 | oracle-w32 | 143.8 | -5.5% | 1833 | 29.6% | 86 | 74 | 1229 / 3819 / 5279 | 90% |
| 26 (10%) | poisson | 16 | fifo | 148.6 | +0.0% | 1895 | 21.8% | 0 | 0 | 8 / 60 / 74 | 13% |
| 26 (10%) | poisson | 16 | oracle-w16 | 148.6 | -0.0% | 1895 | 21.8% | 7 | 3 | 8 / 56 / 158 | 13% |
| 26 (10%) | poisson | 16 | oracle-w32 | 148.6 | -0.0% | 1895 | 21.8% | 7 | 3 | 8 / 56 / 158 | 13% |
| 64 (25%) | bursts4 | 8 | fifo | 84.5 | +0.0% | 1078 | 62.3% | 0 | 0 | 1418 / 2157 / 2405 | 89% |
| 64 (25%) | bursts4 | 8 | oracle-w8 | 79.7 | -5.7% | 1016 | 64.4% | 93 | 73 | 1418 / 3126 / 5500 | 89% |
| 64 (25%) | bursts4 | 8 | oracle-w32 | 74.6 | -11.7% | 951 | 66.5% | 93 | 77 | 1418 / 4187 / 5371 | 89% |
| 64 (25%) | bursts4 | 16 | fifo | 91.4 | +0.0% | 1165 | 55.2% | 0 | 0 | 85 / 251 / 321 | 35% |
| 64 (25%) | bursts4 | 16 | oracle-w16 | 90.8 | -0.6% | 1158 | 55.4% | 66 | 19 | 85 / 465 / 643 | 35% |
| 64 (25%) | bursts4 | 16 | oracle-w32 | 90.8 | -0.6% | 1158 | 55.4% | 66 | 19 | 85 / 465 / 643 | 35% |
| 64 (25%) | poisson | 8 | fifo | 84.3 | +0.0% | 1075 | 62.4% | 0 | 0 | 1229 / 2391 / 2432 | 90% |
| 64 (25%) | poisson | 8 | oracle-w8 | 80.3 | -4.7% | 1024 | 64.2% | 85 | 73 | 1229 / 2638 / 5269 | 90% |
| 64 (25%) | poisson | 8 | oracle-w32 | 76.7 | -9.0% | 978 | 65.7% | 85 | 70 | 1229 / 4460 / 4871 | 90% |
| 64 (25%) | poisson | 16 | fifo | 90.9 | +0.0% | 1159 | 56.1% | 0 | 0 | 8 / 60 / 74 | 13% |
| 64 (25%) | poisson | 16 | oracle-w16 | 90.9 | -0.0% | 1159 | 56.1% | 7 | 3 | 8 / 56 / 158 | 13% |
| 64 (25%) | poisson | 16 | oracle-w32 | 90.9 | -0.0% | 1159 | 56.1% | 7 | 3 | 8 / 56 / 158 | 13% |
| 128 (50%) | bursts4 | 8 | fifo | 34.1 | +0.0% | 435 | 85.2% | 0 | 0 | 1418 / 2157 / 2405 | 89% |
| 128 (50%) | bursts4 | 8 | oracle-w8 | 30.6 | -10.4% | 390 | 86.7% | 89 | 50 | 1418 / 2997 / 3964 | 89% |
| 128 (50%) | bursts4 | 8 | oracle-w32 | 28.0 | -17.9% | 357 | 87.8% | 93 | 79 | 1418 / 5041 / 5500 | 89% |
| 128 (50%) | bursts4 | 16 | fifo | 37.8 | +0.0% | 483 | 82.8% | 0 | 0 | 85 / 251 / 321 | 35% |
| 128 (50%) | bursts4 | 16 | oracle-w16 | 37.4 | -1.1% | 477 | 83.0% | 68 | 19 | 85 / 465 / 643 | 35% |
| 128 (50%) | bursts4 | 16 | oracle-w32 | 37.4 | -1.1% | 477 | 83.0% | 68 | 19 | 85 / 465 / 643 | 35% |
| 128 (50%) | poisson | 8 | fifo | 34.0 | +0.0% | 434 | 85.3% | 0 | 0 | 1229 / 2391 / 2432 | 90% |
| 128 (50%) | poisson | 8 | oracle-w8 | 30.8 | -9.4% | 393 | 86.7% | 85 | 73 | 1229 / 2485 / 5269 | 90% |
| 128 (50%) | poisson | 8 | oracle-w32 | 29.2 | -14.1% | 372 | 87.4% | 84 | 72 | 1229 / 3954 / 5252 | 90% |
| 128 (50%) | poisson | 16 | fifo | 37.9 | +0.0% | 483 | 82.9% | 0 | 0 | 8 / 60 / 74 | 13% |
| 128 (50%) | poisson | 16 | oracle-w16 | 37.9 | +0.0% | 483 | 82.9% | 8 | 3 | 8 / 56 / 158 | 13% |
| 128 (50%) | poisson | 16 | oracle-w32 | 37.9 | +0.0% | 483 | 82.9% | 8 | 3 | 8 / 56 / 158 | 13% |

- page-ins / token: host-to-device expert copies over all routed layers, per output token.
- out of order: admissions that skipped an older waiting request. Queue wait: steps from arrival to admission. Most overtaken: the most admissions any request was passed by.
- The Oracle sees future routes; it is a clairvoyant greedy heuristic, not a proven optimum. Offline counts only: no timing, no pre-copy, no MTP.
