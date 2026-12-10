# Open (arrival-driven) admission over seeds (full3900)

Offered load L (Poisson, or bursts of 4) with at most `batch` decoding, i.e. utilization L / batch; seeds [0, 1, 2]. Each seed sets the request order and the arrivals. FIFO vs the clairvoyant admission Oracle (window = batch, or the 32 oldest arrived requests; first 128 tokens). Cells: mean over seeds [min, max].

| load / batch | K (K/E) | arrivals | steps with waiting (FIFO) | Oracle w=batch vs FIFO | Oracle w=32 vs FIFO | queue wait p95: FIFO → w=32 |
|---|---|---|---:|---:|---:|---:|
| 12 / 16 (75%) | 26 (10%) | poisson | 12% [11%, 13%] | -0.0% [-0.1%, -0.0%] | -0.0% [-0.1%, -0.0%] | 102 → 86 |
| 12 / 16 (75%) | 26 (10%) | bursts4 | 32% [30%, 36%] | -0.5% [-0.6%, -0.4%] | -0.6% [-0.6%, -0.5%] | 538 → 620 |
| 12 / 16 (75%) | 64 (25%) | poisson | 12% [11%, 13%] | -0.1% [-0.1%, -0.0%] | -0.1% [-0.1%, -0.0%] | 102 → 86 |
| 12 / 16 (75%) | 64 (25%) | bursts4 | 32% [30%, 36%] | -0.9% [-1.1%, -0.8%] | -1.0% [-1.1%, -0.9%] | 538 → 629 |
| 12 / 16 (75%) | 128 (50%) | poisson | 12% [11%, 13%] | -0.1% [-0.2%, -0.0%] | -0.1% [-0.2%, -0.0%] | 102 → 85 |
| 12 / 16 (75%) | 128 (50%) | bursts4 | 32% [30%, 36%] | -1.5% [-1.7%, -1.2%] | -1.6% [-1.8%, -1.3%] | 538 → 630 |
| 14 / 16 (88%) | 26 (10%) | poisson | 38% [38%, 38%] | -0.3% [-0.3%, -0.3%] | -0.3% [-0.3%, -0.3%] | 264 → 299 |
| 14 / 16 (88%) | 26 (10%) | bursts4 | 57% [50%, 65%] | -1.3% [-1.7%, -1.0%] | -1.5% [-2.1%, -1.2%] | 1010 → 1391 |
| 14 / 16 (88%) | 64 (25%) | poisson | 38% [38%, 38%] | -0.5% [-0.5%, -0.5%] | -0.5% [-0.5%, -0.5%] | 264 → 302 |
| 14 / 16 (88%) | 64 (25%) | bursts4 | 57% [50%, 65%] | -2.2% [-2.9%, -1.7%] | -2.7% [-3.8%, -2.0%] | 1010 → 1385 |
| 14 / 16 (88%) | 128 (50%) | poisson | 38% [38%, 38%] | -0.8% [-0.8%, -0.8%] | -0.8% [-0.8%, -0.8%] | 264 → 299 |
| 14 / 16 (88%) | 128 (50%) | bursts4 | 57% [50%, 65%] | -3.5% [-4.9%, -2.6%] | -4.1% [-5.7%, -3.2%] | 1010 → 1377 |
| 16 / 16 (100%) | 26 (10%) | poisson | 91% [87%, 94%] | -2.3% [-2.5%, -2.1%] | -3.0% [-3.2%, -2.8%] | 1236 → 2179 |
| 16 / 16 (100%) | 26 (10%) | bursts4 | 89% [85%, 92%] | -2.8% [-3.1%, -2.2%] | -4.1% [-4.5%, -3.4%] | 3627 → 4205 |
| 16 / 16 (100%) | 64 (25%) | poisson | 91% [87%, 94%] | -4.0% [-4.2%, -3.6%] | -4.8% [-5.4%, -4.5%] | 1236 → 2195 |
| 16 / 16 (100%) | 64 (25%) | bursts4 | 89% [85%, 92%] | -4.8% [-5.6%, -4.1%] | -6.9% [-7.7%, -5.8%] | 3627 → 4279 |
| 16 / 16 (100%) | 128 (50%) | poisson | 91% [87%, 94%] | -6.2% [-6.4%, -6.1%] | -7.7% [-8.4%, -7.2%] | 1236 → 2200 |
| 16 / 16 (100%) | 128 (50%) | bursts4 | 89% [85%, 92%] | -7.5% [-8.0%, -6.6%] | -10.3% [-11.8%, -8.4%] | 3627 → 4241 |

- steps with waiting: share of decode steps at which more requests were ready than could run (the only steps where admission can choose). At 100% utilization or more the queue keeps growing with the number of requests, so those rows depend on the workload size.
- Page-ins per output token over the replayed layers; SGLang's LRU residency; offline counts.
