# Open (arrival-driven) admission over seeds (sample100-seeds)

Offered load L (Poisson, or bursts of 4) with at most `batch` decoding, i.e. utilization L / batch; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Each seed sets the request order and the arrivals. FIFO vs the clairvoyant admission Oracle (window = batch, or the 32 oldest arrived requests; first 128 tokens). Cells: mean over seeds [min, max].

| load / batch | K (K/E) | arrivals | steps with waiting (FIFO) | Oracle w=batch vs FIFO | Oracle w=32 vs FIFO | queue wait p95: FIFO → w=32 |
|---|---|---|---:|---:|---:|---:|
| 16 / 16 (100%) | 26 (10%) | poisson | 40% [4%, 76%] | -0.4% [-2.2%, +0.1%] | -0.4% [-2.2%, +0.1%] | 204 → 300 |
| 16 / 16 (100%) | 26 (10%) | bursts4 | 55% [33%, 78%] | -1.5% [-3.9%, -0.1%] | -1.5% [-4.7%, -0.1%] | 480 → 793 |
| 16 / 16 (100%) | 64 (25%) | poisson | 40% [4%, 76%] | -0.7% [-3.7%, +0.1%] | -0.7% [-3.7%, +0.1%] | 204 → 302 |
| 16 / 16 (100%) | 64 (25%) | bursts4 | 55% [33%, 78%] | -2.5% [-6.4%, -0.3%] | -2.6% [-7.7%, -0.3%] | 480 → 796 |
| 16 / 16 (100%) | 128 (50%) | poisson | 40% [4%, 76%] | -1.0% [-5.3%, +0.3%] | -1.0% [-5.3%, +0.3%] | 204 → 292 |
| 16 / 16 (100%) | 128 (50%) | bursts4 | 55% [33%, 78%] | -3.6% [-8.9%, -0.2%] | -3.8% [-12.3%, -0.2%] | 480 → 788 |
| 16 / 8 (200%) | 26 (10%) | poisson | 89% [86%, 91%] | -3.4% [-4.9%, -2.0%] | -6.2% [-7.6%, -4.9%] | 2749 → 4097 |
| 16 / 8 (200%) | 26 (10%) | bursts4 | 87% [77%, 91%] | -3.3% [-4.3%, -1.9%] | -6.7% [-8.2%, -4.7%] | 2906 → 4327 |
| 16 / 8 (200%) | 64 (25%) | poisson | 89% [86%, 91%] | -5.5% [-7.4%, -3.7%] | -9.9% [-11.1%, -8.3%] | 2749 → 4306 |
| 16 / 8 (200%) | 64 (25%) | bursts4 | 87% [77%, 91%] | -5.4% [-6.8%, -3.0%] | -10.8% [-12.6%, -7.3%] | 2906 → 4304 |
| 16 / 8 (200%) | 128 (50%) | poisson | 89% [86%, 91%] | -9.4% [-11.8%, -7.3%] | -17.1% [-19.8%, -14.0%] | 2749 → 4111 |
| 16 / 8 (200%) | 128 (50%) | bursts4 | 87% [77%, 91%] | -9.0% [-11.8%, -4.2%] | -17.3% [-20.5%, -13.0%] | 2906 → 4260 |

- steps with waiting: share of decode steps at which more requests were ready than could run (the only steps where admission can choose). At 100% utilization or more the queue keeps growing with the number of requests, so those rows depend on the workload size.
- Page-ins per output token over the replayed layers; SGLang's LRU residency; offline counts.
