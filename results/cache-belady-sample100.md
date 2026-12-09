# Cache side: Belady vs LRU under the same FIFO schedule

All requests ready at the start, FIFO, fixed concurrency `batch`. Both policies keep Paged Experts' constraints (K slots per layer, waves, no bypass). Belady evicts the expert used farthest in the future; it sees future routes, like the scheduling Oracles. The last column is the best scheduling Oracle on the same setting (admission, window = all waiting requests, LRU).

| K (K/E) | batch | LRU page-ins / token | Belady | Belady vs LRU | LRU hit rate | Belady hit rate | admission Oracle (all) vs FIFO |
|---|---:|---:|---:|---:|---:|---:|---:|
| 26 (10%) | 1 | 93.1 | 56.2 | -39.7% | 61.2% | 76.6% | - |
| 26 (10%) | 4 | 129.3 | 111.0 | -14.2% | 43.8% | 52.0% | -10.1% |
| 26 (10%) | 8 | 150.6 | 125.9 | -16.4% | 27.8% | 41.9% | -11.1% |
| 26 (10%) | 16 | 142.8 | 134.0 | -6.2% | 20.6% | 26.1% | - |
| 64 (25%) | 1 | 44.7 | 22.0 | -50.8% | 81.4% | 90.8% | - |
| 64 (25%) | 4 | 72.4 | 39.0 | -46.2% | 69.0% | 83.4% | -14.4% |
| 64 (25%) | 8 | 83.0 | 53.6 | -35.5% | 62.9% | 76.4% | -16.0% |
| 64 (25%) | 16 | 90.7 | 79.0 | -12.9% | 54.0% | 61.5% | - |
| 128 (50%) | 1 | 14.5 | 6.2 | -56.9% | 94.0% | 97.4% | - |
| 128 (50%) | 4 | 26.4 | 10.7 | -59.4% | 88.8% | 95.5% | -23.4% |
| 128 (50%) | 8 | 33.2 | 14.3 | -56.9% | 85.6% | 93.8% | -27.5% |
| 128 (50%) | 16 | 37.5 | 19.0 | -49.4% | 82.7% | 91.5% | - |

- page-ins / token: host-to-device expert copies over all routed layers, per output token.
- Both references see the future; neither is deployable. Offline counts only.
