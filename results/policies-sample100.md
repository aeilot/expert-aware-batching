# Replacement policies under Paged Experts' K slots

Shuffled requests (seed 0): the first 20 build the hot-expert profile, the next 80 are evaluated (512 decode tokens each), FIFO with all requests ready. Every policy keeps K slots per layer.

- **lru**: SGLang today. **pin_lru**: K/3 slots pinned to profiled hot experts, LRU on the rest.
- **diffmoe**: Diff-MoE (SC '25) with K/3 pinned, 2K/3 by priority score, bypass for cold experts. **diffmoe_nopin**: the same without pinning.
- **belady** / **belady_bypass**: clairvoyant bounds without / with bypass.
- Gap closed: share of the LRU-to-Belady gap a policy recovers, against the bound for its class (belady for no-bypass policies, belady_bypass for bypass policies).

| K (K/E) | batch | lru | pin_lru | diffmoe_nopin | diffmoe | belady | belady_bypass | gap closed: pin_lru / diffmoe_nopin / diffmoe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 26 (10%) | 1 | 93.4 | 100.8 (+8%) | 101.3 (+8%) | 100.4 (+7%) | 56.3 (-40%) | 54.1 (-42%) | -20% / -20% / -18% |
| 26 (10%) | 4 | 130.0 | 137.3 (+6%) | 125.2 (-4%) | 129.7 (-0%) | 111.6 (-14%) | 87.9 (-32%) | -40% / 12% / 1% |
| 26 (10%) | 16 | 143.2 | 138.8 (-3%) | 137.2 (-4%) | 135.2 (-6%) | 134.5 (-6%) | 125.2 (-13%) | 51% / 33% / 45% |
| 64 (25%) | 1 | 44.6 | 50.4 (+13%) | 83.0 (+86%) | 74.8 (+68%) | 22.0 (-51%) | 21.7 (-51%) | -25% / -167% / -131% |
| 64 (25%) | 4 | 72.9 | 75.6 (+4%) | 72.8 (-0%) | 73.2 (+0%) | 39.3 (-46%) | 37.5 (-49%) | -8% / 0% / -1% |
| 64 (25%) | 16 | 91.6 | 92.1 (+1%) | 88.0 (-4%) | 88.1 (-4%) | 80.9 (-12%) | 61.6 (-33%) | -6% / 12% / 12% |
| 128 (50%) | 1 | 14.6 | 16.1 (+11%) | 53.0 (+264%) | 43.1 (+196%) | 6.3 (-57%) | 6.2 (-57%) | -19% / -462% / -344% |
| 128 (50%) | 4 | 26.6 | 28.1 (+5%) | 46.4 (+75%) | 40.8 (+53%) | 10.8 (-59%) | 10.7 (-60%) | -9% / -124% / -89% |
| 128 (50%) | 16 | 38.1 | 38.1 (+0%) | 35.8 (-6%) | 35.6 (-7%) | 19.3 (-49%) | 18.0 (-53%) | -0% / 12% / 12% |

Values: page-ins per output token over all routed layers (in parentheses: vs lru). Bypassed experts count as page-ins: they are copied for one step. Offline counts only.
