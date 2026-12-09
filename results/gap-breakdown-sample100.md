# Where Belady beats LRU: page-ins by reuse kind

80 held-out requests (seed 0), FIFO, every 4th routed layer. Each column: share of the LRU-to-Belady page-in gap from that reuse kind (negative: Belady pages in more of that kind). LRU column: share of LRU's own page-ins.

## batch 1, K=26 (10%)

LRU 2.61 page-ins per token-layer; Belady saves 39%, Belady with bypass 41%.

| reuse kind | share of LRU page-ins | share of Belady gap | share of Belady+bypass gap |
|---|---:|---:|---:|
| first use | 0% | 0% | 0% |
| same request, gap 1-4 | 0% | 0% | 0% |
| same request, gap 5-16 | 33% | 76% | 74% |
| same request, gap 17-64 | 39% | 22% | 24% |
| same request, gap >64 | 15% | 0% | 0% |
| cross request | 14% | 2% | 2% |

## batch 1, K=64 (25%)

LRU 1.32 page-ins per token-layer; Belady saves 51%, Belady with bypass 51%.

| reuse kind | share of LRU page-ins | share of Belady gap | share of Belady+bypass gap |
|---|---:|---:|---:|
| first use | 0% | 0% | 0% |
| same request, gap 1-4 | 0% | 0% | 0% |
| same request, gap 5-16 | 0% | 0% | 0% |
| same request, gap 17-64 | 45% | 79% | 78% |
| same request, gap >64 | 29% | 12% | 12% |
| cross request | 26% | 9% | 9% |

## batch 1, K=128 (50%)

LRU 0.45 page-ins per token-layer; Belady saves 57%, Belady with bypass 58%.

| reuse kind | share of LRU page-ins | share of Belady gap | share of Belady+bypass gap |
|---|---:|---:|---:|
| first use | 1% | 0% | 0% |
| same request, gap 1-4 | 0% | 0% | 0% |
| same request, gap 5-16 | 0% | 0% | 0% |
| same request, gap 17-64 | 1% | 1% | 1% |
| same request, gap >64 | 40% | 56% | 56% |
| cross request | 58% | 43% | 43% |

## batch 4, K=26 (10%)

LRU 3.49 page-ins per token-layer; Belady saves 13%, Belady with bypass 32%.

| reuse kind | share of LRU page-ins | share of Belady gap | share of Belady+bypass gap |
|---|---:|---:|---:|
| first use | 0% | 0% | 0% |
| same request, gap 1-4 | 24% | 65% | 62% |
| same request, gap 5-16 | 21% | 0% | 4% |
| same request, gap 17-64 | 9% | 0% | 0% |
| same request, gap >64 | 1% | 0% | 0% |
| cross request | 44% | 34% | 34% |

## batch 4, K=64 (25%)

LRU 2.07 page-ins per token-layer; Belady saves 45%, Belady with bypass 48%.

| reuse kind | share of LRU page-ins | share of Belady gap | share of Belady+bypass gap |
|---|---:|---:|---:|
| first use | 0% | 0% | 0% |
| same request, gap 1-4 | 1% | 1% | 1% |
| same request, gap 5-16 | 32% | 53% | 52% |
| same request, gap 17-64 | 15% | 0% | 1% |
| same request, gap >64 | 2% | 0% | 0% |
| cross request | 50% | 46% | 46% |

## batch 4, K=128 (50%)

LRU 0.81 page-ins per token-layer; Belady saves 59%, Belady with bypass 60%.

| reuse kind | share of LRU page-ins | share of Belady gap | share of Belady+bypass gap |
|---|---:|---:|---:|
| first use | 1% | 0% | 0% |
| same request, gap 1-4 | 0% | 0% | 0% |
| same request, gap 5-16 | 4% | 7% | 7% |
| same request, gap 17-64 | 34% | 40% | 40% |
| same request, gap >64 | 6% | 0% | 0% |
| cross request | 55% | 52% | 52% |

## batch 16, K=26 (10%)

LRU 3.71 page-ins per token-layer; Belady saves 5%, Belady with bypass 12%.

| reuse kind | share of LRU page-ins | share of Belady gap | share of Belady+bypass gap |
|---|---:|---:|---:|
| first use | 0% | 0% | 0% |
| same request, gap 1-4 | 39% | 58% | 62% |
| same request, gap 5-16 | 5% | 0% | 0% |
| same request, gap 17-64 | 1% | 0% | 0% |
| same request, gap >64 | 0% | 0% | 0% |
| cross request | 56% | 42% | 38% |

## batch 16, K=64 (25%)

LRU 2.49 page-ins per token-layer; Belady saves 12%, Belady with bypass 32%.

| reuse kind | share of LRU page-ins | share of Belady gap | share of Belady+bypass gap |
|---|---:|---:|---:|
| first use | 0% | 0% | 0% |
| same request, gap 1-4 | 28% | 62% | 50% |
| same request, gap 5-16 | 7% | 0% | 0% |
| same request, gap 17-64 | 1% | 0% | 0% |
| same request, gap >64 | 0% | 0% | 0% |
| cross request | 63% | 38% | 50% |

## batch 16, K=128 (50%)

LRU 1.11 page-ins per token-layer; Belady saves 48%, Belady with bypass 52%.

| reuse kind | share of LRU page-ins | share of Belady gap | share of Belady+bypass gap |
|---|---:|---:|---:|
| first use | 0% | 0% | 0% |
| same request, gap 1-4 | 8% | 17% | 16% |
| same request, gap 5-16 | 16% | 12% | 13% |
| same request, gap 17-64 | 2% | 0% | 0% |
| same request, gap >64 | 0% | 0% | 0% |
| cross request | 73% | 71% | 71% |
