# Expert overlap within and between requests: DeepSeek-V4-Flash-w8a8-mtp

100 requests; windows of 16 tokens; per routed layer (40 layers), 256 experts, top-6. A window uses 40.9 distinct experts per layer on average, so two unrelated windows would share 16% by chance.

| Coverage of a request's window by | share |
|---|---:|
| its own previous window (intra-request reuse) | 51.4% |
| another request's window, same task | 31.1% |
| another request's window, different task | 23.9% |
| chance (uniform routing) | 16.0% |

| Group of B requests | union / (B x one request), random group | same-task group |
|---|---:|---:|
| B=2 | 0.91 | 0.90 |
| B=4 | 0.72 | 0.73 |
| B=8 | 0.51 | 0.51 |

A request mostly reuses its own experts; other requests, even of the same task, share far less. Groups of requests use nearly as many experts whether they are chosen at random or by task, so regrouping has little to work with.
