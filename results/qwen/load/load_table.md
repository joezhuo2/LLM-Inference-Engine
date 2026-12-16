Engine runs measured 2026-12-16 at commit 73e070b on NVIDIA GeForce RTX 5060 Laptop GPU.

SLO: TTFT at most 500 ms and TPOT at most 50 ms; goodput is the requests per second that meet both.

| system | QPS | output tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | SLO met | goodput req/s | preemptions | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| engine + graphs, budget 512 | 1 | 165 | 52 | 107 | 16.6 | 19.4 | 100% | 1.12 | 0 | 3 |
| engine + graphs, budget 512 | 2 | 320 | 56 | 125 | 17.7 | 21.6 | 100% | 2.18 | 0 | 3 |
| engine + graphs, budget 512 | 3 | 465 | 61 | 727 | 19.6 | 23.5 | 93% | 2.95 | 0 | 3 |
| engine + graphs, budget 512 | 4 | 588 | 82 | 1661 | 20.1 | 23.1 | 73% | 2.93 | 0 | 3 |
| engine + graphs, budget 512 | 5 | 632 | 749 | 3780 | 20.7 | 24.1 | 41% | 1.80 | 0 | 3 |
| engine + graphs, budget 512 | 6 | 637 | 1933 | 7003 | 20.8 | 24.4 | 24% | 1.05 | 0 | 3 |
| engine + graphs, budget 512 | 8 | 687 | 3256 | 9371 | 20.3 | 22.5 | 23% | 1.09 | 0 | 3 |
