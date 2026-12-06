# e10 · Larger samples for the key cells on a fresh machine (2026-12-01)

RunPod secure 2× A40 48 GB at $1.18/h. Pod terminated. Same stack and procedure as e09, with 30 requests per prompt size and 48 per concurrency cell.
Results: `results/s05-risk-aware-pd/e10-larger-samples/summary.json`, raw logs and per-transfer logs.

## Transfer share (30 requests per size)
| Model | Tokens | Colocated TTFT | P/D TTFT (p10–p90) | Transfer | Share | Other overhead |
|---|---|---|---|---|---|---|
| 7B | 598 | 121 ms | 297 ms (286–306) | 73 ms | 25% | 103 ms |
| 7B | 2,353 | 370 ms | 755 ms (745–818) | 280 ms | 37% | 105 ms |
| 7B | 7,081 | 1,092 ms | 2,062 ms (2,016–2,139) | 829 ms | 40% | 141 ms |
| 14B | 598 | 211 ms | 662 ms (631–698) | 325 ms | 49% | 127 ms |
| 14B | 2,353 | 688 ms | 2,016 ms (1,983–2,090) | 1,205 ms | 60% | 123 ms |
| 14B | 7,081 | 2,118 ms | 5,891 ms (5,770–5,983) | 3,599 ms | 61% | 175 ms |

Throughput was 0.48–0.49 GB/s for 7B and 0.38–0.39 GB/s for 14B on this machine.

## Concurrency (48 requests per cell, 2,353-token prompts)
| Model | Clients | Transfer min / p50 / p90 / max | CV | Corr. with overlap | CV after ÷ overlap | P/D TTFT p90 ÷ p50 | Colocated p90 ÷ p50 |
|---|---|---|---|---|---|---|---|
| 7B | 1 | 260 / 277 / 293 / 305 ms | 0.04 | — | 0.04 | 1.03 | 1.01 |
| 7B | 2 | 270 / 317 / 490 / 637 ms | 0.25 | 0.71 | 0.14 | 1.37 | 1.02 |
| 7B | 4 | 278 / 463 / 740 / 1,025 ms | 0.37 | 0.58 | 0.26 | 1.52 | 1.22 |
| 7B | 8 | 320 / 842 / 1,423 / 1,717 ms | 0.44 | 0.74 | 0.29 | 1.34 | 1.26 |
| 14B | 1 | 1.13 / 1.20 / 1.34 / 1.42 s | 0.06 | — | 0.06 | 1.07 | 1.01 |
| 14B | 2 | 1.93 / 2.37 / 2.59 / 2.83 s | 0.08 | −0.51 | 0.09 | 1.07 | 1.00 |
| 14B | 4 | 1.25 / 3.83 / 5.68 / 6.70 s | 0.39 | 0.56 | 0.31 | 1.44 | 1.10 |
| 14B | 8 | 1.38 / 7.30 / 12.2 / 13.8 s | 0.45 | 0.38 | 0.40 | 1.59 | 1.26 |

## Reading
- The larger samples **confirm e09's pattern**: stable alone (CV 0.04–0.06), wide under concurrency (CV 0.25–0.45), with overlap explaining part (correlation 0.56–0.74 where the spread is large for 7B, 0.38–0.56 for 14B) and a CV of 0.14–0.40 remaining.
- 7B mean transfer times (277 / 347 / 509 / 864 ms) agree with e05 and e07 (279 / 339 / 562 / 953 ms). The e09 machine (342 / 535 / 802 / 1,626 ms) was the slow outlier.
- Across all same-host runs: transfer share 19–49% (1.5B), 25–48% (7B), 49–63% (14B); other P/D overhead 36–175 ms.
