# e09 · Model-size axis (14B) and same-host per-transfer times (2026-11-30)

RunPod secure 2× A40 48 GB at $1.18/h (no community stock). Pod terminated. vLLM 0.34.0, NIXL, official proxy, same host (TCP path).
Models Qwen2.5-14B and Qwen2.5-7B. Per-transfer logging via `patch_xfer_log.sh`.
Results: `results/s05-risk-aware-pd/e09-model-size/summary.json`, `overlap.json` (from `analysis/overlap.py`), raw logs.

## Transfer share (10 requests per size, one client)
| Model | Tokens | Colocated TTFT | P/D TTFT | KV | Transfer | Share | Other overhead |
|---|---|---|---|---|---|---|---|
| 14B | 598 | 193 ms | 585 ms | 123 MB | 310 ms | 53% | 82 ms |
| 14B | 2,353 | 662 ms | 1,875 ms | 466 MB | 1,158 ms | 62% | 54 ms |
| 14B | 7,081 | 2,061 ms | 5,718 ms | 1,382 MB | 3,619 ms | 63% | 39 ms |
| 7B | 598 | 110 ms | 259 ms | 36 MB | 98 ms | 38% | 51 ms |
| 7B | 2,353 | 348 ms | 793 ms | 136 MB | 363 ms | 46% | 81 ms |
| 7B | 7,081 | 1,059 ms | 2,100 ms | 403 MB | 1,006 ms | 48% | 36 ms |

- **KV per token: 196–206 KB for 14B** (48 layers, 8 KV heads), 3.4× the 7B model's 58 KB. Model size raises the transfer share to 53–63%.
- Throughput is again about 0.4 GB/s.
- **Other P/D overhead was 36–82 ms on this machine**, against 110–153 ms in e04. The earlier statement "110–150 ms, independent of machine" was too strong: it does not grow with size, but it varies between machines.

## Concurrency and per-transfer times (24 requests per cell, 2,353-token prompts)
| Model | Clients | Transfer min / p50 / p90 / max | CV | Corr. with overlap | CV after ÷ overlap | P/D TTFT p90 ÷ p50 | Colocated p90 ÷ p50 |
|---|---|---|---|---|---|---|---|
| 7B | 1 | 305 / 346 / 376 / 384 ms | 0.06 | — | 0.06 | 1.03 | 1.02 |
| 7B | 2 | 315 / 609 / 696 / 754 ms | 0.28 | 0.22 | 0.28 | 1.22 | 1.03 |
| 7B | 4 | 320 / 807 / 1,158 / 1,332 ms | 0.33 | 0.74 | 0.20 | 1.23 | 1.11 |
| 7B | 8 | 455 / 1,826 / 2,416 / 2,514 ms | 0.39 | 0.77 | 0.27 | 1.35 | 1.77 |
| 14B | 1 | 1.08 / 1.17 / 1.33 / 1.39 s | 0.07 | — | 0.07 | 1.10 | 1.01 |
| 14B | 2 | 2.05 / 2.26 / 2.50 / 2.69 s | 0.07 | −0.51 | 0.09 | 1.06 | 1.00 |
| 14B | 4 | 1.22 / 3.53 / 4.91 / 6.15 s | 0.42 | 0.61 | 0.30 | 1.33 | 1.11 |
| 14B | 8 | 1.39 / 8.45 / 12.95 / 16.93 s | 0.50 | 0.15 | 0.47 | 1.45 | 1.74 |

- **On the same-host path the per-transfer spread under concurrency is wide**: coefficient of variation up to 0.5, slowest transfer 4–12× the fastest in a cell.
- **Overlap explains part of it, not all.** For 7B at 4–8 clients the duration correlates with the time-averaged overlap (0.74–0.77), yet a CV of 0.20–0.27 remains after normalizing. For 14B at 8 clients the correlation is 0.15.
- This **corrects the reading taken from e08 alone** ("narrow, unimodal, predictable"): that holds where the link is the only bottleneck. On the host-bound path transfers also compete with prefill computation and host memory, and are not predictable from the in-flight count alone.
- 7B transfer averages here (342 / 535 / 802 / 1,626 ms) are longer than in e05 and e07 (279 / 339 / 562 / 953 ms): machines of the same type differ by up to 70% under concurrency.

## Consequence
The routing conclusion is split by regime: mean + in-flight count suffices when the link is the bottleneck (WAN); the same-host case is open until the measured distribution is replayed in the simulator.
