# e08 · P/D across two nodes over a WAN-class link, with per-transfer times (2026-11-30)

Two RunPod secure pods joined by global networking (private network, documented at about 100 Mbit/s):
A = RTX 4090 in US-IL-1 (prefill server, proxy, load client; also the colocated baseline), B = A40 in EU-SE-1 (decode server). USD 1.48/h together; both terminated.
vLLM 0.34.0, NIXL, official toy proxy, Qwen2.5-7B. Raw TCP between the pods measured 107 Mbit/s. UCX selected `tcp/podnet1`.
`patch_xfer_log.sh` adds one log line per completed NIXL transfer (duration, bytes), because vLLM's histogram buckets are too coarse. 12 unique requests per cell, 16 output tokens, 1/2/4 concurrent clients.
Results: `results/s05-risk-aware-pd/e08-two-node-wan/summary.json`; raw `podA/e08/load.jsonl`, `podB/e08/wan_xfer.jsonl`, server logs.

| Prompt tokens | KV | Clients | Transfer p50 / p90 / max | p90 ÷ p50 | Rate per transfer | P/D TTFT p50 | Colocated TTFT p50 | Transfer share of P/D TTFT |
|---|---|---|---|---|---|---|---|---|
| ≈ 240 | 14.7 MB | 1 | 1.31 / 1.66 / 1.66 s | 1.27 | 86 Mbit/s | 1.54 s | 35 ms | 86% |
| ≈ 240 | 14.7 MB | 2 | 2.54 / 2.88 / 2.89 s | 1.14 | 46 Mbit/s | 2.79 s | 53 ms | 91% |
| ≈ 240 | 14.7 MB | 4 | 4.99 / 5.35 / 5.39 s | 1.07 | 23 Mbit/s | 5.26 s | 92 ms | 94% |
| ≈ 580 | 35.8 MB | 1 | 3.15 / 3.54 / 3.55 s | 1.12 | 91 Mbit/s | 3.42 s | 68 ms | 92% |
| ≈ 580 | 35.2 MB | 2 | 6.17 / 6.40 / 6.59 s | 1.04 | 46 Mbit/s | 6.50 s | 118 ms | 95% |
| ≈ 580 | 35.8 MB | 4 | 12.2 / 12.5 / 12.7 s | 1.03 | 23 Mbit/s | 12.6 s | 221 ms | 97% |
| ≈ 2,350 | 136 MB | 1 | 11.8 / 12.7 / 13.0 s | 1.08 | 91 Mbit/s | 12.3 s | 234 ms | 96% |
| ≈ 2,350 | 136 MB | 2 | 22.7 / 26.1 / 30.4 s | 1.15 | 49 Mbit/s | 23.1 s | 430 ms | 98% |
| ≈ 2,350 | 136 MB | 4 | 50.5 / 64.9 / 65.1 s | 1.28 | 22 Mbit/s | 51.6 s | 673 ms | 98% |

## Findings
- **On a 100 Mbit/s link the transfer is 86–98% of P/D TTFT**, and P/D is 40–75× slower to first token than colocated serving. Disaggregation across such a link only makes sense with KV compression or for very short prompts.
- **Sharing is linear on a bandwidth-bound link.** k concurrent transfers each get 1/k of the rate (91 → 46 → 23 Mbit/s), so transfer time is k× longer. The same-host path in e05 grew sub-linearly (3.4× at 8 clients) because prefill serialization limited the overlap.
- **The per-transfer time distribution is narrow and unimodal.** p90 ÷ p50 is 1.03–1.28 in every cell; the spread comes from transfers that start or finish while fewer others are active. There is no bimodal "mostly fast, sometimes very slow" pattern.
- Consequence for routing: here the transfer time is predictable from bytes ÷ (rate ÷ number of transfers in flight). That is the case where tracking the mean and the in-flight count is enough. This matches the calibrated simulator (regime N5) and does not support the bimodal regimes (N2, N3) as a description of this path.

## Limits
One model, one pair of pods, one hour of one day; background traffic on the provider network was not controlled. 12 requests per cell give coarse percentiles.
