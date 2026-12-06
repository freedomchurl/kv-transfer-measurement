# e04 · Real transfer share of P/D TTFT, 1.5B vs 7B (2026-11-30)

RunPod secure 2× A40 48 GB at $1.18/h (community had no 2-GPU stock; secure approved by the user as a one-off). Pod terminated.
vLLM 0.34.0, torch 2.14.0+cu130, NIXL connector, official toy proxy. Same host, no NVLink/IMEX, so NIXL uses its slow fallback path. `netem` is not available in the container (no NET_ADMIN).
10 unique prompts per size, 32 output tokens, greedy. Results: `results/s05-risk-aware-pd/e04-transfer-share/summary.json` plus raw logs.

| Model | Prompt tokens | Colocated TTFT | P/D TTFT (p10–p90) | KV size | Transfer (avg) | Transfer share of P/D TTFT | Other P/D overhead |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 598 | 66 ms | 219 ms (195–233) | 18 MB | 42 ms | 19% | 111 ms |
| Qwen2.5-1.5B | 2,353 | 128 ms | 405 ms (364–424) | 68 MB | 158 ms | 39% | 119 ms |
| Qwen2.5-1.5B | 7,081 | 344 ms | 976 ms (953–1,031) | 202 MB | 479 ms | 49% | 153 ms |
| Qwen2.5-7B | 598 | 120 ms | 329 ms (324–332) | 36 MB | 95 ms | 29% | 114 ms |
| Qwen2.5-7B | 2,353 | 370 ms | 834 ms (826–842) | 136 MB | 349 ms | 42% | 115 ms |
| Qwen2.5-7B | 7,081 | 1,092 ms | 2,289 ms (2,256–2,365) | 403 MB | 1,055 ms | 46% | 142 ms |

## Findings
- **KV size is linear in tokens**: about 29 KB/token (1.5B) and 58 KB/token (7B), matching layers × KV heads × head_dim × 2 × fp16.
- **Transfer throughput is flat at about 0.4 GB/s** (0.38–0.43) across sizes and models on this fallback path, i.e. roughly a 3 Gbit/s effective link.
- **Transfer is 19–49% of P/D TTFT**, growing with prompt length. That is the 18–46% band where the DES (e02 v2) shows the largest RAPD gains in N2/N3. On a fast NVLink/RDMA path (tens of GB/s) the share would be a few percent, so the question matters for Ethernet/TCP-class links, cross-node or cross-site.
- **Other P/D overhead is 110–150 ms** (second HTTP hop, decode-side scheduling), nearly independent of size and model. The DES used 30 ms; recalibrate.
- **Without contention the transfer time is not variable**: p10–p90 of P/D TTFT is within about ±5% for every size. The "P90 ≈ 2–3× average" read from e03's log windows came from windows mixing prompt sizes, not from link variability. **Tail variability has to come from sharing, contention or the network; it has not been measured yet.**
- Contract T1 again: the token-1→2 gap stays at the decode step (17–28 ms), TTFT carries the transfer.

## Consequence for I-1
The premise "transfer is a large part of TTFT" holds for TCP-class links. The premise "transfer time has a tail" is still unmeasured on real hardware. The next measurement must create concurrency (several transfers at once, or two prefill senders) or a real cross-node link, and record per-request transfer times.
