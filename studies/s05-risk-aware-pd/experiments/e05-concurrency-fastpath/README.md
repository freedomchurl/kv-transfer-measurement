# e05 · KV transfer under concurrency, and an attempted fast path (2026-11-30)

RunPod secure 2× A40 48 GB at $1.18/h (user-approved; community had no 2-GPU stock). Pod terminated.
vLLM 0.34.0, NIXL connector, official toy proxy, Qwen2.5-7B, same host. Closed-loop load with k = 1/2/4/8 concurrent clients, 24 unique requests per cell, prompts of 2,353 and 7,081 tokens, 16 output tokens.
Results: `results/s05-risk-aware-pd/e05-concurrency-fastpath/summary.json`, raw `load.jsonl` and server logs.

## 1. Fast path: not obtained
Three configurations: NIXL defaults, `kv_buffer_device=cuda`, and cuda buffers with `UCX_TLS=cuda_copy,cuda_ipc,sm,self,tcp`.
UCX protocol info in every decode log shows the data moving over **`tcp/eth0` with `cuda_copy` staging**. ~~The pip NIXL/UCX build exposes no `cuda_ipc`~~ (correction 2026-12-02: e07 found that the bundled UCX does contain `cuda_ipc` and `ib_mlx5`; they were not selected for NIXL's transfers. The `transport` note in `summary.json` predates this and is superseded.), and the host has no RDMA NIC, so there is no GPU-direct or RDMA path here. Single-transfer throughput stayed at 0.42–0.50 GB/s in all three.
**Consequence: nothing in e03–e05 measures NVLink or RDMA.** That needs RDMA hardware (an Instant Cluster) or a UCX build with `cuda_ipc`.

## 2. Concurrency: transfers slow each other down and TTFT spreads
Default configuration, 2,353-token prompts (KV 136 MB):

| Concurrent clients | Transfer avg | Per-transfer throughput | P/D TTFT p50 / p90 | p90 ÷ p50 | Colocated TTFT p50 / p90 | p90 ÷ p50 |
|---|---|---|---|---|---|---|
| 1 | 279 ms | 0.49 GB/s | 741 / 761 ms | 1.03 | 345 / 347 ms | 1.01 |
| 2 | 339 ms | 0.40 GB/s | 815 / 1,216 ms | 1.49 | 622 / 640 ms | 1.03 |
| 4 | 562 ms | 0.24 GB/s | 1,226 / 1,684 ms | 1.37 | 973 / 1,082 ms | 1.11 |
| 8 | 953 ms | 0.14 GB/s | 2,421 / 3,445 ms | 1.42 | 1,102 / 1,967 ms | 1.78 |

7,081-token prompts (KV 403 MB): transfer avg 807 → 1,058 → 1,507 → 1,171 ms for k = 1/2/4/8; P/D TTFT p50 2,014 → 2,607 → 3,664 → 7,430 ms.

- **Transfer time grows with concurrency**: 3.4× at k = 8 for 136 MB transfers. Growth is sub-linear in k, so "(1 + n)× per concurrent transfer" in the DES is too pessimistic; transfers overlap only partly because prefill serializes them.
- **A TTFT tail appears with concurrency.** Uncontended, p90 ÷ p50 is 1.03. At k = 2 and 4 the P/D ratio is 1.49 and 1.37 while colocated stays at 1.03 and 1.11: the extra spread comes from the P/D path (transfer overlap and decode-side scheduling), not from prefill batching. At k = 8 compute queueing dominates both.
- The NIXL histogram has coarse buckets (…300, 500, 750, 1,000, 5,000 ms), so per-request transfer quantiles are only bucket bounds. Per-request transfer times need a finer source (connector logging) in the next run.
- `kv_buffer_device=cuda` was somewhat better under load (k = 8: 627 ms vs 953 ms), forcing UCX transports was worse.

## Reading for I-1
- The tail premise gets its first real support: **on a TCP-class path, concurrency creates transfer-time growth and a TTFT tail that colocated serving does not show at the same load.**
- It is contention-driven and load-dependent (N3-like), not random link jitter.
- Whether the same holds on RDMA/NVLink is unmeasured. See hub `docs/llm-serving/rapd-fast-links.md` for the arithmetic and the Instant Cluster quote.
