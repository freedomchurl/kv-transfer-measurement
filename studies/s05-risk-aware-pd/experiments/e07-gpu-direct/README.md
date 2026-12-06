# e07 · Attempt at a GPU-direct same-host KV transfer (2026-11-30)

RunPod secure 2× A40 at $1.18/h (user-approved; no community stock). Pod terminated. vLLM 0.34.0, NIXL, Qwen2.5-7B.
Idea: e05 hid the peer GPU with `CUDA_VISIBLE_DEVICES`, so UCX could not open the peer's memory. Here both servers see both GPUs (prefill `0,1`, decode `1,0`), with GPU-resident KV buffers, once with UCX defaults and once with `UCX_TLS=cuda_copy,cuda_ipc,sm,self,tcp`.
Results: `results/s05-risk-aware-pd/e07-gpu-direct/raw/e07/` (`load.jsonl`, server logs).

## Result: still TCP
- UCX protocol info in both runs: data over `tcp/eth0` with `cuda_copy` staging, exactly as in e05. Single-transfer time 278–286 ms for 136 MB (about 0.48 GB/s).
- The UCX bundled in the pip NIXL wheel **does contain `cuda_ipc`** (`libuct_cuda.so` exports `cuda_copy` and `cuda_ipc`) **and `ib_mlx5`** modules. `cuda_ipc` was simply not selected for NIXL's transfers, even when requested. Likely cause (not verified): NIXL moves data with UCX remote-memory-access operations, which `cuda_ipc` does not serve. Getting a GPU-direct same-host path would need changes inside NIXL/UCX usage, not a configuration switch.
- Consequence: **a fast path cannot be measured on a single rented multi-GPU pod with this stack.** It needs real RDMA devices between nodes (`mlx5`), where the bundled `ib_mlx5` module should apply.

## By-product: e05's concurrency result replicates
136 MB transfers, forced-transport run: average 278 → 345 → 562 → 956 ms at 1/2/4/8 clients (e05: 279 → 339 → 562 → 953). At 16 clients the average is 893 ms: prefill serialization limits how many transfers overlap.
P/D TTFT p90 ÷ p50 at 2 clients: 1.49 here (826 / 1,232 ms), against 1.02 colocated (637 / 651 ms).
On this TCP-class path P/D is slower than colocated at every concurrency level (for example 2,224 vs 1,116 ms p50 at 8 clients).
