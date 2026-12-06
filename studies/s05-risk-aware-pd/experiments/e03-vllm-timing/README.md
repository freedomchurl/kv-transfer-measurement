# e03 · Which timing contract does vLLM P/D follow? (2026-11-30)

RunPod 2× RTX 3090 community ($0.44/h total, about 1.2 h, about USD 0.5; pod terminated).
vLLM 0.34.0, torch 2.14.0+cu130, NIXL connector (producer/consumer roles as in vLLM's `run_accuracy_test.sh`), the official `toy_proxy_server.py` at the same version. Model Qwen/Qwen2.5-1.5B-Instruct, greedy, 32 output tokens, 12 unique prompts per size, prefix caching off.
Scripts: `setup_pod.sh` (superseded on the pod by a uv Python 3.12 venv, see `run_all.sh`), `run_all.sh`, `measure.py`. Results: `results/s05-risk-aware-pd/e03-vllm-timing/` (`summary.json`, raw logs and `timing.jsonl`).
GPUs share a PCIe NUMA node, no NVLink. These are calibration measurements for the DES, not headline paper numbers.

## Code finding
The official proxy sends the request to the prefill server with `max_tokens=1` and `stream=False`, **discards** that token, then streams the client response from the decode server after it has pulled the KV cache. By construction, the client's first token waits for the transfer: contract **T1**.

## Measured (client-side, median of 12)
| Prompt (words) | Colocated TTFT | P/D TTFT | P/D − colocated | P/D token1→2 gap | P/D later gap |
|---|---|---|---|---|---|
| 200 | 33 ms | 75 ms | +42 ms | 12.0 ms | 12.5 ms |
| 1,500 | 98 ms | 246 ms | +149 ms | 11.5 ms | 12.1 ms |
| 6,000 | 411 ms | 864 ms | +453 ms | 10.0 ms | 12.0 ms |

Decode-side NIXL metrics in the same runs: 1,500-word window avg 36 ms (P90 103 ms) for 16.5 MB per transfer; 6,000-word window avg 205 ms (P90 422 ms) for 96.8 MB. vLLM logged that without an IMEX channel, same-host NIXL transfers lose NVLink and fall back to RDMA or TCP, which explains the low throughput (about 0.5 GB/s) and the wide P90/avg ratio.

## Conclusion
- **vLLM P/D with the official proxy follows T1.** The P/D penalty lands entirely in TTFT and grows with KV size. The token-1→2 gap equals the steady decode gap (about 12 ms), so none of the transfer shows up there.
- ~~The transfer time is itself variable (P90 about 2–3× the average) even on one host.~~ **Corrected by e04 (2026-11-30)**: those log windows mixed prompt sizes. Per size and without contention, the transfer time is stable (p10–p90 within about ±5%).
- For I-1, the headline metric stays **joint TTFT + TPOT** under T1. T2 remains a design alternative (a proxy that streams the prefill token first); e02 showed it removes RAPD's TTFT benefit and moves the cost into a first-gap stall.
- The TTFT increase (+453 ms at 6,000 words) exceeds the average transfer (205 ms): the rest is the second HTTP hop, decode-side scheduling and the first decode step. The DES should model this fixed + size-dependent P/D overhead, not transfer alone.

## Failures (kept)
- First attempt: FlashInfer sampler JIT failed (pod image nvcc 12.4 vs torch cu130). Fixed with `VLLM_USE_FLASHINFER_SAMPLER=0`. Logs in `raw/e03-failed-flashinfer/`.
- Proxy readiness was first checked on `/v1/models`, which the toy proxy lacks; switched to `/healthcheck`.
- `UCX_TLS=tcp` run: NIXL backend failed to initialise (`NIXL_ERR_BACKEND`); not measured. The default run already used a slow fallback path.
