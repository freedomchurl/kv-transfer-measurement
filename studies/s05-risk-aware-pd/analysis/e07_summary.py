"""Summarize e07 (M3) from its raw client log: mean KV transfer time per configuration, transfer size and clients.

Mean transfer time = NIXL xfer_time_seconds_sum / count of the decode server's histogram delta for the cell.
Run from the repo root:  uv run python studies/s05-risk-aware-pd/analysis/e07_summary.py
Writes results/s05-risk-aware-pd/e07-gpu-direct/summary.json.
"""
import json
import subprocess
from pathlib import Path

D = Path("results/s05-risk-aware-pd/e07-gpu-direct")
CONF = {"bothvis": "both GPUs visible, GPU buffers, UCX defaults",
        "bothvis_ipc": "both GPUs visible, GPU buffers, UCX_TLS=cuda_copy,cuda_ipc,sm,self,tcp"}
rows = []
for line in (D / "raw/e07/load.jsonl").read_text().splitlines():
    r = json.loads(line)
    if r["kind"] != "cell" or r["label"] not in CONF:
        continue
    x = r["nixl"]
    n = x["vllm:nixl_xfer_time_seconds_count"]
    rows.append(dict(label=r["label"], config=CONF[r["label"]], k=r["k"], transfers=int(n),
                     kv_mb=round(x["vllm:nixl_bytes_transferred_sum"] / x["vllm:nixl_bytes_transferred_count"] / 1e6, 1),
                     xfer_avg_ms=round(1000 * x["vllm:nixl_xfer_time_seconds_sum"] / n, 1)))
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
(D / "summary.json").write_text(json.dumps(dict(
    purpose="e07 (machine M3): mean transfer time by configuration, size and clients, from raw/e07/load.jsonl",
    pod="RunPod secure 2x A40, $1.18/h, terminated", env="vllm 0.34.0 (raw/e07/env.txt)", data_path="tcp/eth0 in both configurations (UCX protocol log)",
    script="studies/s05-risk-aware-pd/analysis/e07_summary.py", commit=commit, rows=rows), indent=1) + "\n")
for r in rows:
    print(r["label"], r["kv_mb"], r["k"], r["xfer_avg_ms"])
