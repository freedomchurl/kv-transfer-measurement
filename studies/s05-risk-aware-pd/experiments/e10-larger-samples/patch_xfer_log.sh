#!/usr/bin/env bash
# Adds one line per completed NIXL transfer (duration, bytes, wall time) to $XFER_LOG.
# vLLM's Prometheus histogram for transfer time has buckets too coarse to give per-request values.
set -euo pipefail
F=/workspace/venv/lib/python3.12/site-packages/vllm/distributed/kv_transfer/kv_connector/v1/nixl/stats.py
grep -q "XFER_LOG" "$F" && { echo "already patched"; exit 0; }
python3 - "$F" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
a = 'self.data["bytes_transferred"].append(res.totalBytes)'
assert s.count(a) == 1
ind = s[:s.index(a)].rsplit("\n", 1)[1]
s = s.replace(a, a + "\n" + ind + "import os as _os, json as _json, time as _time\n" + ind +
    'open(_os.environ.get("XFER_LOG", "/workspace/results/xfer.jsonl"), "a").write(_json.dumps({"t": _time.time(), "dur_s": res.xferDuration / 1e6, "bytes": res.totalBytes}) + "\\n")')
open(p, "w").write(s)
print("patched")
PY
