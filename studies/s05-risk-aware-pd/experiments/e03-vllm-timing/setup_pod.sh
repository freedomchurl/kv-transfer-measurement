#!/usr/bin/env bash
# Run on the pod. Installs vLLM + NIXL and fetches the official P/D proxy for the installed version.
set -euo pipefail
cd /workspace
python -m pip install -q --upgrade pip
python -m pip install -q vllm nixl aiohttp httpx 2>&1 | tail -3
V=$(python -c "import vllm; print(vllm.__version__)")
echo "vllm $V"
python -c "import nixl; print('nixl ok')" || echo "nixl import failed"
rm -rf vllm-src && git clone -q --depth 1 --branch "v$V" https://github.com/vllm-project/vllm.git vllm-src || git clone -q --depth 1 https://github.com/vllm-project/vllm.git vllm-src
find vllm-src -name 'toy_proxy_server.py' | head -3
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
