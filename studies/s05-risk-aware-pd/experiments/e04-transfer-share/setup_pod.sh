#!/usr/bin/env bash
# Run on the pod. vLLM needs Python 3.12 here; pip on the image's Python 3.11 stalls in the resolver (see e03).
set -uo pipefail
cd /workspace
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
export PATH=$HOME/.local/bin:$PATH
uv venv -q --python 3.12 venv
uv pip install -q --python venv/bin/python vllm nixl aiohttp httpx > setup.log 2>&1
echo "uv exit $?" >> setup.log
venv/bin/python -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__)" >> setup.log 2>&1
V=$(venv/bin/python -c "import vllm;print(vllm.__version__)" 2>/dev/null)
git clone -q --depth 1 --branch "v$V" https://github.com/vllm-project/vllm.git vllm-src 2>>setup.log
# Can this container shape traffic? (needs NET_ADMIN; informational only)
(tc qdisc add dev lo root netem delay 1ms 2>&1 && tc qdisc del dev lo root 2>&1 && echo "netem: available") >> setup.log 2>&1 || echo "netem: not available" >> setup.log
echo SETUP_DONE >> setup.log
