#!/usr/bin/env bash
# Run on the pod (2 GPUs). Colocated baseline, then 1P1D with the official vLLM toy proxy (NIXL),
# with default UCX transports and with UCX_TLS=tcp (slower transfer path).
set -uo pipefail
cd /workspace
export PATH=/workspace/venv/bin:$PATH   # vLLM 0.34 needs Python 3.12 (uv venv)
# The pod image ships CUDA 12.4 nvcc while torch is cu130: FlashInfer JIT of the sampler fails, so use the PyTorch sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
OUT=/workspace/results/e03; mkdir -p $OUT
PROXY=vllm-src/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py; [ -n "$PROXY" ] || PROXY=$(find vllm-src -name toy_proxy_server.py | head -1)
echo "proxy: $PROXY" | tee $OUT/env.txt
python -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__)" | tee -a $OUT/env.txt
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $OUT/env.txt
nvidia-smi topo -m | tee -a $OUT/env.txt
COMMON="--max-model-len 16384 --gpu-memory-utilization 0.85 --enforce-eager --no-enable-prefix-caching"
wait_up() { for i in $(seq 1 180); do curl -sf localhost:$1/v1/models >/dev/null && return 0; sleep 2; done; return 1; }
wait_proxy() { for i in $(seq 1 60); do curl -sf localhost:$1/healthcheck >/dev/null && return 0; sleep 1; done; return 1; }  # toy proxy has no /v1/models
killall_v() { pkill -f "vllm serve" ; pkill -f toy_proxy_server; sleep 5; }

# 1) colocated (skipped when SKIP_COLO=1)
if [ "${SKIP_COLO:-0}" != 1 ]; then
CUDA_VISIBLE_DEVICES=0 vllm serve $MODEL --port 8100 $COMMON > $OUT/colo.log 2>&1 &
wait_up 8100 && python measure.py --url http://localhost:8100 --model $MODEL --label colocated --out $OUT/timing.jsonl
killall_v
fi

run_pd() { # $1 label, $2 UCX_TLS value or "default"
  if [ "${2:-default}" = default ]; then unset UCX_TLS; else export UCX_TLS=$2; fi
  KVP='{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'   # roles as in vLLM's run_accuracy_test.sh
  KVD='{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
  CUDA_VISIBLE_DEVICES=0 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=5559 vllm serve $MODEL --port 8100 $COMMON --kv-transfer-config "$KVP" > $OUT/$1_prefill.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=5659 vllm serve $MODEL --port 8200 $COMMON --kv-transfer-config "$KVD" > $OUT/$1_decode.log 2>&1 &
  wait_up 8100 && wait_up 8200 || { echo "PD servers failed ($1)"; tail -30 $OUT/$1_*.log; killall_v; return 1; }
  python $PROXY --port 8000 --prefiller-hosts localhost --prefiller-ports 8100 --decoder-hosts localhost --decoder-ports 8200 > $OUT/$1_proxy.log 2>&1 &
  wait_proxy 8000 || { echo "proxy failed"; tail -30 $OUT/$1_proxy.log; killall_v; return 1; }
  python measure.py --url http://localhost:8000 --model $MODEL --label $1 --out $OUT/timing.jsonl
  curl -s localhost:8200/metrics | grep -iE 'nixl|kv_transfer|kv_connector' > $OUT/$1_decode_metrics.txt
  killall_v
}
run_pd pd_default default
run_pd pd_tcp tcp
unset UCX_TLS
echo E03_DONE | tee $OUT/done.txt
