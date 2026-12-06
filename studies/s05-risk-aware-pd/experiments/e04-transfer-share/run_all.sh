#!/usr/bin/env bash
# Run on the pod (2 GPUs). For each model: colocated, then 1P1D (NIXL + official toy proxy).
set -uo pipefail
cd /workspace
export PATH=/workspace/venv/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0      # pod image nvcc vs torch CUDA mismatch (see e03)
OUT=/workspace/results/e04; mkdir -p $OUT
PROXY=vllm-src/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py
python -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__)" | tee $OUT/env.txt
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $OUT/env.txt
grep netem setup.log | tee -a $OUT/env.txt
COMMON="--max-model-len 16384 --gpu-memory-utilization 0.92 --enforce-eager --no-enable-prefix-caching"
wait_up() { for i in $(seq 1 600); do curl -sf localhost:$1/v1/models >/dev/null && return 0; sleep 2; done; return 1; }
wait_proxy() { for i in $(seq 1 60); do curl -sf localhost:$1/healthcheck >/dev/null && return 0; sleep 1; done; return 1; }
killall_v() { pkill -f "vllm serve"; pkill -f toy_proxy_server; sleep 8; }

for MODEL in ${MODELS:-Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-7B-Instruct}; do
  TAG=$(basename $MODEL)
  CUDA_VISIBLE_DEVICES=0 vllm serve $MODEL --port 8100 $COMMON > $OUT/${TAG}_colo.log 2>&1 &
  wait_up 8100 && python measure.py --url http://localhost:8100 --model $MODEL --label colocated --out $OUT/timing.jsonl \
    || { echo "colocated failed ($TAG)"; tail -20 $OUT/${TAG}_colo.log; }
  killall_v
  KVP='{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
  KVD='{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
  CUDA_VISIBLE_DEVICES=0 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=5559 vllm serve $MODEL --port 8100 $COMMON --kv-transfer-config "$KVP" > $OUT/${TAG}_prefill.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=5659 vllm serve $MODEL --port 8200 $COMMON --kv-transfer-config "$KVD" > $OUT/${TAG}_decode.log 2>&1 &
  if wait_up 8100 && wait_up 8200; then
    python $PROXY --port 8000 --prefiller-hosts localhost --prefiller-ports 8100 --decoder-hosts localhost --decoder-ports 8200 > $OUT/${TAG}_proxy.log 2>&1 &
    wait_proxy 8000 && python measure.py --url http://localhost:8000 --model $MODEL --label pd --metrics-url http://localhost:8200/metrics --out $OUT/timing.jsonl \
      || { echo "pd measure failed ($TAG)"; tail -20 $OUT/${TAG}_proxy.log; }
    curl -s localhost:8200/metrics | grep -i nixl | grep -v '^#' > $OUT/${TAG}_decode_metrics.txt
  else
    echo "PD servers failed ($TAG)"; tail -20 $OUT/${TAG}_decode.log
  fi
  killall_v
done
echo E04_DONE | tee $OUT/done.txt
