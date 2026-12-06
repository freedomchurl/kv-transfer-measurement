#!/usr/bin/env bash
# e11: repeat of e10 on another day and another machine, with the UCX protocol log enabled on both P/D servers.
# For each model: colocated (sizes, then concurrency), then 1P1D with per-transfer logging.
set -uo pipefail
cd /workspace
export PATH=/workspace/venv/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0
bash patch_xfer_log.sh
OUT=/workspace/results/e11; mkdir -p $OUT
PROXY=vllm-src/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py
{ python -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } | tee $OUT/env.txt; cp /workspace/freeze.txt $OUT/ 2>/dev/null; nvidia-smi topo -m >> $OUT/env.txt 2>&1; hostname >> $OUT/env.txt
COMMON="--max-model-len 16384 --gpu-memory-utilization 0.92 --enforce-eager --no-enable-prefix-caching"
wait_up() { for i in $(seq 1 900); do curl -sf localhost:$1/v1/models >/dev/null && return 0; sleep 2; done; return 1; }
wait_proxy() { for i in $(seq 1 60); do curl -sf localhost:$1/healthcheck >/dev/null && return 0; sleep 1; done; return 1; }
killall_v() { pkill -f "vllm serve"; pkill -f toy_proxy_server; sleep 10; }
for MODEL in ${MODELS:-Qwen/Qwen2.5-14B-Instruct Qwen/Qwen2.5-7B-Instruct}; do
  TAG=$(basename $MODEL)
  CUDA_VISIBLE_DEVICES=0 vllm serve $MODEL --port 8100 $COMMON > $OUT/${TAG}_colo.log 2>&1 &
  if wait_up 8100; then
    python measure.py --reps 30 --url http://localhost:8100 --model $MODEL --label colocated --out $OUT/timing.jsonl
    python load.py --url http://localhost:8100 --model $MODEL --label colocated_$TAG --words 2000 --ks 1 2 4 8 --requests 48 --out $OUT/load.jsonl
  else echo "colocated failed ($TAG)"; tail -5 $OUT/${TAG}_colo.log; fi
  killall_v
  export XFER_LOG=$OUT/${TAG}_xfer.jsonl
  CUDA_VISIBLE_DEVICES=0 UCX_NET_DEVICES=all UCX_PROTO_INFO=y VLLM_NIXL_SIDE_CHANNEL_PORT=5559 vllm serve $MODEL --port 8100 $COMMON --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' > $OUT/${TAG}_prefill.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 UCX_NET_DEVICES=all UCX_PROTO_INFO=y VLLM_NIXL_SIDE_CHANNEL_PORT=5659 vllm serve $MODEL --port 8200 $COMMON --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' > $OUT/${TAG}_decode.log 2>&1 &
  if wait_up 8100 && wait_up 8200; then
    python $PROXY --port 8000 --prefiller-hosts localhost --prefiller-ports 8100 --decoder-hosts localhost --decoder-ports 8200 > $OUT/${TAG}_proxy.log 2>&1 &
    if wait_proxy 8000; then
      echo "{\"marker\":\"measure\",\"model\":\"$TAG\"}" >> $XFER_LOG
      python measure.py --reps 30 --url http://localhost:8000 --model $MODEL --label pd --metrics-url http://localhost:8200/metrics --out $OUT/timing.jsonl
      echo "{\"marker\":\"load\",\"model\":\"$TAG\"}" >> $XFER_LOG
      python load.py --url http://localhost:8000 --model $MODEL --label pd_$TAG --metrics-url http://localhost:8200/metrics --words 2000 --ks 1 2 4 8 --requests 48 --out $OUT/load.jsonl
    else echo "proxy failed ($TAG)"; fi
  else echo "PD servers failed ($TAG)"; grep -aE "Error|error" $OUT/${TAG}_decode.log | tail -5; fi
  killall_v
done
echo E11_DONE | tee $OUT/done.txt
