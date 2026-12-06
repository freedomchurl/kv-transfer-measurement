#!/usr/bin/env bash
# serve.sh <colo|prefill|decode> <label> <self podnet ip>
set -uo pipefail
cd /workspace; export PATH=/workspace/venv/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0
ROLE=$1; LABEL=$2; SELF=$3
MODEL=Qwen/Qwen2.5-7B-Instruct; OUT=/workspace/results/e08; mkdir -p $OUT
COMMON="--host 0.0.0.0 --max-model-len 16384 --gpu-memory-utilization 0.90 --enforce-eager --no-enable-prefix-caching"
export UCX_NET_DEVICES=podnet1 UCX_PROTO_INFO=y VLLM_NIXL_SIDE_CHANNEL_HOST=$SELF XFER_LOG=$OUT/${LABEL}_xfer.jsonl
case $ROLE in
  colo)    exec vllm serve $MODEL --port 8100 $COMMON > $OUT/${LABEL}_colo.log 2>&1 ;;
  prefill) VLLM_NIXL_SIDE_CHANNEL_PORT=5559 exec vllm serve $MODEL --port 8100 $COMMON --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' > $OUT/${LABEL}_prefill.log 2>&1 ;;
  decode)  VLLM_NIXL_SIDE_CHANNEL_PORT=5659 exec vllm serve $MODEL --port 8200 $COMMON --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' > $OUT/${LABEL}_decode.log 2>&1 ;;
esac
