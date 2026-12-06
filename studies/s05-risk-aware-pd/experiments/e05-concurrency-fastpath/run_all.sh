#!/usr/bin/env bash
# Run on the pod (2 GPUs). 7B model. Colocated baseline, then 1P1D under several transfer configurations:
#   default : NIXL defaults (slow same-host fallback seen in e03/e04)
#   cuda    : kv_buffer_device=cuda (GPU-resident transfer buffers)
#   cudaucx : cuda buffers + UCX GPU transports requested explicitly
# Each configuration is loaded with 1/2/4/8 concurrent requests.
set -uo pipefail
cd /workspace
export PATH=/workspace/venv/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
OUT=/workspace/results/e05; mkdir -p $OUT
PROXY=vllm-src/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py
{ python -c "import vllm,torch,nixl;print('vllm',vllm.__version__,'torch',torch.__version__)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  nvidia-smi topo -m 2>/dev/null | head -4
  echo "--- ucx transports"; UCXI=$(find venv -name ucx_info | head -1); echo "ucx_info: ${UCXI:-not found}"
  [ -n "$UCXI" ] && $UCXI -d 2>/dev/null | grep -E "Transport:" | sort | uniq -c
  python - <<'PY'
import inspect
try:
    from vllm.distributed.kv_transfer.kv_connector.v1 import nixl_connector as n
    src = inspect.getsource(n)
    import re
    print("nixl connector keys:", sorted(set(re.findall(r'get_from_extra_config\(\s*"([a-z_]+)"', src)))[:40])
    print("backends mention:", sorted(set(re.findall(r'"(UCX|LIBFABRIC|GDS|POSIX|OBJ|MOONCAKE)[A-Z_]*"', src))))
except Exception as e:
    print("inspect failed:", e)
PY
} > $OUT/env.txt 2>&1
cat $OUT/env.txt
COMMON="--max-model-len 16384 --gpu-memory-utilization 0.92 --enforce-eager --no-enable-prefix-caching"
wait_up() { for i in $(seq 1 600); do curl -sf localhost:$1/v1/models >/dev/null && return 0; sleep 2; done; return 1; }
wait_proxy() { for i in $(seq 1 60); do curl -sf localhost:$1/healthcheck >/dev/null && return 0; sleep 1; done; return 1; }
killall_v() { pkill -f "vllm serve"; pkill -f toy_proxy_server; sleep 8; }

CUDA_VISIBLE_DEVICES=0 vllm serve $MODEL --port 8100 $COMMON > $OUT/colo.log 2>&1 &
wait_up 8100 && python load.py --url http://localhost:8100 --model $MODEL --label colocated --out $OUT/load.jsonl || echo "colocated failed"
killall_v

run_pd() { # $1 label, $2 extra JSON for kv-transfer-config ("" for none), $3 UCX_TLS or "default"
  if [ "$3" = default ]; then unset UCX_TLS; else export UCX_TLS=$3; fi
  KVP="{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_producer\"$2}"
  KVD="{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_consumer\"$2}"
  CUDA_VISIBLE_DEVICES=0 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=5559 vllm serve $MODEL --port 8100 $COMMON --kv-transfer-config "$KVP" > $OUT/$1_prefill.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 UCX_NET_DEVICES=all UCX_PROTO_INFO=y VLLM_NIXL_SIDE_CHANNEL_PORT=5659 vllm serve $MODEL --port 8200 $COMMON --kv-transfer-config "$KVD" > $OUT/$1_decode.log 2>&1 &
  if wait_up 8100 && wait_up 8200; then
    python $PROXY --port 8000 --prefiller-hosts localhost --prefiller-ports 8100 --decoder-hosts localhost --decoder-ports 8200 > $OUT/$1_proxy.log 2>&1 &
    wait_proxy 8000 && python load.py --url http://localhost:8000 --model $MODEL --label $1 --metrics-url http://localhost:8200/metrics --out $OUT/load.jsonl || echo "pd load failed ($1)"
  else
    echo "PD servers failed ($1)"; grep -E "Error|error" $OUT/$1_decode.log | tail -5
  fi
  killall_v; unset UCX_TLS
}
run_pd default "" default
run_pd cuda ',"kv_buffer_device":"cuda"' default
run_pd cudaucx ',"kv_buffer_device":"cuda"' cuda_copy,cuda_ipc,sm,self,tcp
echo E05_DONE | tee $OUT/done.txt
