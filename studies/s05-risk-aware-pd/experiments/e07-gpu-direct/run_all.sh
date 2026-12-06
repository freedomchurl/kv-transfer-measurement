#!/usr/bin/env bash
# e07: try to get a GPU-direct (cuda_ipc) same-host KV transfer by letting both servers SEE both GPUs.
# e05 hid the peer GPU with CUDA_VISIBLE_DEVICES, so UCX could not open the peer's memory and fell back to TCP.
# Here prefill runs with CUDA_VISIBLE_DEVICES=0,1 and decode with 1,0 (each uses its own cuda:0).
set -uo pipefail
cd /workspace
export PATH=/workspace/venv/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0
MODEL=Qwen/Qwen2.5-7B-Instruct
OUT=/workspace/results/e07; mkdir -p $OUT
PROXY=vllm-src/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py
{ python -c "import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  nvidia-smi topo -m 2>/dev/null | head -4
  echo "--- bundled UCX modules"; find venv -name 'libuct_cuda*' -o -name 'libuct_ib*' -o -name 'libucp.so*' | head; } > $OUT/env.txt 2>&1
cat $OUT/env.txt
COMMON="--max-model-len 16384 --gpu-memory-utilization 0.90 --enforce-eager --no-enable-prefix-caching"
wait_up() { for i in $(seq 1 600); do curl -sf localhost:$1/v1/models >/dev/null && return 0; sleep 2; done; return 1; }
wait_proxy() { for i in $(seq 1 60); do curl -sf localhost:$1/healthcheck >/dev/null && return 0; sleep 1; done; return 1; }
killall_v() { pkill -f "vllm serve"; pkill -f toy_proxy_server; sleep 8; }
KS="${KS:-1 2 4 8 16}"

run_pd() { # $1 label, $2 prefill CVD, $3 decode CVD, $4 UCX_TLS or default, $5 extra kv json
  if [ "$4" = default ]; then unset UCX_TLS; else export UCX_TLS=$4; fi
  KVP="{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_producer\"$5}"
  KVD="{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_consumer\"$5}"
  CUDA_VISIBLE_DEVICES=$2 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=5559 vllm serve $MODEL --port 8100 $COMMON --kv-transfer-config "$KVP" > $OUT/$1_prefill.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$3 UCX_NET_DEVICES=all UCX_PROTO_INFO=y VLLM_NIXL_SIDE_CHANNEL_PORT=5659 vllm serve $MODEL --port 8200 $COMMON --kv-transfer-config "$KVD" > $OUT/$1_decode.log 2>&1 &
  if wait_up 8100 && wait_up 8200; then
    python $PROXY --port 8000 --prefiller-hosts localhost --prefiller-ports 8100 --decoder-hosts localhost --decoder-ports 8200 > $OUT/$1_proxy.log 2>&1 &
    wait_proxy 8000 && python load.py --url http://localhost:8000 --model $MODEL --label $1 --metrics-url http://localhost:8200/metrics --ks $KS --out $OUT/load.jsonl || echo "pd load failed ($1)"
    echo "transports($1): $(grep -ahoE '(cuda_ipc|cuda_copy|tcp|cma|sysv|posix)/[a-z0-9_:.]+' $OUT/$1_decode.log | sort | uniq -c | sort -rn | head -4 | tr '\n' ';')"
  else
    echo "PD servers failed ($1)"; grep -aE "Error|error" $OUT/$1_decode.log | tail -5
  fi
  killall_v; unset UCX_TLS
}
run_pd bothvis 0,1 1,0 default ',"kv_buffer_device":"cuda"'
run_pd bothvis_ipc 0,1 1,0 cuda_copy,cuda_ipc,sm,self,tcp ',"kv_buffer_device":"cuda"'
# colocated baseline at the same concurrency levels (GPU 0 only)
CUDA_VISIBLE_DEVICES=0 vllm serve $MODEL --port 8100 $COMMON > $OUT/colo.log 2>&1 &
wait_up 8100 && python load.py --url http://localhost:8100 --model $MODEL --label colocated --ks $KS --out $OUT/load.jsonl || echo "colocated failed"
killall_v
echo E07_DONE | tee $OUT/done.txt
