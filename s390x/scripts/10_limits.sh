#!/bin/bash
# Usage: 10_limits.sh <tp> <ctx> <seqs> <pool> <checks: L|B|P letters>. Serves granite at that limit, runs the client, stops.
TP=$1 CTX=$2 SEQS=$3 POOL=$4 CHECKS=$5; MODEL=ibm-granite/granite-3.3-8b-instruct
source /work/pd/scripts/common.sh
spyre_env
aiu_topo
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 SGLANG_FORCE_DEVICE_SPYRE=1
if [ "$TP" = 1 ]; then export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1; else export AIU_WORLD_SIZE=$TP SPYRE_DEVICES=$(seq -s, 0 $((TP-1))); fi
TAG=limits_tp${TP}_${CTX}x${SEQS}; O=$RES/$TAG; mkdir -p $O; cd $SRC
{ echo "tp=$TP ctx=$CTX seqs=$SEQS pool=$POOL checks=$CHECKS commit=$(git rev-parse --short HEAD) date=$(date -Is)"
  env | grep -E "^(AIU_|SPYRE_|FLEX_|TORCH_|SGLANG_|LAYOUT|RANK|WORLD|LOCAL_)" | sort; } > $O/MANIFEST
python -m sglang_oot_patches.apply > $O/patches.log 2>&1
st "$TAG START (pool=$POOL checks=$CHECKS)"
T0=$(date +%s)
python3 -m sglang.launch_server --model-path $MODEL --device cpu --attention-backend spyre_paged --dtype float16 \
  --page-size 128 --context-length $CTX --max-total-tokens $POOL --chunked-prefill-size 512 \
  --max-running-requests $SEQS --disable-cuda-graph --tp-size $TP --host 0.0.0.0 --port 8000 > $O/server.log 2>&1 &
SP=$!
# Peak host RSS of all server processes, sampled every 10 s.
( peak=0; while kill -0 $SP 2>/dev/null; do
    r=$(ps -eo rss,cmd | grep -E "sglang" | grep -v grep | awk '{s+=$1} END {print int(s/1048576)}')
    [ "$r" -gt "$peak" ] && { peak=$r; echo $peak > $O/peak_rss_gib; }; sleep 10; done ) &
until curl -sf localhost:8000/health >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { st "$TAG DIED during startup ($(( $(date +%s)-T0 ))s): $(grep -E 'Error|error|Killed' $O/server.log | tail -1 | cut -c1-200)"; st "$TAG DONE rc=1"; exit 1; }
  [ $(( $(date +%s)-T0 )) -gt 5400 ] && { st "$TAG startup TIMEOUT"; kill $SP; st "$TAG DONE rc=1"; exit 1; }
  sleep 10
done
echo "startup_s $(( $(date +%s)-T0 ))" > $O/TIMINGS
echo "attn_variants_recorded $(grep -c 'Recording Spyre attention graphs' $O/server.log)" >> $O/TIMINGS
st "$TAG UP after $(( $(date +%s)-T0 ))s"
python3 /work/pd/scripts/10_limits_client.py $O $CTX $SEQS $CHECKS > $O/client.log 2>&1; rc=$?
echo "max_running_req_seen $(grep -oE '#running-req: [0-9]+' $O/server.log | awk '{print $2}' | sort -n | tail -1)" >> $O/TIMINGS
echo "peak_rss_gib $(cat $O/peak_rss_gib 2>/dev/null)" >> $O/TIMINGS
st "$TAG $(grep '^RESULT' $O/client.log || echo "client failed: $(tail -1 $O/client.log | cut -c1-200)") $(tr '\n' ' ' < $O/TIMINGS)"
kill $SP; sleep 20; pkill -f "sglang.launch_server"; pkill -f "sglang::"; sleep 5
st "$TAG DONE rc=$rc"
