#!/bin/bash
# Usage: 05_serve.sh <tp>. Serves granite-3.3-8b-instruct, runs checks, stops the server.
TP=${1:-1}; MODEL=${MODEL:-ibm-granite/granite-3.3-8b-instruct}
source /work/pd/scripts/common.sh
spyre_env
aiu_topo
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 SGLANG_FORCE_DEVICE_SPYRE=1
if [ "$TP" = 1 ]; then export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1; else export AIU_WORLD_SIZE=$TP SPYRE_DEVICES=$(seq -s, 0 $((TP-1))); fi
O=$RES/serve_tp$TP; mkdir -p $O; cd $SRC
{ echo "tp=$TP model=$MODEL commit=$(git -c safe.directory='*' rev-parse --short HEAD) date=$(date -Is)"
  python -m pip list 2>/dev/null | grep -iE "^(torch|torch.spyre|sglang|transformers|ortools) "
  env | grep -E "^(AIU_|SPYRE_|FLEX_|TORCH_|SGLANG_|LAYOUT|RANK|WORLD|LOCAL_)" | sort; } > $O/MANIFEST
python -m sglang_oot_patches.apply > $O/patches.log 2>&1
st "serve tp$TP START"
T0=$(date +%s)
python3 -m sglang.launch_server --model-path $MODEL --device cpu \
  --attention-backend spyre_paged --dtype float16 --page-size 128 --context-length 2048 --max-total-tokens 4096 --chunked-prefill-size 512 \
  --max-running-requests 1 --disable-cuda-graph --tp-size $TP --host 0.0.0.0 --port 8000 > $O/server.log 2>&1 &
SP=$!
until curl -sf localhost:8000/health_generate >/dev/null 2>&1 || curl -sf localhost:8000/health >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { st "serve tp$TP DIED during startup ($(( $(date +%s)-T0 ))s), see serve_tp$TP/server.log"; st "serve tp$TP DONE rc=1"; exit 1; }
  [ $(( $(date +%s)-T0 )) -gt 5400 ] && { st "serve tp$TP startup TIMEOUT"; kill $SP; st "serve tp$TP DONE rc=1"; exit 1; }
  sleep 10
done
echo "startup_s $(( $(date +%s)-T0 ))" > $O/TIMINGS; st "serve tp$TP UP after $(( $(date +%s)-T0 ))s"
P="What are IBM's main businesses?"
req() { curl -s -m 3600 localhost:8000/generate -H 'Content-Type: application/json' \
  -d "{\"text\": \"$1\", \"sampling_params\": {\"max_new_tokens\": $2, \"temperature\": 0, \"ignore_eos\": ${3:-false}}}"; }
el() { python3 -c "print(round($1-$2,3))"; }  # no bc in the image
t=$EPOCHREALTIME; req "$P" 32 > $O/generate_first.json; e=$EPOCHREALTIME; echo "first_generate32_s $(el $e $t)" >> $O/TIMINGS
t=$EPOCHREALTIME; req "$P" 32 > $O/generate.json; e=$EPOCHREALTIME; echo "generate32_s $(el $e $t)" >> $O/TIMINGS
curl -s -m 3600 localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d "{\"model\": \"$MODEL\", \"prompt\": \"$P\", \"max_tokens\": 32, \"temperature\": 0}" > $O/completions.json
for n in 1 1 1 64 64 64; do t=$EPOCHREALTIME; req "$P" $n true > /dev/null; e=$EPOCHREALTIME; echo "gen${n}_s $(el $e $t)" >> $O/TIMINGS; done
python - $O <<'PY' >> $O/TIMINGS
import sys,re,statistics as s
d={}
for l in open(sys.argv[1]+"/TIMINGS"):
    k,v=l.split(); d.setdefault(k,[]).append(float(v))
if "gen1_s" in d and "gen64_s" in d:
    t1,t64=s.median(d["gen1_s"]),s.median(d["gen64_s"])
    print(f"ttft_med_s {t1:.3f}\nitl_ms {(t64-t1)/63*1000:.1f}")
PY
python3 /work/pd/scripts/08_chat_probe.py $O > $O/chat.log 2>&1; st "serve tp$TP chat rc=$?"
python3 /work/pd/scripts/09_mmlu_serve.py $O > $O/mmlu.log 2>&1; st "serve tp$TP mmlu rc=$? $(tail -1 $O/mmlu.log)"
st "serve tp$TP checks done: $(python -c "import json;print(repr(json.load(open('$O/generate.json'))['text'][:120]))" 2>&1)"
kill $SP; sleep 20; pkill -f "sglang.launch_server" ; pkill -f "sglang::" ; sleep 5
st "serve tp$TP DONE rc=0"
