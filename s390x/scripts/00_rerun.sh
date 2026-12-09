#!/bin/bash
# Rerun TP1/2/4 serves with working timings + MMLU. Keeps the first runs as serve_tpN.run1.
source /work/pd/scripts/common.sh
st "ORCH rerun START (timings fix + MMLU), HMLT=${SPYRE_COMMS_HDMA_VF_MAX_MESSAGES:-unset}"
for tp in 1 2 4; do
  [ -d $RES/serve_tp$tp ] && [ ! -d $RES/serve_tp$tp.run1 ] && mv $RES/serve_tp$tp $RES/serve_tp$tp.run1
  bash /work/pd/scripts/05_serve.sh $tp
done
python3 - <<'PY' > $RES/compare_tp.txt 2>&1
import json
R="/work/pd/res"
for kind,f,key in (("chat","chat.json","name"),("mmlu","mmlu_generate.json","subject")):
    d={t:{p[key]:(p.get("text") or p.get("predicted")) for p in json.load(open(f"{R}/serve_tp{t}/{f}"))} for t in (1,2,4)}
    for n in d[1]: print(kind, n, "tp2==tp1", d[2].get(n)==d[1][n], "tp4==tp1", d[4].get(n)==d[1][n])
for t in (1,2,4): print(f"tp{t}", open(f"{R}/serve_tp{t}/TIMINGS").read().replace("\n"," | "))
PY
st "ORCH rerun compare: $(grep -c True.*True $RES/compare_tp.txt)/10 items identical across TP"
st "ORCH rerun DONE"
