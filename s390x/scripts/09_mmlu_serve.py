#!/usr/bin/env python3
"""Five MMLU items against a running server (localhost:8000), bench prompt text.
Usage: 09_mmlu_serve.py <outdir>. Writes mmlu_generate.json, prints per-item lines
and a match line against the x86 SGLang record. Exit 0 if all match."""
import importlib.util, json, sys, time, urllib.request
SRC = "/work/src/sglang-spyre-tp"
out = sys.argv[1]
spec = importlib.util.spec_from_file_location("mb", f"{SRC}/tests/mmlu_sglang_vs_vllm_bench.py")
mb = importlib.util.module_from_spec(spec); spec.loader.exec_module(mb)
ref = json.load(open(f"{SRC}/benchmarks/2026-11-01-mmlu-sglang-vs-vllm.json"))["models"]["ibm-granite/granite-3.3-8b-instruct"]
ref = {e["subject"]: e["sglang"]["predicted"] for e in ref["examples"]}
res, ok = [], True
for c in json.load(open("/work/pd/scripts/mmlu_cases.json")):
    body = json.dumps({"text": mb.build_prompt(c["question"], c["choices"]),
                       "sampling_params": {"max_new_tokens": 16, "temperature": 0.0}}).encode()
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        "http://localhost:8000/generate", body, {"Content-Type": "application/json"}), timeout=3600))
    pred = mb.first_letter(r.get("text", ""))
    gold = mb.ANSWER_LABELS[c["answer"]]
    ok &= pred == ref.get(c["subject"])
    res.append({"subject": c["subject"], "answer": gold, "predicted": pred, "x86_sglang": ref.get(c["subject"]),
                "generated_text": r.get("text", ""), "latency_s": round(time.time() - t, 2)})
    print(f'{c["subject"]:<22} gold={gold} pred={pred} x86={ref.get(c["subject"])}', flush=True)
json.dump(res, open(f"{out}/mmlu_generate.json", "w"), indent=1)
print("ALL_MATCH_X86" if ok else "MISMATCH_X86")
sys.exit(0 if ok else 1)
