# Greedy chat prompts against the running server; writes chat.json and a readable chat.txt.
import json, os, sys, time, urllib.request
MODEL = os.environ.get("MODEL", "ibm-granite/granite-3.3-8b-instruct")
out = sys.argv[1]
PROMPTS = [
    ("fact", "What is the capital of France? Answer in one sentence."),
    ("arith", "What is 17 multiplied by 23? Show the calculation briefly."),
    ("code", "Write a Python function is_prime(n) that returns True if n is prime."),
    ("explain", "Explain in two sentences why the sky is blue."),
    ("summarize", "Summarize in one sentence: The Spyre accelerator is an IBM AI card that plugs into a PCIe slot and runs inference for large language models close to enterprise data on IBM Z and Power systems."),
]
res = []
for name, p in PROMPTS:
    body = {"model": MODEL, "messages": [{"role": "user", "content": p}],
            "temperature": 0.0, "max_tokens": 160}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); r = json.load(urllib.request.urlopen(req, timeout=900)); dt = time.time() - t0
    c = r["choices"][0]
    res.append({"name": name, "prompt": p, "text": c["message"]["content"], "finish_reason": c["finish_reason"],
                "usage": r["usage"], "latency_s": round(dt, 2)})
json.dump(res, open(out + "/chat.json", "w"), indent=1)
with open(out + "/chat.txt", "w") as f:
    for x in res:
        f.write(f"### {x['name']} ({x['usage']['completion_tokens']} tok, {x['latency_s']} s, {x['finish_reason']})\nQ: {x['prompt']}\nA: {x['text']}\n\n")
print("chat probes done")
