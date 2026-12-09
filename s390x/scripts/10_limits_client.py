# Limits checks against a running server. Usage: 10_limits_client.py <outdir> <ctx> <seqs> <checks e.g. LBP>
# L: passkey retrieval at long prompt lengths. B: <seqs> concurrent requests. P: 4 of the B prompts alone, token parity.
import json, os, random, sys, threading, time
import requests
from transformers import AutoTokenizer

OUT, CTX, SEQS, CHECKS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
MODEL = os.environ.get("MODEL", "ibm-granite/granite-3.3-8b-instruct")
URL = "http://localhost:8000/generate"
tok = AutoTokenizer.from_pretrained(MODEL)
res = {"ctx": CTX, "seqs": SEQS}


def chat(user):
    # THINK=0 turns off reasoning-mode preambles (granite-4.x), so the answer fits the token budget.
    kw = {} if os.environ.get("THINK", "1") == "1" else {"enable_thinking": False}
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, **kw)


def gen(text, n, ignore_eos=False):
    """Streaming /generate; returns text, output token count, ttft, total seconds."""
    body = {"text": text, "stream": True,
            "sampling_params": {"max_new_tokens": n, "temperature": 0, "ignore_eos": ignore_eos}}
    t0 = time.time(); ttft = None; last = None
    with requests.post(URL, json=body, stream=True, timeout=7200) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            last = json.loads(payload)
            if ttft is None:
                ttft = time.time() - t0
    total = time.time() - t0
    mi = last.get("meta_info", {})
    return {"text": last["text"], "ids": last.get("output_ids"), "out_tokens": mi.get("completion_tokens"),
            "prompt_tokens": mi.get("prompt_tokens"), "ttft_s": round(ttft, 3), "total_s": round(total, 3),
            "itl_ms": round((total - ttft) / max(1, mi.get("completion_tokens", 1) - 1) * 1000, 1)}


def passkey_prompt(target, key):
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    needle = f"The pass key is {key}. Remember it. {key} is the pass key. "
    q = "What is the pass key? Answer with just the number."
    per = len(tok(filler, add_special_tokens=False).input_ids)
    n = max(1, (target - len(tok(chat(needle + q), add_special_tokens=False).input_ids)) // per)
    at = int(n * 0.4)
    return chat(filler * at + needle + filler * (n - at) + q)


if "L" in CHECKS:
    res["L"] = []
    for target in sorted({t for t in (3500, 8192, CTX - 600) if t <= CTX - 600}):
        key = random.Random(target).randint(10000, 99999)
        r = gen(passkey_prompt(target, key), 16)
        r.update(target=target, key=key, ok=str(key) in r["text"])
        r.pop("ids", None)
        res["L"].append(r)
        print(f"L {target}: prompt={r['prompt_tokens']} ok={r['ok']} ttft={r['ttft_s']}s out={r['text']!r}", flush=True)

TOPICS = ["photosynthesis", "the water cycle", "how vaccines work", "plate tectonics", "the French Revolution",
          "binary search", "TCP vs UDP", "inflation", "black holes", "the immune system", "compound interest",
          "the Roman Empire", "how a CPU cache works", "climate change", "the Pythagorean theorem", "DNA replication",
          "supply and demand", "the printing press", "electric motors", "public key cryptography", "volcanoes",
          "the Silk Road", "neural networks", "the theory of evolution", "hash tables", "the Moon landing",
          "renewable energy", "Shakespeare's Hamlet", "garbage collection", "ocean tides", "the stock market",
          "quantum entanglement"]
CTXT = ("You are a careful teacher. Students read your answers on small screens, so keep sentences short and "
        "concrete, avoid jargon unless you define it, and give one everyday example. Do not use lists or headings. "
        "Do not mention that you are an AI. If a topic has a common misconception, correct it in one sentence. ")
prompts = [chat(CTXT * 2 + f"Explain {TOPICS[i % len(TOPICS)]} in three sentences.") for i in range(SEQS)]

if "B" in CHECKS:
    outs = [None] * SEQS
    def run(i):
        try:
            outs[i] = gen(prompts[i], 64)
        except Exception as e:  # recorded, not raised
            outs[i] = {"error": repr(e)}
    th = [threading.Thread(target=run, args=(i,)) for i in range(SEQS)]
    t0 = time.time(); [t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
    ok = [o for o in outs if "error" not in o]
    coherent = [o for o in ok if o["out_tokens"] and len(set(o["text"].split())) > 0.4 * max(1, len(o["text"].split()))]
    res["B"] = {"n": SEQS, "wall_s": round(wall, 2), "errors": SEQS - len(ok), "coherent": len(coherent),
                "prompt_tokens": ok[0]["prompt_tokens"] if ok else None,
                "itl_ms_median": sorted(o["itl_ms"] for o in ok)[len(ok) // 2] if ok else None,
                "ttft_s_max": max(o["ttft_s"] for o in ok) if ok else None,
                "out_tokens_total": sum(o["out_tokens"] or 0 for o in ok)}
    json.dump(outs, open(f"{OUT}/batch_outputs.json", "w"), indent=1)
    print("B", res["B"], flush=True)

if "P" in CHECKS and "B" in CHECKS:
    res["P"] = []
    for i in (0, 7, 19, SEQS - 1):
        if i >= SEQS or "error" in outs[i]:
            continue
        a = gen(prompts[i], 64)
        b = outs[i]
        if a.get("ids") and b.get("ids"):
            div = next((k for k, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y), None)
        else:
            div = next((k for k, (x, y) in enumerate(zip(a["text"], b["text"])) if x != y), None)
        res["P"].append({"i": i, "first_divergence": div, "by": "token" if a.get("ids") else "char",
                         "single_itl_ms": a["itl_ms"], "single_ttft_s": a["ttft_s"],
                         "match16": div is None or div >= (16 if a.get("ids") else 60)})
        print(f"P {i}: first_divergence={div} single_itl={a['itl_ms']}ms", flush=True)

json.dump(res, open(f"{OUT}/client.json", "w"), indent=1)
L_ok = all(r["ok"] for r in res.get("L", [])) if "L" in res else None
B_ok = (res["B"]["errors"] == 0 and res["B"]["coherent"] == SEQS) if "B" in res else None
P_ok = all(p["match16"] for p in res.get("P", [])) if "P" in res else None
print(f"RESULT L={L_ok} B={B_ok} P={P_ok}", flush=True)
sys.exit(0 if all(v in (True, None) for v in (L_ok, B_ok, P_ok)) else 1)
