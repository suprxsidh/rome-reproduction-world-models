"""E1c: same 17 facts, but repair ONE layer at a time (window = 1). MLP output at last subject token."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import causal_trace
causal_trace.WINDOW = 1
from causal_trace import trace
import avg_trace as A

OUT = "results/avg_trace_w1.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
done_facts = json.load(open("results/avg_trace.json")).keys()
facts = [f for f in A.C if f[0] in done_facts]
for i, (prompt, subj, ans) in enumerate(facts):
    if prompt in res:
        continue
    clean, corr, g, toks, (s0, s1) = trace(prompt, subj, ans, "mlp")
    res[prompt] = ((g[s1 - 1] - corr) / (clean - corr)).clamp(-1, 2).tolist()
    json.dump(res, open(OUT, "w"))
    print(f"[{i+1}/{len(facts)}] {prompt!r}", flush=True)
m = np.mean(list(res.values()), axis=0)
print("n facts", len(res))
print("mean score by single layer:", [round(float(x), 3) for x in m])
best = [int(np.argmax(v)) for v in res.values()]
print("best layer per fact:", {l: best.count(l) for l in range(12) if best.count(l)})
