"""Export real numbers for the explainer page (results/how_it_works.html).

For the Louvre prompt: for every (token, layer, component) single-layer repair, save
 - P(Paris) after the repair
 - damage map: how far each hidden state is from the clean run (relative distance), per token and layer.
"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(__file__))
from causal_trace import tok, model, N_NOISE  # noqa: E402

PROMPT, SUBJ, ANS = "The Louvre is located in the city of", "Louvre", "Paris"
L = len(model.transformer.h)
ids = tok(PROMPT, return_tensors="pt").input_ids
T = ids.shape[1]
toks = [tok.decode(i) for i in ids[0]]
s0 = len(tok("The").input_ids)
s1 = s0 + len(tok(" " + SUBJ).input_ids)
target = tok(" " + ANS).input_ids[0]
batch = ids.repeat(N_NOISE + 1, 1)
torch.manual_seed(0)
noise = torch.randn(N_NOISE, s1 - s0, 768) * 3 * model.transformer.wte.weight.std().item()


def noise_hook(_, __, out):
    out = out.clone()
    out[1:, s0:s1] += noise
    return out


def restore(t):
    def hook(_, __, out):
        if isinstance(out, tuple):
            out = (out[0].clone(),) + out[1:]
            out[0][1:, t] = out[0][0, t]
        else:
            out = out.clone()
            out[1:, t] = out[0, t]
        return out
    return hook


def run(extra):
    """extra: list of (module, hook). Returns P(answer) and damage[T][L]."""
    rec = {}
    hs = [model.transformer.wte.register_forward_hook(noise_hook)]
    hs += [m.register_forward_hook(h) for m, h in extra]
    for l, blk in enumerate(model.transformer.h):
        def grab(_, __, out, l=l):
            o = out[0] if isinstance(out, tuple) else out
            rec[l] = o.detach()
        hs.append(blk.register_forward_hook(grab))  # registered last, sees patched output
    with torch.no_grad():
        logits = model(batch).logits
    for h in hs:
        h.remove()
    p = logits[1:, -1].softmax(-1)[:, target].mean().item()
    dmg = [[0.0] * L for _ in range(T)]
    for l in range(L):
        o = rec[l]
        d = (o[1:] - o[0]).norm(dim=-1) / o[0].norm(dim=-1)   # [N, T]
        for t in range(T):
            dmg[t][l] = round(d[:, t].mean().item(), 4)
    return p, dmg


with torch.no_grad():
    clean = model(ids).logits[0, -1].softmax(-1)[target].item()
p_cor, dmg_cor = run([])
out = {"tokens": toks, "subject": [s0, s1 - 1], "clean_p": clean, "corrupt_p": p_cor,
       "corrupt_damage": dmg_cor, "kinds": {}}
for kind in ("resid", "mlp", "attn"):
    P = [[0.0] * L for _ in range(T)]
    D = [[None] * L for _ in range(T)]
    for t in range(T):
        for l in range(L):
            blk = model.transformer.h[l]
            mod = blk if kind == "resid" else getattr(blk, kind)
            P[t][l], D[t][l] = run([(mod, restore(t))])
    out["kinds"][kind] = {"p": P, "damage": D}
    print(kind, "done", flush=True)
json.dump(out, open("results/viz_louvre.json", "w"))
print("clean", round(clean, 3), "corrupt", round(p_cor, 4), "tokens", toks)
