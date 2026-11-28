"""E2: a ROME-style rank-one edit on GPT-2 small (Meng et al. 2022), written from the paper.

Recipe, for one fact "subject --> old answer", new answer wanted:
 1. KEY k: the 3072 numbers entering the layer's MLP output matrix, at the last subject token.
 2. VALUE change delta: a 768-number nudge to that MLP's output that makes the model say the NEW answer.
    Found by gradient descent on delta only (the weights stay frozen here).
 3. Rank-one weight update:  W' = W + (C^-1 k) delta^T / (k^T C^-1 k)
    so that k @ W' = k @ W + delta, while keys unlike k are barely changed.
    C = average of k k^T over ordinary text (so "ordinary" keys are protected).
Deviation from the paper: delta is fitted on the plain prompt only (no random-prefix averaging, no KL term).
"""
import sys, os, json
import torch
sys.path.insert(0, os.path.dirname(__file__))
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
for p in model.parameters():
    p.requires_grad_(False)
H = model.transformer.h


def last_subject_idx(prompt, subject):
    pre = prompt[: prompt.index(subject)].rstrip()
    n = len(tok(pre).input_ids) if pre else 0
    return n + len(tok((" " if pre else "") + subject).input_ids) - 1


def first_tok(word):
    return tok(" " + word).input_ids[0]


def probs(prompt):
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        return model(ids).logits[0, -1].softmax(-1)


# ---- step 0: covariance of keys over ordinary text -------------------------------------------
def key_covariance(layer, n_chunks=300, chunk=64):
    from datasets import load_dataset
    text = " ".join(t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"][:6000] if t.strip())
    ids = tok(text, return_tensors="pt").input_ids[0]
    cap = []
    h = H[layer].mlp.c_proj.register_forward_hook(lambda m, i, o: cap.append(i[0][0, 1:].double()))  # skip position 0 (outlier)
    with torch.no_grad():
        for c in range(n_chunks):
            model(ids[c * chunk:(c + 1) * chunk][None])
    h.remove()
    K = torch.cat(cap)
    return (K.T @ K) / K.shape[0], K.shape[0]


# ---- step 1: the key ---------------------------------------------------------------------------
def get_key(prompt, subject, layer):
    pos = last_subject_idx(prompt, subject)
    cap = {}
    h = H[layer].mlp.c_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("k", i[0][0, pos].detach().clone()))
    probs(prompt)
    h.remove()
    return cap["k"]


# ---- step 2: the value change delta ------------------------------------------------------------
def fit_delta(prompt, subject, new_word, layer, steps=60, lr=0.5, wd=1e-3):
    pos = last_subject_idx(prompt, subject)
    ids = tok(prompt, return_tensors="pt").input_ids
    target = first_tok(new_word)
    delta = torch.zeros(768, requires_grad=True)

    def add(m, i, o):
        o = o.clone()
        o[0, pos] = o[0, pos] + delta
        return o
    h = H[layer].mlp.c_proj.register_forward_hook(add)
    opt = torch.optim.Adam([delta], lr=lr)
    for s in range(steps):
        lp = model(ids).logits[0, -1].log_softmax(-1)
        loss = -lp[target] + wd * delta.pow(2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    h.remove()
    return delta.detach(), lp[target].exp().item()


# ---- step 3: the rank-one update ---------------------------------------------------------------
def apply_edit(layer, k, delta, C, ridge=1e-3):
    W = H[layer].mlp.c_proj.weight  # shape [3072, 768]
    Cr = C + ridge * C.diagonal().mean() * torch.eye(C.shape[0], dtype=C.dtype)
    u = torch.linalg.solve(Cr, k.double())          # C^-1 k
    dW = (u[:, None] @ delta.double()[None, :]) / (k.double() @ u)
    W.add_(dW.float())
    return dW.float()


def run_edit(prompt, subject, old, new, layer, C, paraphrases, neighbours):
    orig = H[layer].mlp.c_proj.weight.detach().clone()
    k = get_key(prompt, subject, layer)
    delta, p_fit = fit_delta(prompt, subject, new, layer)
    dW = apply_edit(layer, k, delta, C)
    t_new, t_old = first_tok(new), first_tok(old)
    p = probs(prompt)
    out = {"layer": layer, "p_new_fit": p_fit, "p_new": p[t_new].item(), "p_old": p[t_old].item(),
           "rank_s": torch.linalg.svdvals(dW)[:2].tolist(),
           "para_p_new": [probs(q)[t_new].item() for q in paraphrases],
           "para_top1_new": [probs(q).argmax().item() == t_new for q in paraphrases],
           "neigh_after": [], "neigh_before": []}
    with torch.no_grad():
        H[layer].mlp.c_proj.weight.copy_(orig)
    for q, a in neighbours:
        out["neigh_before"].append(probs(q)[first_tok(a)].item())
    H[layer].mlp.c_proj.weight.add_(dW)
    for q, a in neighbours:
        out["neigh_after"].append(probs(q)[first_tok(a)].item())
    with torch.no_grad():
        H[layer].mlp.c_proj.weight.copy_(orig)
    return out


if __name__ == "__main__":
    prompt, subject, old, new = "The Louvre is located in the city of", "Louvre", "Paris", "Rome"
    paraphrases = ["The Louvre can be found in the city of",
                   "The Louvre is a famous museum located in the city of",
                   "If you visit the Louvre, you will be in the city of"]
    neighbours = [("The Brandenburg Gate is located in the city of", "Berlin"),
                  ("The Golden Gate Bridge is located in the city of", "San"),
                  ("Harvard University is located in the city of", "Cambridge"),
                  ("Times Square is located in the city of", "New"),
                  ("The iPhone is a product created by", "Apple"),
                  ("The Xbox is a product created by", "Microsoft")]
    p0 = probs(prompt)
    print(f"before edit: P(Paris)={p0[first_tok(old)]:.3f}  P(Rome)={p0[first_tok(new)]:.3f}")
    layers = [int(x) for x in sys.argv[1:]] or [0, 1, 2, 4, 6, 8]
    rows = []
    for L in layers:
        C, n = key_covariance(L)
        r = run_edit(prompt, subject, old, new, L, C, paraphrases, neighbours)
        rows.append(r)
        nb = sum(abs(a - b) for a, b in zip(r["neigh_after"], r["neigh_before"])) / len(neighbours)
        print(f"layer {L:2d} | P(Rome) edit prompt {r['p_new']:.2f} (fit {r['p_new_fit']:.2f}) | "
              f"paraphrase P(Rome) {[round(x,2) for x in r['para_p_new']]} | "
              f"neighbours P(correct) before {[round(x,2) for x in r['neigh_before']]} after {[round(x,2) for x in r['neigh_after']]} | "
              f"avg neighbour change {nb:.3f} | top2 singular values of update {[round(x,2) for x in r['rank_s']]}", flush=True)
    json.dump(rows, open("results/rome_sweep_louvre.json", "w"))
