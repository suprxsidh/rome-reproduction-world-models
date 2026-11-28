"""E2 full: paper-faithful ROME on GPT-2 small, evaluated on CounterFact (resumable).

Method (ROME paper section 3.1 + appendix E.5, settings from the official hparams for GPT-2 medium/XL):
 - C: uncentred second moment E[k k^T] of MLP keys over 100,000 Wikipedia-text tokens (wikitext-2), every token.
 - k*: key at the last subject token, averaged over "{}" + 20 random prefixes (10 of 5 tokens, 10 of 10 tokens).
 - v*: MLP output at the last subject token, = original + delta. delta minimises
       NLL(new target | prefix + prompt)  +  0.0625 * KL(orig || edited) on "{subject} is a"
       +  0.5 * ||delta|| / ||v_orig||^2            (Adam, lr 0.5, max 20 steps, stop when NLL < 0.05,
   ||delta|| clamped to 4 x ||v_orig||)
 - insert: W += u (v* - W k_p)^T / (k_p . u), u = C^-1 k* / |C^-1 k*|  (k_p = key of the plain prompt).
Metrics (paper section 3.3): ES = edit prompt prefers new over true; PS = same on paraphrases;
NS = neighbour prompts still prefer true over new; S = harmonic mean. "Prefers" = lower mean per-token NLL.
Not reproduced: fluency (GE) and consistency (RS) generation metrics.

Usage: python rome/rome_full.py --layers 0 2 4 --n 50 --tag sweep
"""
import argparse, json, os, random, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(4)  # shared laptop
torch.manual_seed(0); random.seed(0)
tok = AutoTokenizer.from_pretrained("gpt2")
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
for p in model.parameters():
    p.requires_grad_(False)
H = model.transformer.h
NL = len(H)
CACHE = "results/cache"
os.makedirs(CACHE, exist_ok=True)

HP = dict(steps=20, lr=0.5, wd=0.5, clamp=4.0, kl=0.0625, stop_nll=0.05, cov_tokens=100_000)


# ---------- helpers -------------------------------------------------------------------------------
def last_subject_index(text, subject, start=0):
    """Token index of the last token of `subject` inside `text` (searching from char `start`)."""
    enc = tok(text, return_offsets_mapping=True)
    end = text.index(subject, start) + len(subject) - 1
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if a <= end < b:
            return i
    raise ValueError(f"subject {subject!r} not found in {text!r}")


def batch_ids(texts):
    enc = tok(texts, return_tensors="pt", padding=True)
    return enc.input_ids, enc.attention_mask


def mean_nll(prompts, targets):
    """Mean per-token NLL of each target given its prompt (batched)."""
    seqs, spans = [], []
    for p, t in zip(prompts, targets):
        pi, ti = tok(p).input_ids, tok(" " + t).input_ids
        seqs.append(pi + ti)
        spans.append((len(pi), len(ti)))
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), tok.eos_token_id)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    with torch.no_grad():
        lp = model(ids, attention_mask=mask).logits.log_softmax(-1)
    out = []
    for i, (a, n) in enumerate(spans):
        tgt = ids[i, a:a + n]
        out.append(-lp[i, a - 1:a - 1 + n].gather(-1, tgt[:, None]).mean().item())
    return out


# ---------- step 0: second moment of keys ---------------------------------------------------------
def covariances():
    paths = [f"{CACHE}/cov_l{l}.pt" for l in range(NL)]
    if all(os.path.exists(p) for p in paths):
        return [torch.load(p) for p in paths]
    from datasets import load_dataset
    text = "\n".join(t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
    ids = tok(text[:3_000_000]).input_ids
    acc = [torch.zeros(3072, 3072, dtype=torch.float64) for _ in range(NL)]
    cap = {}
    hooks = [H[l].mlp.c_proj.register_forward_hook(lambda m, i, o, l=l: cap.__setitem__(l, i[0][0].double()))
             for l in range(NL)]
    n = 0
    with torch.no_grad():
        for s in range(0, len(ids) - 1024, 1024):
            model(torch.tensor(ids[s:s + 1024])[None])
            for l in range(NL):
                acc[l] += cap[l].T @ cap[l]
            n += 1024
            if n >= HP["cov_tokens"]:
                break
    for h in hooks:
        h.remove()
    covs = [(a / n).float() for a in acc]
    for p, c in zip(paths, covs):
        torch.save(c, p)
    print(f"covariance from {n} tokens", flush=True)
    return covs


# ---------- context prefixes ----------------------------------------------------------------------
def context_templates():
    path = f"{CACHE}/context_templates.json"
    if os.path.exists(path):
        return json.load(open(path))
    torch.manual_seed(0)
    out = ["{}"]
    for length, count in [(5, 10), (10, 10)]:
        g = model.generate(torch.full((count, 1), tok.bos_token_id), do_sample=True, top_k=5,
                           max_new_tokens=length, pad_token_id=tok.eos_token_id)
        for row in g:
            s = tok.decode(row[1:], skip_special_tokens=True).replace("{", " ").replace("}", " ")
            out.append(s + ". {}")
    json.dump(out, open(path, "w"), indent=1)
    return out


# ---------- step 1: key ---------------------------------------------------------------------------
def keys_at(layer, texts, subj_idx):
    cap = {}
    h = H[layer].mlp.c_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("k", i[0]))
    ids, mask = batch_ids(texts)
    with torch.no_grad():
        model(ids, attention_mask=mask)
    h.remove()
    return torch.stack([cap["k"][j, subj_idx[j]] for j in range(len(texts))])


# ---------- step 2: value -------------------------------------------------------------------------
def compute_v(layer, prompt, subject, target, templates):
    t_ids = tok(" " + target).input_ids
    texts, sidx, tpos = [], [], []
    for tm in templates:
        pre = tm.format(prompt.format(subject))
        start = len(tm.split("{}")[0])
        texts.append(pre + tok.decode(t_ids[:-1]))
        sidx.append(last_subject_index(pre, subject, start))
        tpos.append(len(tok(pre).input_ids))
    kl_text = f"{subject} is a"
    texts.append(kl_text)
    sidx.append(last_subject_index(kl_text, subject))
    ids, mask = batch_ids(texts)
    n_rw = len(templates)

    delta = torch.zeros(768, requires_grad=True)
    cap = {}

    def edit(m, i, o):
        if "v0" not in cap:
            cap["v0"] = o[0, sidx[0]].detach().clone()
        o = o.clone()
        for j in range(len(texts)):
            o[j, sidx[j]] = o[j, sidx[j]] + delta
        return o

    with torch.no_grad():
        kl_init = model(ids, attention_mask=mask).logits[n_rw, sidx[n_rw]].log_softmax(-1)  # official: subject's last token
    h = H[layer].mlp.c_proj.register_forward_hook(edit)
    opt = torch.optim.Adam([delta], lr=HP["lr"])
    for step in range(HP["steps"]):
        lp = model(ids, attention_mask=mask).logits.log_softmax(-1)
        nll = 0
        for j in range(n_rw):
            for q, t in enumerate(t_ids):
                nll = nll - lp[j, tpos[j] - 1 + q, t]
        nll = nll / (n_rw * len(t_ids))
        kl_now = lp[n_rw, sidx[n_rw]]
        kl = torch.nn.functional.kl_div(kl_init, kl_now, log_target=True, reduction="sum")  # KL(edited || orig), paper Eq. 4
        wd = HP["wd"] * delta.norm() / cap["v0"].norm() ** 2
        loss = nll + HP["kl"] * kl + wd
        if nll.item() < HP["stop_nll"]:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            mx = HP["clamp"] * cap["v0"].norm()
            if delta.norm() > mx:
                delta.mul_(mx / delta.norm())
    h.remove()
    return cap["v0"] + delta.detach(), nll.item(), step


# ---------- step 3: insert ------------------------------------------------------------------------
def rome_edit(layer, rec, templates, C_inv):
    prompt, subject = rec["prompt"], rec["subject"]
    texts = [tm.format(prompt.format(subject)) for tm in templates]
    sidx = [last_subject_index(t, subject, len(tm.split("{}")[0])) for t, tm in zip(texts, templates)]
    k_star = keys_at(layer, texts, sidx).mean(0)
    u = C_inv @ k_star
    u = u / u.norm()
    v_star, nll, steps = compute_v(layer, prompt, subject, rec["target_new"]["str"], templates)
    plain = prompt.format(subject)
    k_p = keys_at(layer, [plain], [last_subject_index(plain, subject)])[0]
    W = H[layer].mlp.c_proj.weight
    cur = k_p @ W + H[layer].mlp.c_proj.bias
    right = (v_star - cur) / (k_p @ u)
    dW = u[:, None] @ right[None, :]
    W.add_(dW)
    err = ((k_p @ W + H[layer].mlp.c_proj.bias) - v_star).norm() / v_star.norm()
    return dW, nll, steps, err.item()


def evaluate(case):
    r = case["requested_rewrite"]
    new, true = r["target_new"]["str"], r["target_true"]["str"]
    groups = {"ES": [r["prompt"].format(r["subject"])], "PS": case["paraphrase_prompts"],
              "NS": case["neighborhood_prompts"]}
    flat = [p for g in groups.values() for p in g]
    nn_ = mean_nll(flat, [new] * len(flat))
    nt = mean_nll(flat, [true] * len(flat))
    out, i = {}, 0
    for g, ps in groups.items():
        wins = [(nn_[i + j] < nt[i + j]) if g != "NS" else (nt[i + j] < nn_[i + j]) for j in range(len(ps))]
        out[g] = sum(wins) / len(wins)
        i += len(ps)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    data = json.load(open("data/counterfact/counterfact.json"))[: a.n]
    templates = context_templates()
    covs = covariances()
    for layer in a.layers:
        path = f"results/cf_{a.tag}_l{layer}.jsonl"
        done = {json.loads(l)["case_id"] for l in open(path)} if os.path.exists(path) else set()
        C = covs[layer].double()
        C_inv = torch.linalg.inv(C + 1e-6 * C.diagonal().mean() * torch.eye(3072, dtype=C.dtype)).float()
        t0 = time.time()
        for case in data:
            if case["case_id"] in done:
                continue
            rec = case["requested_rewrite"]
            pre = evaluate(case)
            orig = H[layer].mlp.c_proj.weight.detach().clone()
            try:
                dW, nll, steps, err = rome_edit(layer, rec, templates, C_inv)
                post = evaluate(case)
            finally:
                with torch.no_grad():
                    H[layer].mlp.c_proj.weight.copy_(orig)
            row = {"case_id": case["case_id"], "layer": layer, "pre": pre, "post": post,
                   "fit_nll": nll, "steps": steps + 1, "insert_err": err}
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
        print(f"layer {layer}: {len(data)} cases, {time.time() - t0:.0f}s", flush=True)
        summary(path)


def summary(path):
    rows = [json.loads(l) for l in open(path)]
    def m(k, ph):
        return 100 * sum(r[ph][k] for r in rows) / len(rows)
    for ph in ("pre", "post"):
        es, ps, ns = m("ES", ph), m("PS", ph), m("NS", ph)
        s = 3 / (1 / max(es, 1e-9) + 1 / max(ps, 1e-9) + 1 / max(ns, 1e-9))
        print(f"  {ph:4s} n={len(rows)}  S={s:5.1f}  ES={es:5.1f}  PS={ps:5.1f}  NS={ns:5.1f}", flush=True)
    print(f"  max insert error {max(r['insert_err'] for r in rows):.2e}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--summary"]:
        for p in sys.argv[2:]:
            print(p); summary(p)
    else:
        main()
