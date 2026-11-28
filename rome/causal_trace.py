"""Causal tracing on GPT-2 small (ROME, Meng et al. 2022, section 2).

Idea: corrupt the subject tokens with noise so the model forgets the fact.
Then copy ONE clean hidden state back in, and see how much of the answer returns.
States that bring the answer back are where the fact is computed.
"""
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
L = len(model.transformer.h)

N_NOISE = 10   # corrupted copies per prompt
WINDOW = 5     # layers restored together for mlp/attn runs (as in the paper)


def trace(prompt, subject, answer, kind):
    """Return [tokens x layers] probability of `answer` after restoring one state."""
    ids = tok(prompt, return_tensors="pt").input_ids
    T = ids.shape[1]
    pre = prompt[: prompt.index(subject)].rstrip()
    n_before = len(tok(pre).input_ids) if pre else 0
    s0, s1 = n_before, n_before + len(tok((" " if pre else "") + subject).input_ids)
    target = tok(" " + answer).input_ids[0]
    batch = ids.repeat(N_NOISE + 1, 1)  # row 0 = clean, rows 1.. = corrupted
    noise_std = 3 * model.transformer.wte.weight.std().item()
    noise = torch.randn(N_NOISE, s1 - s0, 768) * noise_std

    def noise_hook(_, __, out):
        out = out.clone()
        out[1:, s0:s1] += noise
        return out

    def prob(hooks):
        hs = [mod.register_forward_hook(h) for mod, h in hooks]
        with torch.no_grad():
            p = model(batch).logits[1:, -1].softmax(-1)[:, target].mean().item()
        for h in hs:
            h.remove()
        return p

    base = [(model.transformer.wte, noise_hook)]
    with torch.no_grad():
        clean = model(ids).logits[0, -1].softmax(-1)[target].item()
    corrupted = prob(base)

    def restore(t, layer):
        def hook(_, __, out):
            if isinstance(out, tuple):
                out = (out[0].clone(),) + out[1:]
                out[0][1:, t] = out[0][0, t]
            else:
                out = out.clone()
                out[1:, t] = out[0, t]
            return out
        return hook

    grid = torch.zeros(T, L)
    for t in range(T):
        for l in range(L):
            if kind == "resid":
                mods = [(model.transformer.h[l], restore(t, l))]
            else:
                lo, hi = max(0, l - WINDOW // 2), min(L, l + WINDOW // 2 + 1)
                part = "mlp" if kind == "mlp" else "attn"
                mods = [(getattr(model.transformer.h[k], part), restore(t, k)) for k in range(lo, hi)]
            grid[t, l] = prob(base + mods)
    return clean, corrupted, grid, [tok.decode(i) for i in ids[0]], (s0, s1)


FACTS = [
    ("The Louvre is located in the city of", "Louvre", "Paris"),
    ("Apple iPhone is a product created by", "Apple iPhone", "Apple"),
]

if __name__ == "__main__":
    for n, (prompt, subj, ans) in enumerate(FACTS):
        clean, corrupted, _, _, _ = trace(prompt, subj, ans, "resid")
        print(f"\n{prompt!r}: P({ans}) clean={clean:.3f} corrupted={corrupted:.3f}")
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, kind in zip(axes, ["resid", "mlp", "attn"]):
            _, _, g, toks, (s0, s1) = trace(prompt, subj, ans, kind)
            im = ax.imshow(g.numpy(), cmap="Purples", aspect="auto")
            ax.set_yticks(range(len(toks)), toks)
            ax.set_title(f"restore {kind}")
            ax.set_xlabel("layer")
            fig.colorbar(im, ax=ax)
            last = s1 - 1
            print(f"  {kind}: last subject token {toks[last]!r} best layer {g[last].argmax().item()} ({g[last].max():.3f}); "
                  f"last prompt token best layer {g[-1].argmax().item()} ({g[-1].max():.3f})")
        fig.tight_layout()
        fig.savefig(f"results/trace_{n}.png", dpi=110)
