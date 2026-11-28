"""A tiny GPT, built like GPT-2 so the tracing/ROME code carries over:
blocks[l].attn, blocks[l].mlp.c_fc (d -> 4d), GELU, blocks[l].mlp.c_proj (4d -> d).
Note: nn.Linear stores weight as [out, in], so c_proj.weight is [d, 4d] (GPT-2's Conv1D is transposed).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {
    "simple":  dict(n_layer=2, d=64,  n_head=4),
    "complex": dict(n_layer=6, d=256, n_head=8),
    "middle":  dict(n_layer=4, d=128, n_head=4),   # stretch goal
}


class Attn(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, D // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.c_fc = nn.Linear(d, 4 * d)
        self.c_proj = nn.Linear(4 * d, d)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d), Attn(d, n_head)
        self.ln2, self.mlp = nn.LayerNorm(d), MLP(d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # residual stream: add, never overwrite
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, block_size, n_layer, d, n_head):
        super().__init__()
        self.cfg = dict(vocab=vocab, block_size=block_size, n_layer=n_layer, d=d, n_head=n_head)
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(block_size, d)
        self.blocks = nn.ModuleList(Block(d, n_head) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        x = self.wte(idx) + self.wpe(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))
