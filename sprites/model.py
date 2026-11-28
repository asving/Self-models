"""A small causal transformer.  forward() returns logits and the residual stream after every layer."""
import torch, torch.nn as nn, torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        B, L, d = x.shape; q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, L, d))
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, vocab, n_out, max_len, d=128, layers=4, heads=4, value_head=False):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, n_out)
        self.value = nn.Linear(d, 1) if value_head else None
    def forward(self, x, return_hidden=False):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device)); hs = [h]
        for b in self.blocks: h = b(h); hs.append(h)
        z = self.ln(h); out = self.head(z)
        val = self.value(z).squeeze(-1) if self.value is not None else None
        return (out, val, hs) if return_hidden else (out, val)
