"""Causal transformer with position = slot embedding + time embedding (so every sprite's token shares a time code)."""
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
    def __init__(self, vocab, n_out, slot, time, d=128, layers=4, heads=4):
        super().__init__()
        self.tok, self.se, self.te = nn.Embedding(vocab, d), nn.Embedding(int(slot.max()) + 1, d), nn.Embedding(int(time.max()) + 1, d)
        self.register_buffer('slot', torch.as_tensor(slot)); self.register_buffer('time', torch.as_tensor(time))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)]); self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, n_out)
    def forward(self, x, return_hidden=False, patch=None):
        """patch = (layer, index, vector (B,d) or (d,)): added to the residual stream after that layer at that token."""
        L = x.shape[1]; h = self.tok(x) + self.se(self.slot[:L]) + self.te(self.time[:L]); hs = [h]
        for li, b in enumerate(self.blocks):
            h = b(h)
            if patch is not None and patch[0] == li + 1:
                h = h.clone(); h[:, patch[1]] = h[:, patch[1]] + patch[2]
            hs.append(h)
        out = self.head(self.ln(h)); return (out, hs) if return_hidden else out
