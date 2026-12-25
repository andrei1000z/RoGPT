"""RoGPT: un transformer mic (stil LLaMA: RMSNorm, RoPE, SwiGLU) scris de la zero."""
from dataclasses import dataclass, asdict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 32000
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    hidden: int = 2048
    max_len: int = 1024
    rope_theta: float = 10000.0

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight).type_as(x)


def rope_cache(positions, head_dim, theta):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim))
    ang = positions.float().unsqueeze(-1) * inv
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).type_as(x)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_heads = c.n_heads
        self.head_dim = c.dim // c.n_heads
        self.q = nn.Linear(c.dim, c.dim, bias=False)
        self.k = nn.Linear(c.dim, c.dim, bias=False)
        self.v = nn.Linear(c.dim, c.dim, bias=False)
        self.o = nn.Linear(c.dim, c.dim, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v.type_as(q), is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Linear(c.dim, c.hidden, bias=False)
        self.up = nn.Linear(c.dim, c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = RMSNorm(c.dim)
        self.attn = Attention(c)
        self.norm2 = RMSNorm(c.dim)
        self.mlp = MLP(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class RoGPT(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.emb = nn.Embedding(config.vocab_size, config.dim)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.dim)
        self.apply(self._init)
        for block in self.blocks:
            for proj in (block.attn.o, block.mlp.down):
                nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * config.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def hidden_states(self, idx):
        T = idx.shape[1]
        x = self.emb(idx)
        head_dim = self.config.dim // self.config.n_heads
        cos, sin = rope_cache(torch.arange(T, device=idx.device), head_dim, self.config.rope_theta)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)

    def forward(self, idx, targets=None, loss_mask=None, chunk=128):
        """Fără targets: logits. Cu targets: media pierderii, calculată pe bucăți (memorie mică)."""
        h = self.hidden_states(idx)
        if targets is None:
            return F.linear(h, self.emb.weight.type_as(h))
        weight = self.emb.weight.type_as(h)
        total = h.new_zeros((), dtype=torch.float32)
        count = h.new_zeros((), dtype=torch.float32)
        for i in range(0, idx.shape[1], chunk):
            logits = F.linear(h[:, i:i + chunk], weight).float()
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets[:, i:i + chunk].reshape(-1), reduction="none")
            if loss_mask is None:
                total = total + ce.sum()
                count = count + ce.numel()
            else:
                m = loss_mask[:, i:i + chunk].reshape(-1).float()
                total = total + (ce * m).sum()
                count = count + m.sum()
        return total / count.clamp(min=1.0)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def generate(model, ids, max_new=80, temperature=0.8, top_k=40, stop=(), rep_penalty=1.15):
    """Generare simplă, fără cache; bună pentru mostre în timpul antrenării."""
    device = next(model.parameters()).device
    out = list(ids)
    for _ in range(max_new):
        x = torch.tensor([out[-model.config.max_len:]], device=device)
        logits = model(x)[0, -1].float()
        for t in set(out[-64:]):
            logits[t] = logits[t] / rep_penalty if logits[t] > 0 else logits[t] * rep_penalty
        logits = logits / max(temperature, 1e-5)
        v, i = torch.topk(logits, top_k)
        nxt = int(i[torch.multinomial(torch.softmax(v, -1), 1)])
        if nxt in stop:
            break
        out.append(nxt)
    return out[len(ids):]
