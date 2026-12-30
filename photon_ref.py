"""PHOTON-shaped language model with random weights, for speed tests only.

Shapes follow Tables 2, 3, 6 and 7 of arXiv 2512.20687 (PHOTON, two levels, chunks 4 and 4).
Nothing here is trained: the output text is noise. The point is to time the same amount
of work per generated token that the trained model would do.

Generation per 16 tokens (one level-2 chunk), as read from sections 2.1 and 2.3 of the paper:
  dec2: converter makes R=2 conditioning vectors, then 4 level-1 latents, feeding its own outputs back
  dec1: for each of those 4 latents (run as a batch), converter makes 2 vectors, then 4 tokens
  enc1: the 16 new tokens become 4 units, one pass over the level-1 history
  enc2: those 4 units become 1 unit, one step over the level-2 history
"""

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {
    # small trainable size, chip-friendly: 8 heads of 64, widths in whole 32-wide tiles
    "tiny": dict(dim=512, ffn=1536, heads=8, layers=4, vanilla_layers=16, emb=128),
    "600m": dict(dim=1664, ffn=4096, heads=32, layers=4, vanilla_layers=16, emb=416),
    "1.2b": dict(dim=1920, ffn=5120, heads=32, layers=6, vanilla_layers=24, emb=480),
}
VOCAB = 32000
# Chip-friendly variant for checks: OPTS["heads"] = 26 gives 64-wide heads (same matrices, same parameter count);
# OPTS["rope"] = False drops the rotary position step.
OPTS = {"heads": None, "rope": True}
C1 = 4
C2 = 4
R = 2


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * self.weight


def rope_table(head_dim, max_len):
    inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    ang = torch.outer(torch.arange(max_len).float(), inv)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, cos, sin):
    # x: [B, H, N, D]; cos, sin: [N, D/2]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    def __init__(self, dim, ffn, heads):
        super().__init__()
        self.h = heads
        self.n1 = RMSNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.n2 = RMSNorm(dim)
        self.w1 = nn.Linear(dim, ffn, bias=False)
        self.w3 = nn.Linear(dim, ffn, bias=False)
        self.w2 = nn.Linear(ffn, dim, bias=False)

    def forward(self, x, kc, vc, pos, cos, sin):
        # x: [B, N, D] new positions pos..pos+N-1; kc, vc: [B, H, Tmax, d] caches written in place
        B, N, D = x.shape
        y = self.n1(x)
        q = self.q(y).view(B, N, self.h, -1).transpose(1, 2)
        k = self.k(y).view(B, N, self.h, -1).transpose(1, 2)
        v = self.v(y).view(B, N, self.h, -1).transpose(1, 2)
        if OPTS["rope"]:
            c, s = cos[pos : pos + N], sin[pos : pos + N]
            q = apply_rope(q, c, s)
            k = apply_rope(k, c, s)
        kc[:, :, pos : pos + N] = k
        vc[:, :, pos : pos + N] = v
        K, V = kc[:, :, : pos + N], vc[:, :, : pos + N]
        if N == 1:
            a = F.scaled_dot_product_attention(q, K, V)
        else:
            mask = torch.ones(N, pos + N, dtype=torch.bool, device=x.device).tril(pos)
            a = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        x = x + self.o(a.transpose(1, 2).reshape(B, N, D))
        y = self.n2(x)
        return x + self.w2(F.silu(self.w1(y)) * self.w3(y))


def block_full(b, x, cos, sin):
    """Whole-sequence causal pass, no cache (training and checks). Same weights as Block.forward."""
    B, N, D = x.shape
    y = b.n1(x)
    q = b.q(y).view(B, N, b.h, -1).transpose(1, 2)
    k = b.k(y).view(B, N, b.h, -1).transpose(1, 2)
    v = b.v(y).view(B, N, b.h, -1).transpose(1, 2)
    if OPTS["rope"]:
        q = apply_rope(q, cos[:N], sin[:N])
        k = apply_rope(k, cos[:N], sin[:N])
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    x = x + b.o(a.transpose(1, 2).reshape(B, N, D))
    y = b.n2(x)
    return x + b.w2(F.silu(b.w1(y)) * b.w3(y))


class Stack(nn.Module):
    """Causal LLaMA-style stack with a preallocated key/value cache."""

    def __init__(self, dim, ffn, heads, layers, max_len):
        super().__init__()
        heads = OPTS["heads"] or heads
        self.blocks = nn.ModuleList(Block(dim, ffn, heads) for _ in range(layers))
        self.norm = RMSNorm(dim)
        self.dim, self.heads, self.max_len = dim, heads, max_len
        cos, sin = rope_table(dim // heads, max_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.kc = self.vc = None

    def reset(self, batch):
        p = self.norm.weight
        shape = (len(self.blocks), batch, self.heads, self.max_len, self.dim // self.heads)
        if self.kc is None or self.kc.shape != shape:
            self.kc = torch.zeros(shape, device=p.device, dtype=p.dtype)
            self.vc = torch.zeros(shape, device=p.device, dtype=p.dtype)

    def cache_bytes(self, batch, used_len):
        d = self.dim // self.heads
        return 2 * len(self.blocks) * batch * self.heads * used_len * d * self.norm.weight.element_size()

    def forward(self, x, pos):
        for i, b in enumerate(self.blocks):
            x = b(x, self.kc[i], self.vc[i], pos, self.cos, self.sin)
        return self.norm(x)

    def full(self, x):
        for b in self.blocks:
            x = block_full(b, x, self.cos, self.sin)
        return self.norm(x)


class Vanilla(nn.Module):
    def __init__(self, size="600m", max_len=2304):
        super().__init__()
        s = SIZES[size]
        self.emb = nn.Embedding(VOCAB, s["dim"])
        self.stack = Stack(s["dim"], s["ffn"], s["heads"], s["vanilla_layers"], max_len)
        self.head = nn.Linear(s["dim"], VOCAB, bias=False)

    @torch.no_grad()
    def generate(self, prompt, n_new):
        B, T = prompt.shape
        self.stack.reset(B)
        x = self.stack(self.emb(prompt), 0)
        tok = self.head(x[:, -1:]).argmax(-1)
        out = [tok]
        for i in range(n_new - 1):
            x = self.stack(self.emb(tok), T + i)
            tok = self.head(x).argmax(-1)
            out.append(tok)
        return torch.cat(out, 1)

    def kv_bytes(self, batch, length):
        return self.stack.cache_bytes(batch, length)

    def logits(self, tokens):
        """Training pass: logits[:, i] predicts tokens[:, i + 1]."""
        return self.head(self.stack.full(self.emb(tokens)))

    def loss(self, tokens):
        lg = self.logits(tokens[:, :-1])
        return F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tokens[:, 1:].reshape(-1))


class Photon(nn.Module):
    def __init__(self, size="600m", max_len=2304):
        super().__init__()
        s = SIZES[size]
        d = s["dim"]
        a = (d, s["ffn"], s["heads"], s["layers"])
        self.d = d
        self.emb_in = nn.Embedding(VOCAB, s["emb"])
        self.enc1 = Stack(*a, max_len // C1)
        self.chunk2_norm = RMSNorm(d * C2)
        self.chunk2 = nn.Linear(d * C2, d)
        self.enc2 = Stack(*a, max_len // (C1 * C2))
        self.conv2 = nn.Linear(d, R * d)
        self.dec2 = Stack(*a, R + C2)
        self.conv1 = nn.Linear(d, R * d)
        self.emb_dec = nn.Embedding(VOCAB, d)
        self.dec1 = Stack(*a, R + C1)
        self.head = nn.Linear(d, VOCAB, bias=False)
        self.start2 = nn.Parameter(torch.zeros(d))
        # added to the level-2 conditioning in "open" mode so one set of weights can tell the two modes apart
        self.open_flag = nn.Parameter(torch.zeros(d))

    def _encode(self, tokens, pos1, pos2):
        # tokens: [B, 16*n] new tokens; returns the last level-2 state [B, 1, D]
        B, T = tokens.shape
        a1 = self.emb_in(tokens).view(B, T // C1, self.d)
        x1 = self.enc1(a1, pos1)
        a2 = self.chunk2(self.chunk2_norm(x1.reshape(B, T // (C1 * C2), self.d * C2)))
        x2 = self.enc2(a2, pos2)
        return x2[:, -1:]

    def _dec2(self, x2):
        # x2: [B, 1, D] -> 4 level-1 latents [B, 4, D]
        B = x2.shape[0]
        u = self.conv2(x2 + self.open_flag.to(x2.dtype)).view(B, R, self.d)
        y = self.dec2(u, 0)[:, -1:]
        outs = [y]
        for j in range(C2 - 1):
            y = self.dec2(y, R + j)
            outs.append(y)
        return torch.cat(outs, 1)

    def _dec1(self, x1):
        # x1: [B, 4, D] -> 16 tokens [B, 16]; the 4 chunks run as one batch
        B = x1.shape[0]
        u = self.conv1(x1.reshape(B * C2, 1, self.d)).view(B * C2, R, self.d)
        tok = self.head(self.dec1(u, 0)[:, -1:]).argmax(-1)
        outs = [tok]
        for j in range(C1 - 1):
            tok = self.head(self.dec1(self.emb_dec(tok), R + j)).argmax(-1)
            outs.append(tok)
        return torch.cat(outs, 1).view(B, C1 * C2)

    @torch.no_grad()
    def generate_closed(self, prompt, n_new):
        """Closed-loop mode: 4 tokens at a time. Each 4-token unit is encoded as soon as it is written, and the
        level-2 decoder reads those true states instead of its own guesses. Slower than generate(), better text."""
        B, T = prompt.shape
        step, d = C1 * C2, self.d
        assert T % step == 0 and n_new % step == 0
        self.enc1.reset(B)
        self.enc2.reset(B)
        self.dec2.reset(B)
        self.dec1.reset(B)
        x2 = self._encode(prompt, 0, 0)
        out = []
        for g in range(n_new // step):
            p = T + g * step
            x1s = []
            for j in range(C2):
                if j == 0:
                    z = self.dec2(self.conv2(x2).view(B, R, d), 0)[:, -1:]
                else:
                    z = self.dec2(x1s[-1], R + j - 1)
                u = self.conv1(z).view(B, R, d)
                tok = self.head(self.dec1(u, 0)[:, -1:]).argmax(-1)
                unit = [tok]
                for i in range(C1 - 1):
                    tok = self.head(self.dec1(self.emb_dec(tok), R + i)).argmax(-1)
                    unit.append(tok)
                unit = torch.cat(unit, 1)
                out.append(unit)
                x1s.append(self.enc1(self.emb_in(unit).view(B, 1, d), p // C1 + j))
            a2 = self.chunk2(self.chunk2_norm(torch.cat(x1s, 1).reshape(B, 1, d * C2)))
            x2 = self.enc2(a2, p // step)
        return torch.cat(out, 1)

    @torch.no_grad()
    def generate(self, prompt, n_new, mode="open"):
        if mode == "closed":
            return self.generate_closed(prompt, n_new)
        B, T = prompt.shape
        step = C1 * C2
        assert T % step == 0 and n_new % step == 0
        self.enc1.reset(B)
        self.enc2.reset(B)
        self.dec2.reset(B)
        self.dec1.reset(B * C2)
        x2 = self._encode(prompt, 0, 0)
        out = []
        for g in range(n_new // step):
            new = self._dec1(self._dec2(x2))
            out.append(new)
            p = T + g * step
            x2 = self._encode(new, p // C1, p // step)
        return torch.cat(out, 1)

    def logits(self, tokens, mode="open"):
        """Training pass over [B, T], T a multiple of 16: logits[:, i] predicts tokens[:, i] itself.

        "open" matches generate(): the 16 tokens of level-2 chunk G see the encoders only through the state after
        chunk G - 1 (a learned start state for G = 0); dec2 feeds back its own outputs; dec1 feeds back the true
        tokens of its own 4-token chunk.
        "closed" matches generate_closed(): dec2 reads the true level-1 states of the units already written in its
        chunk, so a token sees every earlier 4-token unit."""
        B, T = tokens.shape
        d, step = self.d, C1 * C2
        assert T % step == 0
        m2 = T // step
        x1 = self.enc1.full(self.emb_in(tokens).view(B, T // C1, d))
        x2 = self.enc2.full(self.chunk2(self.chunk2_norm(x1.reshape(B, m2, d * C2))))
        prev = torch.cat([self.start2.to(x2.dtype).expand(B, 1, d), x2[:, :-1]], 1)
        if mode == "closed":
            seq = self.conv2(prev.reshape(B * m2, 1, d)).view(B * m2, R, d)
            seq = torch.cat([seq, x1.reshape(B * m2, C2, d)[:, : C2 - 1]], 1)
            x1h = self.dec2.full(seq)[:, R - 1 :].reshape(B * m2 * C2, 1, d)
        else:
            seq = self.conv2((prev + self.open_flag.to(prev.dtype)).reshape(B * m2, 1, d)).view(B * m2, R, d)
            lat = []
            for _ in range(C2):
                y = self.dec2.full(seq)[:, -1:]
                lat.append(y)
                seq = torch.cat([seq, y], 1)
            x1h = torch.cat(lat, 1).reshape(B * m2 * C2, 1, d)
        u = self.conv1(x1h).view(B * m2 * C2, R, d)
        te = self.emb_dec(tokens).view(B * m2 * C2, C1, d)[:, : C1 - 1]
        h = self.dec1.full(torch.cat([u, te], 1))[:, R - 1 :]
        return self.head(h).view(B, T, -1)

    def loss(self, tokens, mode="open"):
        if mode == "dual":
            return 0.5 * (self.loss(tokens, "open") + self.loss(tokens, "closed"))
        lg = self.logits(tokens, mode)
        return F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tokens.reshape(-1))

    def kv_bytes(self, batch, length):
        return (
            self.enc1.cache_bytes(batch, length // C1)
            + self.enc2.cache_bytes(batch, length // (C1 * C2))
            + self.dec2.cache_bytes(batch, R + C2)
            + self.dec1.cache_bytes(batch * C2, R + C1)
        )


def count(m):
    return sum(p.numel() for p in m.parameters())


def bench(model, batch, n_in, n_out, device, reps=2):
    prompt = torch.randint(0, VOCAB, (batch, n_in), device=device)
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device.type, lambda: None)
    model.generate(prompt, min(n_out, 32))  # warm up
    best = math.inf
    for _ in range(reps):
        sync()
        t = time.perf_counter()
        model.generate(prompt, n_out)
        sync()
        best = min(best, time.perf_counter() - t)
    return batch * n_out / best, best
