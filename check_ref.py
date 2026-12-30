"""Checks that can fail: parameter counts match the paper, and the cached decode equals a full pass."""

import torch

from photon_ref import SIZES, Photon, Stack, Vanilla, count

PAPER = {("600m", "vanilla"): 610_915_968, ("600m", "photon"): 646_399_104, ("1.2b", "photon"): 1_229_531_520}

ok = True
for (size, kind), want in PAPER.items():
    m = (Vanilla if kind == "vanilla" else Photon)(size)
    got = count(m)
    extra = 2 * SIZES[size]["dim"] if kind == "photon" else 0  # our start latent and mode flag are not in the paper's table
    line_ok = got - extra == want
    ok &= line_ok
    print(f"{size} {kind}: {got - extra:,} vs paper {want:,} {'OK' if line_ok else 'MISMATCH'}")
    del m

# cache logic: feeding positions in pieces must equal one full causal pass
torch.manual_seed(0)
s = Stack(64, 128, 4, 2, 32).double()
x = torch.randn(3, 20, 64, dtype=torch.double)
s.reset(3)
full = s(x, 0)
s.reset(3)
parts = torch.cat([s(x[:, :7], 0), s(x[:, 7:8], 7), s(x[:, 8:16], 8), s(x[:, 16:], 16)], 1)
err = (full - parts).abs().max().item()
ok &= err < 1e-9
print(f"cached vs full pass max diff {err:.2e} {'OK' if err < 1e-9 else 'MISMATCH'}")

# causality: the first 5 outputs must not change when 5 later positions are added
s.reset(3)
a = s(x[:, :10], 0)[:, :5]
s.reset(3)
b = s(x[:, :5], 0)
causal = (a - b).abs().max().item()
ok &= causal < 1e-9
print(f"future positions do not leak: diff {causal:.2e} {'OK' if causal < 1e-9 else 'MISMATCH'}")

p = Photon("600m")
out = p.generate(torch.randint(0, 32000, (2, 32)), 48)
ok &= tuple(out.shape) == (2, 48)
print("photon generate shape", tuple(out.shape))
v = Vanilla("600m")
out = v.generate(torch.randint(0, 32000, (2, 32)), 8)
ok &= tuple(out.shape) == (2, 8)
print("vanilla generate shape", tuple(out.shape))
print("ALL OK" if ok else "FAILED")
