"""Checks that can fail: the training pass and the cached generation path are the same model."""

import torch

import photon_ref as pr

pr.VOCAB = 4096
torch.manual_seed(0)
ok = True
with torch.no_grad():
    for rope in (True, False):
        pr.OPTS["rope"] = rope
        p = pr.Photon("tiny", max_len=256).double().eval()
        toks = torch.randint(0, pr.VOCAB, (3, 64))
        gen = p.generate(toks[:, :48], 16)
        full = torch.cat([toks[:, :48], gen], 1)
        lg = p.logits(full)
        same = int((lg[:, 48:].argmax(-1) == gen).sum())
        ok &= same == 48
        print(f"photon rope={rope}: training pass reproduces generated tokens {same} of 48")
        gen_c = p.generate(toks[:, :48], 16, mode="closed")
        full_c = torch.cat([toks[:, :48], gen_c], 1)
        lg_c = p.logits(full_c, "closed")
        same = int((lg_c[:, 48:].argmax(-1) == gen_c).sum())
        ok &= same == 48
        alt = full_c.clone()
        alt[:, 7] = (alt[:, 7] + 1) % pr.VOCAB  # last token of unit 1: must not change logits of units 0 and 1
        d3 = (p.logits(alt, "closed")[:, :8] - lg_c[:, :8]).abs().max().item()
        d4 = (p.logits(alt, "closed")[:, 8:12] - lg_c[:, 8:12]).abs().max().item()  # but unit 2 must see it
        ok &= d3 < 1e-9 and d4 > 1e-6
        print(f"  closed mode reproduces generated tokens {same} of 48; no leak {d3:.1e}; next unit sees it {d4:.1e}")
        # causality across level-2 chunks: changing tokens of chunk 3 must not change logits of chunks 0..2
        alt = full.clone()
        alt[:, 48:] = torch.randint(0, pr.VOCAB, (3, 16))
        d = (p.logits(alt)[:, :48] - lg[:, :48]).abs().max().item()
        ok &= d < 1e-9
        # and a token must not see later tokens of its own 4-token chunk
        alt = full.clone()
        alt[:, 3] = (alt[:, 3] + 1) % pr.VOCAB
        d2 = (p.logits(alt)[:, :3] - lg[:, :3]).abs().max().item()
        ok &= d2 < 1e-9
        print(f"  no leak from later chunk {d:.1e}, none from later token in chunk {d2:.1e}")
        v = pr.Vanilla("tiny", max_len=128).double().eval()
        t2 = torch.randint(0, pr.VOCAB, (2, 20))
        g = v.generate(t2, 6)
        lgv = v.logits(torch.cat([t2, g], 1))
        same = int((lgv[:, 19:25].argmax(-1) == g).sum())
        ok &= same == 12
        print(f"vanilla rope={rope}: training pass reproduces generated tokens {same} of 12")
pr.OPTS["rope"] = True
p = pr.Photon("tiny")
v = pr.Vanilla("tiny")
print("params: photon", pr.count(p), "vanilla", pr.count(v))
x = torch.randint(0, pr.VOCAB, (2, 64))
l1, l2 = p.loss(x, "dual"), v.loss(x)
l1.backward(); l2.backward()
nograd = [n for n, q in p.named_parameters() if q.grad is None]
print("losses", round(l1.item(), 3), round(l2.item(), 3), "photon params without gradient:", nograd)
ok &= not nograd
print("ALL OK" if ok else "FAILED")
