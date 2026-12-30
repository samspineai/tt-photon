"""The PyTorch reference: parameter counts, the cache, and that training and generation are the same model."""

import pytest
import torch

from photon import model as pr

PAPER = {("600m", "vanilla"): 610_915_968, ("600m", "photon"): 646_399_104, ("1.2b", "photon"): 1_229_531_520}


@pytest.fixture(autouse=True)
def _settings():
    old_vocab, old_rope = pr.VOCAB, pr.OPTS["rope"]
    torch.manual_seed(0)
    yield
    pr.VOCAB, pr.OPTS["rope"] = old_vocab, old_rope


@pytest.mark.slow
@pytest.mark.parametrize("size,kind", list(PAPER))
def test_parameter_counts_match_the_paper(size, kind):
    m = (pr.Vanilla if kind == "vanilla" else pr.Photon)(size)
    # our learned start latent and mode flag (one vector each) are not in the paper's table
    extra = 2 * pr.SIZES[size]["dim"] if kind == "photon" else 0
    assert pr.count(m) - extra == PAPER[(size, kind)]


def test_tiny_parameter_counts():
    pr.VOCAB = 4096
    assert pr.count(pr.Photon("tiny")) == 61_365_760
    assert pr.count(pr.Vanilla("tiny")) == 58_737_152


def test_cached_steps_equal_one_full_pass():
    s = pr.Stack(64, 128, 4, 2, 32).double()
    x = torch.randn(3, 20, 64, dtype=torch.double)
    s.reset(3)
    full = s(x, 0)
    s.reset(3)
    parts = torch.cat([s(x[:, :7], 0), s(x[:, 7:8], 7), s(x[:, 8:16], 8), s(x[:, 16:], 16)], 1)
    assert (full - parts).abs().max().item() < 1e-9


def test_stack_does_not_see_the_future():
    s = pr.Stack(64, 128, 4, 2, 32).double()
    x = torch.randn(3, 20, 64, dtype=torch.double)
    s.reset(3)
    a = s(x[:, :10], 0)[:, :5]
    s.reset(3)
    b = s(x[:, :5], 0)
    assert (a - b).abs().max().item() < 1e-9


@pytest.mark.parametrize("rope", [True, False])
@torch.no_grad()
def test_fast_mode_training_pass_matches_generation(rope):
    pr.VOCAB, pr.OPTS["rope"] = 4096, rope
    p = pr.Photon("tiny", max_len=256).double().eval()
    toks = torch.randint(0, pr.VOCAB, (3, 64))
    gen = p.generate(toks[:, :48], 16)
    full = torch.cat([toks[:, :48], gen], 1)
    lg = p.logits(full)
    assert int((lg[:, 48:].argmax(-1) == gen).sum()) == 48
    # changing the tokens of chunk 3 must not change the logits of chunks 0 to 2
    alt = full.clone()
    alt[:, 48:] = torch.randint(0, pr.VOCAB, (3, 16))
    assert (p.logits(alt)[:, :48] - lg[:, :48]).abs().max().item() < 1e-9
    # a token must not see later tokens of its own 4-token unit
    alt = full.clone()
    alt[:, 3] = (alt[:, 3] + 1) % pr.VOCAB
    assert (p.logits(alt)[:, :3] - lg[:, :3]).abs().max().item() < 1e-9


@pytest.mark.parametrize("rope", [True, False])
@torch.no_grad()
def test_closed_mode_training_pass_matches_generation(rope):
    pr.VOCAB, pr.OPTS["rope"] = 4096, rope
    p = pr.Photon("tiny", max_len=256).double().eval()
    toks = torch.randint(0, pr.VOCAB, (3, 64))
    gen = p.generate(toks[:, :48], 16, mode="closed")
    full = torch.cat([toks[:, :48], gen], 1)
    lg = p.logits(full, "closed")
    assert int((lg[:, 48:].argmax(-1) == gen).sum()) == 48
    alt = full.clone()
    alt[:, 7] = (alt[:, 7] + 1) % pr.VOCAB  # last token of unit 1
    new = p.logits(alt, "closed")
    assert (new[:, :8] - lg[:, :8]).abs().max().item() < 1e-9  # units 0 and 1 must not see it
    assert (new[:, 8:12] - lg[:, 8:12]).abs().max().item() > 1e-6  # unit 2 must see it


@pytest.mark.parametrize("rope", [True, False])
@torch.no_grad()
def test_normal_model_training_pass_matches_generation(rope):
    pr.VOCAB, pr.OPTS["rope"] = 4096, rope
    v = pr.Vanilla("tiny", max_len=128).double().eval()
    t = torch.randint(0, pr.VOCAB, (2, 20))
    g = v.generate(t, 6)
    lg = v.logits(torch.cat([t, g], 1))
    assert int((lg[:, 19:25].argmax(-1) == g).sum()) == 12


def test_every_parameter_gets_a_gradient():
    pr.VOCAB = 4096
    p, v = pr.Photon("tiny"), pr.Vanilla("tiny")
    x = torch.randint(0, pr.VOCAB, (2, 64))
    p.loss(x, "dual").backward()
    v.loss(x).backward()
    assert not [n for n, q in p.named_parameters() if q.grad is None]
    assert not [n for n, q in v.named_parameters() if q.grad is None]
