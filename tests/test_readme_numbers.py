"""Every headline number in the README must be the number in results/. Guards against edits that drift apart."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def hundreds(x):
    return f"{round(x / 100) * 100:,}"


def chip_rows(name, model, mode="read every"):
    return [r for r in load(name)["rows"] if r["model"] == model and r["mode"].startswith(mode)]


SPEEDS = [
    (lambda: load("demo_chips4_closed")["tok_s"], "trained closed-loop, four chips"),
    (lambda: load("demo_chips1_closed")["tok_s"], "trained closed-loop, one chip"),
    (lambda: load("demo_chips4_normal")["tok_s"], "trained normal, four chips"),
    (lambda: load("demo_chips4_fast")["tok_s"], "trained fast mode, four chips"),
    (lambda: chip_rows("chips1_tiny_closed", "photon_closed")[0]["tok_s"], "tiny closed-loop, one chip"),
    (lambda: chip_rows("chips4_tiny_closed", "photon_closed")[0]["tok_s"], "tiny closed-loop, four chips"),
    (lambda: chip_rows("chips4_tiny_fast_and_normal", "vanilla", "read every")[0]["tok_s"], "tiny normal, four chips"),
    (lambda: chip_rows("chips1_600m_closed", "photon_closed")[0]["tok_s"], "600M closed-loop, one chip"),
    (lambda: chip_rows("chips4_600m_closed", "photon_closed")[0]["tok_s"], "600M closed-loop, four chips"),
    (lambda: chip_rows("chips1_600m_fast_and_normal", "vanilla", "read every")[0]["tok_s"], "600M normal, one chip"),
    (lambda: chip_rows("chips4_600m_fast_and_normal", "vanilla", "read every")[0]["tok_s"], "600M normal, four chips"),
]


@pytest.mark.parametrize("get,what", SPEEDS, ids=[w for _, w in SPEEDS])
def test_chip_speed_is_in_readme(get, what):
    assert hundreds(get()) in README, f"{what}: {hundreds(get())} tok/s is not in the README"


@pytest.mark.parametrize("size", ["tiny", "600m"])
def test_gpu_speeds_are_in_readme(size):
    for row in load(f"gpu_{size}")["rows"]:
        if row["batch"] >= 32:
            assert hundreds(row["tok_s"]) in README, f"GPU {size} {row['model']} batch {row['batch']}"


def test_quality_numbers_are_in_readme():
    closed, fast, fast_only = load("quality_closed"), load("quality_fast_two_mode_weights"), load("quality_fast_only_weights")
    for value in (closed["photon_ppl"], closed["vanilla_ppl"], fast["photon_ppl"]):
        assert f"{value:.2f}" in README
    assert f"{fast_only['photon_ppl']:.1f}" in README
    for value in (closed["judge_loss_photon"], closed["judge_loss_vanilla"], fast["judge_loss_photon"], closed["judge_loss_real_text"]):
        assert f"{value:.2f}" in README


def test_chips_agree_and_match_host():
    for name in ("demo_chips4_closed", "demo_chips4_normal", "demo_chips4_fast"):
        assert load(name)["chips_agree"] is True
    assert f"{round(load('demo_chips4_closed')['same_as_host_first_16'] * 100)}%" in README
    assert f"{round(load('demo_chips4_normal')['same_as_host_first_16'] * 100)}%" in README


def test_chip_checks_pass_the_stated_bar():
    closed, fast = load("check_tiny_closed"), load("check_tiny_fast")
    values = [closed["closed_first_latent_pcc"], closed["closed_first_logits_pcc"], fast["dec2_latents_pcc"],
              fast["dec1_first_logits_pcc"], fast["encode_state_pcc"], fast["worst_stream_pcc"]]
    assert min(values) > 0.999
