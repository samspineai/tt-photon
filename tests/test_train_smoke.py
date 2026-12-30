"""Two training steps of each model on made-up tokens, on the CPU: the training script runs end to end."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("model", ["hierarchical", "normal"])
def test_train_two_steps(tmp_path, model):
    rng = np.random.default_rng(0)
    for split in ("train", "valid"):
        np.save(tmp_path / f"{split}.npy", rng.integers(1, 4096, 20_000).astype(np.uint16))
    out = tmp_path / "run"
    cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--model", model, "--data", str(tmp_path), "--out", str(out),
           "--steps", "2", "--bs", "2", "--T", "64", "--eval-every", "2", "--warmup", "1", "--device", "cpu"]
    done = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stderr[-2000:]
    assert (out / "last.pt").exists()
    log = json.loads((out / "log.json").read_text())
    assert log["log"][-1]["step"] == 2
