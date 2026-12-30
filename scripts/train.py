"""Train the small PHOTON-shaped model or the same-size normal model on encoded TinyStories.
usage: scripts/train.py --model hierarchical|normal --data <dir> --out <dir> [--steps 8000 --bs 128 --T 512 --lr 1e-3]"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # so it runs without installing the package

from photon import model as pr
from photon import names

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="hierarchical (both decode modes), normal, or hierarchical_fast / hierarchical_closed (one mode only)")
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=8000)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--T", type=int, default=512)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=300)
ap.add_argument("--eval-every", type=int, default=500)
ap.add_argument("--device", default="cuda")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
a.model = names.train_model(a.model)
pr.VOCAB = 4096
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = torch.device(a.device)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
train = np.load(Path(a.data) / "train.npy", mmap_mode="r")
valid = np.load(Path(a.data) / "valid.npy", mmap_mode="r")
# the normal model predicts token i+1 from tokens up to i, so it reads T+1 tokens to score the same T targets
# minus the first; PHOTON scores all T tokens of the window. Both are reported per scored token.
extra = 1 if a.model == "vanilla" else 0
model = (pr.Vanilla if a.model == "vanilla" else pr.Photon)("tiny", max_len=a.T + 16).to(dev)
MODE = {"photon": "open", "photon_closed": "closed", "photon_dual": "dual"}.get(a.model)
n_params = pr.count(model)
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
other = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.1), dict(params=other, weight_decay=0.0)], lr=a.lr, betas=(0.9, 0.95))
amp = dev.type == "cuda"


def batch(arr, rng):
    idx = rng.integers(0, len(arr) - a.T - 1, a.bs)
    x = np.stack([arr[i : i + a.T + extra] for i in idx]).astype(np.int64)
    return torch.from_numpy(x).to(dev)


def lr_at(s):
    if s < a.warmup:
        return a.lr * (s + 1) / a.warmup
    return a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))


@torch.no_grad()
def evaluate(n=40, mode=None):
    model.eval()
    rng = np.random.default_rng(1234)  # same validation windows every time and for both models
    tot = 0.0
    for _ in range(n):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            x = batch(valid, rng)
            tot += (model.loss(x, mode) if mode else model.loss(x)).item()
    model.train()
    return tot / n


log = []
rng = np.random.default_rng(a.seed)
t0 = time.time()
for s in range(a.steps + 1):
    if s % a.eval_every == 0 or s == a.steps:
        if MODE == "dual":
            vo, vc = evaluate(mode="open"), evaluate(mode="closed")
            v = vc
            row = dict(step=s, val_ppl_open=round(math.exp(vo), 3), val_ppl_closed=round(math.exp(vc), 3))
        else:
            v = evaluate(mode=MODE)
            row = dict(step=s, val_loss=round(v, 4), val_ppl=round(math.exp(v), 3))
        row.update(minutes=round((time.time() - t0) / 60, 1), tokens_seen=s * a.bs * a.T)
        log.append(row)
        print(json.dumps(row), flush=True)
        torch.save(model.state_dict(), out / "last.pt")
        json.dump(dict(args=vars(a), params=n_params, log=log), open(out / "log.json", "w"), indent=1)
        if s == a.steps:
            break
    for g in opt.param_groups:
        g["lr"] = lr_at(s)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        loss = model.loss(batch(train, rng), MODE) if MODE else model.loss(batch(train, rng))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if s % 100 == 0:
        print(f"step {s} loss {loss.item():.4f} lr {lr_at(s):.2e} {(time.time() - t0) / 60:.1f} min", flush=True)
