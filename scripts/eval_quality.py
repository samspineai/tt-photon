"""Fair quality comparison on the validation set: both models scored on the same tokens (positions 16..T-1 of the same
windows), plus PHOTON's loss by position inside the 16-token chunk and a judge score: how likely the normal model
finds each model's greedy continuations.
usage: scripts/eval_quality.py --data <dir> --hierarchical runs/hierarchical/last.pt --normal runs/normal/last.pt --out quality.json"""

import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # so it runs without installing the package

from photon import model as pr
from photon import names

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--hierarchical", "--photon", dest="photon", required=True)
ap.add_argument("--normal", "--vanilla", dest="vanilla", required=True)
ap.add_argument("--out", default="quality.json")
ap.add_argument("--T", type=int, default=512)
ap.add_argument("--windows", type=int, default=2048)
ap.add_argument("--device", default="cuda")
ap.add_argument("--mode", default="closed", choices=["closed", "fast", "open"], help="closed-loop (default) or fast; open is the old name for fast")
a = ap.parse_args()
a.mode = names.mode(a.mode)
pr.VOCAB = 4096
dev = torch.device(a.device)
valid = np.load(f"{a.data}/valid.npy")
tok = Tokenizer.from_file(f"{a.data}/tokenizer.json")
P = pr.Photon("tiny", max_len=a.T + 16).to(dev).eval()
V = pr.Vanilla("tiny", max_len=a.T + 16).to(dev).eval()
P.load_state_dict(torch.load(a.photon, map_location=dev, weights_only=True), strict=False)
V.load_state_dict(torch.load(a.vanilla, map_location=dev, weights_only=True))
rng = np.random.default_rng(99)
idx = rng.integers(0, len(valid) - a.T - 1, a.windows)
lp = torch.zeros(a.T, dtype=torch.float64)
lv = torch.zeros(a.T, dtype=torch.float64)
with torch.no_grad():
    for s in range(0, a.windows, 64):
        x = torch.from_numpy(np.stack([valid[i : i + a.T] for i in idx[s : s + 64]]).astype(np.int64)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            gp = P.logits(x, a.mode).float()
            gv = V.logits(x[:, :-1]).float()
        lp += F.cross_entropy(gp.transpose(1, 2), x, reduction="none").sum(0).double().cpu()
        lv[1:] += F.cross_entropy(gv.transpose(1, 2), x[:, 1:], reduction="none").sum(0).double().cpu()
lp /= a.windows
lv /= a.windows
res = dict(
    windows=a.windows, photon_mode=a.mode, scored_positions=f"16..{a.T - 1}",
    photon_loss=round(lp[16:].mean().item(), 4), vanilla_loss=round(lv[16:].mean().item(), 4),
    photon_ppl=round(math.exp(lp[16:].mean().item()), 3), vanilla_ppl=round(math.exp(lv[16:].mean().item()), 3),
    photon_loss_by_position_in_16=[round(lp[16:].view(-1, 16).mean(0)[i].item(), 3) for i in range(16)],
    vanilla_loss_by_position_in_16=[round(lv[16:].view(-1, 16).mean(0)[i].item(), 3) for i in range(16)],
)
# judge: greedy continuations of 256 story openings, scored by the normal model (lower = more natural text)
starts = np.flatnonzero(valid == 0)
starts = starts[(starts > 64) & (starts < len(valid) - 600)][5 :: max(1, len(starts) // 300)][:256]
prompt = torch.from_numpy(np.stack([valid[s + 13 - 64 : s + 13] for s in starts]).astype(np.int64)).to(dev)
with torch.no_grad():
    outs = {"photon": P.generate(prompt, 192, a.mode), "vanilla": V.generate(prompt, 192), "real text": None}
    outs["real text"] = torch.from_numpy(np.stack([valid[s + 13 : s + 13 + 192] for s in starts]).astype(np.int64)).to(dev)
    for name, o in outs.items():
        full = torch.cat([prompt, o], 1)
        g = V.logits(full[:, :-1]).float()
        ce = F.cross_entropy(g[:, 63:].transpose(1, 2), full[:, 64:], reduction="none")
        # only up to each story's end mark
        keep = (torch.cumsum((o == 0).int(), 1) == 0).float()
        res[f"judge_loss_{name.replace(' ', '_')}"] = round(((ce * keep).sum() / keep.sum()).item(), 4)
        ids = o.cpu().tolist()
        grams = [tuple(r[i : i + 4]) for r in ids for i in range(len(r) - 3)]
        res[f"repeated_4grams_{name.replace(' ', '_')}"] = round(1 - len(set(grams)) / len(grams), 4)


def text(ids):
    ids = ids.tolist()
    if 0 in ids:
        ids = ids[: ids.index(0)]
    return tok.decode(ids)


res["samples"] = [
    dict(prompt=text(prompt[b, -12:]), photon=text(outs["photon"][b]), vanilla=text(outs["vanilla"][b])) for b in range(8)
]
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=1))
for s in res["samples"][:2]:
    print("\nPROMPT :", s["prompt"], "\nPHOTON :", s["photon"][:400], "\nNORMAL :", s["vanilla"][:400])
