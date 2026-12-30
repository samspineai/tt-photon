"""Trained small model writing stories on the chip(s): 32 streams per chip, greedy decoding.
usage: chip/demo_tt.py --model hierarchical|normal --ckpt last.pt --data <dir with tokenizer.json, valid.npy> [--chips 1] [--n-out 192]
Prints tok/s, agreement with the same weights run in PyTorch on the host, and a few stories."""

import argparse
import json
import time

import numpy as np
import torch
import ttnn
from tokenizers import Tokenizer

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # so it runs without installing the package

from photon import model as pr
from photon import names
from photon.tt_single import CFG
from photon.tt_streams import TtPhotonB, TtVanillaB, read, use_mesh

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--chips", type=int, default=1)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--n-in", type=int, default=64)
ap.add_argument("--n-out", type=int, default=192)
ap.add_argument("--lead", type=int, default=12, help="story tokens given as the prompt")
ap.add_argument("--mode", default="closed", choices=["closed", "fast", "open"], help="closed-loop (default) or fast; open is the old name for fast")
ap.add_argument("--wdtype", default="bfp8")
ap.add_argument("--fidelity", default="hifi2")
ap.add_argument("--out", default="demo.json")
a = ap.parse_args()
a.mode, a.model = names.mode(a.mode), names.model(a.model)
CFG["wdtype"] = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}[a.wdtype]
CFG["fidelity"] = {"hifi4": ttnn.MathFidelity.HiFi4, "hifi2": ttnn.MathFidelity.HiFi2}[a.fidelity]
pr.VOCAB = 4096
B = a.batch
tok = Tokenizer.from_file(f"{a.data}/tokenizer.json")
valid = np.load(f"{a.data}/valid.npy")
# prompts: the tail of one validation story, the end-of-story mark, then the first `lead` tokens of the next story
starts = np.flatnonzero(valid == 0)
starts = starts[(starts > a.n_in) & (starts < len(valid) - 600)][10 :: max(1, len(starts) // (B + 20))][:B]
assert len(starts) == B
prompt = torch.from_numpy(np.stack([valid[s + 1 + a.lead - a.n_in : s + 1 + a.lead] for s in starts]).astype(np.int64))

total = a.n_in + a.n_out
if a.model == "photon":
    ref = pr.Photon("tiny", max_len=((total + 255) // 256) * 256).eval()
else:
    ref = pr.Vanilla("tiny", max_len=((total + 63) // 64) * 64).eval()
ref.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=False)
with torch.no_grad():
    want = ref.generate(prompt, a.n_out, a.mode) if a.model == "photon" else ref.generate(prompt, a.n_out)

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, a.chips), trace_region_size=400_000_000)
use_mesh(dev, a.chips)
res = {}
try:
    if a.model == "photon":
        tt = TtPhotonB(dev, ref, B, a.mode)
        n0 = a.n_in // 16
        for c in range(n0):
            tt.prefill_chunk(prompt[:, c * 16 : (c + 1) * 16], c)
        ttnn.synchronize_device(dev)
        tt.capture()
        tt.prefill_chunk(prompt[:, -16:], n0 - 1)
        ttnn.synchronize_device(dev)
        outs = []
        t = time.perf_counter()
        for c in range(a.n_out // 16):
            toks = tt.cycle(n0 + c)
            outs.append([read(x) for x in toks])
        ttnn.synchronize_device(dev)
        sec = time.perf_counter() - t
        # each read is [chips, 4B]; chip 0 carries the same streams as the others
        per_chip = [torch.cat([tt.tokens([x[ch : ch + 1].long() for x in o]) for o in outs], 1) for ch in range(a.chips)]
    else:
        tt = TtVanillaB(dev, ref, B)
        for i in range(a.n_in):
            tt.set_ids(prompt[:, i])
            tt.step(i)
        ttnn.synchronize_device(dev)
        tt.capture()
        tt.set_ids(prompt[:, -1])
        ttnn.synchronize_device(dev)
        outs = []
        t = time.perf_counter()
        for i in range(a.n_out):  # step i reads the token at position n_in - 1 + i and writes the next one
            outs.append(read(tt.step(a.n_in - 1 + i)).long())
        ttnn.synchronize_device(dev)
        sec = time.perf_counter() - t
        per_chip = [torch.stack([o[ch] for o in outs], 1) for ch in range(a.chips)]
    got = per_chip[0]
    streams = B * a.chips
    res = dict(
        model=a.model + ("_" + a.mode if a.model == "photon" else ""), chips=a.chips, streams=streams, n_out=a.n_out, wdtype=a.wdtype, fidelity=a.fidelity,
        tok_s=round(streams * a.n_out / sec, 1), per_stream=round(a.n_out / sec, 1),
        chips_agree=all(bool((p == got).all()) for p in per_chip),
        same_as_host_first_16=round(float((got[:, :16] == want[:, :16]).float().mean()), 4),
        same_as_host_all=round(float((got == want).float().mean()), 4),
        streams_identical_to_host=int((got == want).all(1).sum()),
    )
    print(json.dumps(res), flush=True)

    def text(ids):
        ids = ids.tolist()
        if 0 in ids:
            ids = ids[: ids.index(0)]
        return tok.decode(ids)

    res["stories"] = []
    for b in range(B):
        lead = prompt[b, -a.lead :]
        res["stories"].append(dict(prompt=text(lead), chip=text(got[b]), host=text(want[b])))
    for s in res["stories"][:3]:
        print("PROMPT:", s["prompt"], "\nCHIP  :", s["chip"][:500], "\n", flush=True)
finally:
    json.dump(res, open(a.out, "w"), indent=1)
    ttnn.close_mesh_device(dev)
