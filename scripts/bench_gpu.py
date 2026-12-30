"""GPU timing of the three decoders (random weights, eager PyTorch, bf16), same token counts as the chip runs.
usage: scripts/bench_gpu.py --size tiny --vocab 4096 --n-in 128 --n-out 384 --batches 32,128,512,2048 --out gpu_tiny.json"""

import argparse
import json
import time

import torch

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # so it runs without installing the package

from photon import model as pr

ap = argparse.ArgumentParser()
ap.add_argument("--size", default="tiny")
ap.add_argument("--vocab", type=int, default=4096)
ap.add_argument("--heads", type=int, default=None)
ap.add_argument("--n-in", type=int, default=128)
ap.add_argument("--n-out", type=int, default=384)
ap.add_argument("--batches", default="32,128,512")
ap.add_argument("--models", default="photon_closed,photon_open,vanilla")
ap.add_argument("--out", default="gpu.json")
a = ap.parse_args()
pr.VOCAB = a.vocab
if a.heads:
    pr.OPTS["heads"] = a.heads
dev = torch.device("cuda")
rows = []
for name in a.models.split(","):
    m = (pr.Vanilla if name == "vanilla" else pr.Photon)(a.size, max_len=a.n_in + a.n_out + 16).to(dev, torch.bfloat16).eval()
    for b in map(int, a.batches.split(",")):
        prompt = torch.randint(0, a.vocab, (b, a.n_in), device=dev)
        best = 0.0
        try:
            for rep in range(3):  # first pass warms up; keep the best of the next two
                torch.cuda.synchronize()
                t = time.perf_counter()
                if name == "vanilla":
                    m.generate(prompt, a.n_out)
                else:
                    m.generate(prompt, a.n_out, name.split("_")[1])
                torch.cuda.synchronize()
                sec = time.perf_counter() - t
                if rep:
                    best = max(best, b * a.n_out / sec)
        except torch.OutOfMemoryError:
            print(json.dumps(dict(model=name, batch=b, error="out of memory")), flush=True)
            torch.cuda.empty_cache()
            break
        row = dict(model=name, size=a.size, batch=b, n_in=a.n_in, n_out=a.n_out, tok_s=round(best, 1), per_stream=round(best / b, 1))
        rows.append(row)
        print(json.dumps(row), flush=True)
    del m
    torch.cuda.empty_cache()
json.dump(dict(args=vars(a), device_name=torch.cuda.get_device_name(0), torch=torch.__version__, rows=rows), open(a.out, "w"), indent=1)
