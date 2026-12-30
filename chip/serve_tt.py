"""Side-by-side demo: type a story opening, and the hierarchical model (closed-loop) and the normal model each
continue it on the chip(s). The page then plays both back with the timings measured on the chips.
usage: chip/serve_tt.py --hierarchical photon_dual.pt --normal vanilla.pt [--tokenizer tokenizer.json] [--chips 1] [--port 8377]

The two models run one after the other on the same chips (each alone, 32 streams per chip, all carrying the same
prompt), so the comparison is like for like. Listens on 127.0.0.1 only."""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import ttnn
from tokenizers import Tokenizer

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # so it runs without installing the package

from photon import model as pr
from photon.tt_single import CFG
from photon.tt_streams import TtPhotonB, TtVanillaB, read, use_mesh

ap = argparse.ArgumentParser()
ap.add_argument("--hierarchical", "--photon", dest="photon", required=True)
ap.add_argument("--normal", "--vanilla", dest="vanilla", required=True)
ap.add_argument("--tokenizer", default=str(Path(__file__).parent.parent / "tokenizer.json"))
ap.add_argument("--chips", type=int, default=1)
ap.add_argument("--port", type=int, default=8377)
ap.add_argument("--n-out", type=int, default=256)
a = ap.parse_args()
CFG["wdtype"], CFG["fidelity"] = ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2
pr.VOCAB = 4096
B, N_IN, N_OUT, MAX_PROMPT = 32, 64, a.n_out, 40
assert N_OUT % 16 == 0
tok = Tokenizer.from_file(a.tokenizer)
# filler context: the end of a story, so the prompt always starts right after an end-of-story mark
FILLER = tok.encode(
    "Mia and her little brother Ben walked home from the park. They were tired, but they were happy. Mom gave them "
    "warm soup and a big hug. Then they brushed their teeth and went to bed. Mia said good night to the moon, and "
    "Ben said good night to his toy bear. They both fell asleep and had sweet dreams. The end."
).ids[-N_IN:]
assert len(FILLER) == N_IN

refP = pr.Photon("tiny", max_len=512).eval()
refV = pr.Vanilla("tiny", max_len=((N_IN + N_OUT + 63) // 64) * 64).eval()
refP.load_state_dict(torch.load(a.photon, map_location="cpu", weights_only=True), strict=False)
refV.load_state_dict(torch.load(a.vanilla, map_location="cpu", weights_only=True))
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, a.chips), trace_region_size=800_000_000)
use_mesh(dev, a.chips)
ttP = TtPhotonB(dev, refP, B, "closed")
ttV = TtVanillaB(dev, refV, B)
lock = threading.Lock()


def context(text):
    ids = tok.encode(" ".join(text.split())).ids[:MAX_PROMPT]
    ctx = FILLER[len(ids) + 1 :] + [0] + ids
    return torch.tensor(ctx, dtype=torch.int64).repeat(B, 1), ids


def timeline(lead, steps):
    """steps: [(seconds, new token ids)] -> events with the text so far, cut at the end-of-story mark."""
    out, ids, done = [], [], False
    for sec, new in steps:
        for t in new:
            if t == 0:
                done = True
                break
            ids.append(t)
        out.append(dict(t=round(sec, 5), n=len(ids), text=tok.decode(lead + ids)))
        if done:
            break
    return out


def run_photon(prompt, lead):
    n0 = N_IN // 16
    for c in range(n0):
        ttP.prefill_chunk(prompt[:, c * 16 : (c + 1) * 16], c)
    ttnn.synchronize_device(dev)
    if ttP.trace is None:
        ttP.capture()
        ttP.prefill_chunk(prompt[:, -16:], n0 - 1)
        ttnn.synchronize_device(dev)
    steps, t0 = [], time.perf_counter()
    for c in range(N_OUT // 16):
        got = ttP.tokens([read(x)[0:1].long() for x in ttP.cycle(n0 + c)])
        steps.append((time.perf_counter() - t0, got[0].tolist()))
    return timeline(lead, steps), N_OUT / steps[-1][0]


def run_vanilla(prompt, lead):
    if ttV.trace is None:
        for i in range(N_IN):
            ttV.set_ids(prompt[:, i])
            ttV.step(i)
        ttnn.synchronize_device(dev)
        ttV.capture()
    for i in range(N_IN - 1):
        ttV.set_ids(prompt[:, i])
        ttV.step(i)
    ttV.set_ids(prompt[:, -1])
    ttnn.synchronize_device(dev)
    steps, t0 = [], time.perf_counter()
    for i in range(N_OUT):
        t = read(ttV.step(N_IN - 1 + i)).long().reshape(a.chips, B)[0, 0].item()
        steps.append((time.perf_counter() - t0, [t]))
    return timeline(lead, steps), N_OUT / steps[-1][0]


def generate(text):
    prompt, lead = context(text)
    with lock:
        ev_p, rate_p = run_photon(prompt, lead)
        ev_v, rate_v = run_vanilla(prompt, lead)
    streams = B * a.chips
    return dict(
        prompt=tok.decode(lead), chips=a.chips, streams=streams,
        hier=dict(events=ev_p, per_stream=round(rate_p, 1), total=round(rate_p * streams)),
        normal=dict(events=ev_v, per_stream=round(rate_v, 1), total=round(rate_v * streams)),
    )


if not hasattr(ttP, "trace"):
    ttP.trace = None
print("warm-up:", json.dumps({k: (v if not isinstance(v, dict) else {x: y for x, y in v.items() if x != "events"})
                              for k, v in generate("Once upon a time, there was a little robot").items()}), flush=True)
PAGE = (Path(__file__).parent.parent / "web" / "index.html").read_bytes()


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, kind):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/generate":
            return self._send(404, b"not found", "text/plain")
        try:
            n = min(int(self.headers.get("Content-Length", 0)), 4000)
            text = str(json.loads(self.rfile.read(n)).get("prompt", ""))[:400]
            if not text.strip():
                return self._send(400, b'{"error": "empty prompt"}', "application/json")
            self._send(200, json.dumps(generate(text)).encode(), "application/json")
        except Exception as e:  # keep the server up; details go to the log only
            print("request failed:", repr(e), flush=True)
            self._send(500, b'{"error": "generation failed"}', "application/json")

    def log_message(self, *args):
        pass


try:
    print(f"ready on http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
finally:
    ttnn.close_mesh_device(dev)
