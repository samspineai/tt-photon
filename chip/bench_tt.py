"""Many streams on one chip or a row of chips: check against the torch reference, then time.
usage: chip/bench_tt.py --what check|bench [--model hierarchical|normal|both] [--mode closed|fast] [--batch 32] [--chips 1] [--n-in 128 --n-out 512]"""

import argparse
import json
import time

import torch
import ttnn

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # so it runs without installing the package

from photon import model as pr
from photon import names

from photon.tt_single import CFG  # noqa: E402
from photon.tt_streams import TtPhotonB, TtVanillaB, dev_t, read, use_mesh  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--what", default="check")
ap.add_argument("--model", default="both")
ap.add_argument("--size", default="600m")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--chips", type=int, default=1)
ap.add_argument("--n-in", type=int, default=128)
ap.add_argument("--n-out", type=int, default=512)
ap.add_argument("--no-trace", action="store_true")
ap.add_argument("--wdtype", default="bf16", choices=["bf16", "bfp8", "bfp4"])
ap.add_argument("--fidelity", default="hifi4", choices=["hifi4", "hifi2", "lofi"])
ap.add_argument("--no-rope", action="store_true")
ap.add_argument("--mode", default="closed", choices=["closed", "fast", "open"], help="closed-loop (default) or fast; open is the old name for fast")
ap.add_argument("--vocab", type=int, default=32000)
ap.add_argument("--out", default="tt_result.json")
a = ap.parse_args()
a.mode, a.model = names.mode(a.mode), names.model(a.model)
pr.OPTS.update(heads=26 if a.size == "600m" else None, rope=not a.no_rope)  # 600m: 64-wide heads, same matrices
pr.VOCAB = a.vocab
CFG["wdtype"] = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[a.wdtype]
CFG["fidelity"] = {"hifi4": ttnn.MathFidelity.HiFi4, "hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi}[a.fidelity]
B = a.batch


def pcc(x, y):
    x, y = x.flatten().double(), y.flatten().double()
    return torch.corrcoef(torch.stack([x, y]))[0, 1].item()


torch.manual_seed(0)
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, a.chips), trace_region_size=400_000_000)
use_mesh(dev, a.chips)
res = dict(args=vars(a), rows=[])
total = a.n_in + a.n_out
try:
    if a.model in ("photon", "both"):
        ref = pr.Photon(a.size, max_len=((total + 255) // 256) * 256).eval()
        tt = TtPhotonB(dev, ref, B, a.mode)
        if a.what == "check" and a.mode == "closed":
            with torch.no_grad():
                prompt = torch.randint(0, pr.VOCAB, (B, 32))
                want = ref.generate(prompt, 32, mode="closed")
                # first latent and first logits of the second generated chunk, from the reference
                ref.dec2.reset(B)
                ref.dec1.reset(B)
                for c in range(2):
                    tt.prefill_chunk(prompt[:, c * 16 : (c + 1) * 16], c)
                got = []
                for c in range(2):
                    tt.set_positions(2 + c)
                    dbg = {}
                    toks, x2n = tt.closed_ops(dbg)
                    ttnn.copy(x2n, tt.x2)
                    got.append(tt.tokens([read(t).long() for t in toks]))
                    if c == 0:
                        ref.enc1.reset(B); ref.enc2.reset(B); ref.dec2.reset(B); ref.dec1.reset(B)
                        x2r = ref._encode(prompt, 0, 0)
                        z0 = ref.dec2(ref.conv2(x2r).view(B, pr.R, ref.d), 0)[:, -1:]
                        l0 = ref.head(ref.dec1(ref.conv1(z0).view(B, pr.R, ref.d), 0)[:, -1:])
                        res["closed_first_latent_pcc"] = pcc(dbg["z0"].view(B, -1), z0.view(B, -1))
                        res["closed_first_logits_pcc"] = pcc(dbg["logits0"].view(B, -1), l0.view(B, -1))
                got = torch.cat(got, 1)
                res["closed_first_unit_equal"] = f"{int((got[:, :4] == want[:, :4]).sum())} of {B * 4}"
                res["closed_tokens_equal_by_unit"] = [int((got[:, k * 4 : k * 4 + 4] == want[:, k * 4 : k * 4 + 4]).sum()) for k in range(8)]
                print({k: v for k, v in res.items() if k not in ("args", "rows")}, flush=True)
        elif a.what == "check":
            with torch.no_grad():
                x2 = torch.randn(B, 1, ref.d)
                ref.dec2.reset(B)
                ref.dec1.reset(B * pr.C2)
                x1 = ref._dec2(x2)  # [B, 4, D]
                u = ref.conv1(x1.reshape(B * pr.C2, 1, ref.d)).view(B * pr.C2, pr.R, ref.d)
                logits0 = ref.head(ref.dec1(u, 0)[:, -1:]).view(B, pr.C2, -1)
                ref.dec1.reset(B * pr.C2)
                toks = ref._dec1(x1)  # [B, 16]
                dbg = {}
                out = tt.decode(dev_t(x2.reshape(1, 1, B, -1), dev), dbg)
                ids = tt.from_layout(torch.cat([read(t).long() for t in out], 0))
                res["dec2_latents_pcc"] = pcc(dbg["x1"].view(pr.C2, B, -1), x1.transpose(0, 1))
                res["dec1_first_logits_pcc"] = pcc(dbg["logits0"].view(pr.C2, B, -1), logits0.transpose(0, 1))
                res["first_tokens_equal"] = f"{int((ids.view(B, 4, 4)[:, :, 0] == toks.view(B, 4, 4)[:, :, 0]).sum())} of {B * 4}"
                res["tokens_equal"] = f"{int((ids == toks).sum())} of {B * 16}"
                ref.enc1.reset(B)
                ref.enc2.reset(B)
                want2 = ref._encode(toks, 0, 0)
                tt.prefill_chunk(toks, 0)
                res["encode_state_pcc"] = pcc(read(tt.x2).float().view(B, -1), want2.view(B, -1))
                # second chunk on top of the first: checks that the caches hold what the first chunk wrote
                toks_b = torch.randint(0, pr.VOCAB, (B, 16))
                want3 = ref._encode(toks_b, 4, 1)
                tt.prefill_chunk(toks_b, 1)
                res["encode_state_pcc_chunk2"] = pcc(read(tt.x2).float().view(B, -1), want3.view(B, -1))
                # streams must differ from each other (a row mix-up would still give a high overall PCC only by luck)
                res["worst_stream_pcc"] = min(pcc(read(tt.x2).float().view(B, -1)[b], want3.view(B, -1)[b]) for b in range(B))
                print({k: v for k, v in res.items() if k not in ("args", "rows")}, flush=True)
        else:
            prompt = torch.randint(0, pr.VOCAB, (B, a.n_in))
            for c in range(a.n_in // 16):
                tt.prefill_chunk(prompt[:, c * 16 : (c + 1) * 16], c)
            ttnn.synchronize_device(dev)
            if not a.no_trace:
                tt.capture()
            start, n_cyc = a.n_in // 16, a.n_out // 16
            for mode in ("read every 16 tokens", "read at the end"):
                tt.prefill_chunk(prompt[:, -16:], start - 1)
                ttnn.synchronize_device(dev)
                t = time.perf_counter()
                for c in range(n_cyc):
                    toks = tt.cycle(start + c)
                    if mode.startswith("read every"):
                        got = [read(x) for x in toks]
                got = [read(x) for x in toks]
                ttnn.synchronize_device(dev)
                sec = time.perf_counter() - t
                streams = B * a.chips
                assert sum(g.numel() for g in got) == 16 * streams, got[0].shape
                row = dict(model="photon_" + a.mode, mode=mode, chips=a.chips, streams=streams, wdtype=a.wdtype, fidelity=a.fidelity,
                           tok_s=round(streams * n_cyc * 16 / sec, 1), per_stream=round(n_cyc * 16 / sec, 1),
                           ms_per_16=round(1000 * sec / n_cyc, 3), n_out=n_cyc * 16)
                res["rows"].append(row)
                print(json.dumps(row), flush=True)
        del tt, ref
    if a.model in ("vanilla", "both"):
        ref = pr.Vanilla(a.size, max_len=((total + 63) // 64) * 64).eval()
        tt = TtVanillaB(dev, ref, B)
        if a.what == "check":
            with torch.no_grad():
                ids = torch.randint(0, pr.VOCAB, (B, 6))
                ref.stack.reset(B)
                want = ref.head(ref.stack(ref.emb(ids), 0))  # [B, 6, V]
                worst, same = 1.0, 0
                for i in range(6):
                    tt.set_ids(ids[:, i])
                    tt.set_p(i)
                    got = read(tt.ops(want_logits=True)).float().view(B, -1)
                    worst = min([worst] + [pcc(got[b], want[b, i]) for b in range(B)])
                    same += int((got.argmax(-1) == want[:, i].argmax(-1)).sum())
                res["vanilla_logits_worst_stream_pcc"] = worst
                res["vanilla_top1_equal"] = f"{same} of {B * 6}"
                print(f"vanilla worst stream PCC {worst:.6f}, top-1 equal {same} of {B * 6}", flush=True)
        else:
            prompt = torch.randint(0, pr.VOCAB, (B, a.n_in))
            for i in range(a.n_in):
                tt.set_ids(prompt[:, i])
                tt.step(i)
            ttnn.synchronize_device(dev)
            if not a.no_trace:
                tt.capture()
            for mode in ("read every token", "read at the end"):
                tt.set_ids(prompt[:, -1])
                tt.step(a.n_in - 1)
                ttnn.synchronize_device(dev)
                t = time.perf_counter()
                for i in range(a.n_out):
                    out = tt.step(a.n_in + i)
                    if mode == "read every token":
                        got = read(out)
                got = read(out)
                ttnn.synchronize_device(dev)
                sec = time.perf_counter() - t
                streams = B * a.chips
                assert got.numel() == streams, got.shape
                row = dict(model="vanilla", mode=mode, chips=a.chips, streams=streams, wdtype=a.wdtype, fidelity=a.fidelity,
                           tok_s=round(streams * a.n_out / sec, 1), per_stream=round(a.n_out / sec, 1),
                           ms_per_token=round(1000 * sec / a.n_out, 3), n_out=a.n_out)
                res["rows"].append(row)
                print(json.dumps(row), flush=True)
finally:
    json.dump(res, open(a.out, "w"), indent=1)
    ttnn.close_mesh_device(dev)
