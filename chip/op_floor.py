"""Where does a layer pass go? Times single ops inside a trace on one chip: ms per op, 32-row (one tile high) inputs."""

import json
import sys
import time

import torch
import ttnn

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # so it runs without installing the package

from photon.tt_single import decode_matmul_cfg

D, F, H, DH, K = 1664, 4096, 26, 64, 64
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=200_000_000)
ckc = ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
)


def t(shape, dtype=ttnn.bfloat16):
    return ttnn.from_torch(torch.randn(*shape) * 0.05, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)


rows = []


def run(name, fn, k=K):
    fn()
    ttnn.synchronize_device(dev)
    tr = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(k):
        fn()
    ttnn.end_trace_capture(dev, tr, cq_id=0)
    ttnn.synchronize_device(dev)
    best = 1e9
    for _ in range(5):
        s = time.perf_counter()
        ttnn.execute_trace(dev, tr, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        best = min(best, time.perf_counter() - s)
    ttnn.release_trace(dev, tr)
    row = dict(op=name, us=round(1e6 * best / k, 1))
    rows.append(row)
    print(json.dumps(row), flush=True)


try:
    for R in (32,):
        x = t((1, 1, R, D))
        xf = t((1, 1, R, F))
        g = t((1, 1, 1, D))
        run("add", lambda: ttnn.add(x, x))
        run("mul", lambda: ttnn.mul(x, x))
        run("rms_norm", lambda: ttnn.rms_norm(x, weight=g, epsilon=1e-6, compute_kernel_config=ckc))
        for wd, wn in ((ttnn.bfloat16, "bf16"), (ttnn.bfloat8_b, "bfp8"), (ttnn.bfloat4_b, "bfp4")):
            for (a, b, nm, inp) in ((D, D, "D->D", x), (D, 3 * D, "D->3D", x), (D, F, "D->F", x), (F, D, "F->D", xf)):
                w = t((1, 1, a, b), wd)
                cfg = decode_matmul_cfg(dev, a, b)
                run(f"linear {nm} {wn} tuned", lambda: ttnn.linear(inp, w, compute_kernel_config=ckc, program_config=cfg))
                if wn == "bfp8":
                    run(f"linear {nm} {wn} default", lambda: ttnn.linear(inp, w, compute_kernel_config=ckc))
                ttnn.deallocate(w)
        # attention pieces at 32 streams
        qkv = t((1, 1, 32, 3 * D))
        kc = t((32, H, 640, DH))
        vc = t((32, H, 640, DH))
        pos = ttnn.from_torch(torch.full((32,), 300, dtype=torch.int32), device=dev)
        run("qkv_heads_decode", lambda: ttnn.experimental.nlp_create_qkv_heads_decode(qkv, num_heads=H, num_kv_heads=H))

        def kv():
            q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(qkv, num_heads=H, num_kv_heads=H)
            ttnn.experimental.paged_update_cache(kc, k, update_idxs_tensor=pos, page_table=None)
            ttnn.experimental.paged_update_cache(vc, v, update_idxs_tensor=pos, page_table=None)
            return q

        run("qkv_heads + 2 cache writes", kv)

        def att():
            q = kv()
            return ttnn.transformer.scaled_dot_product_attention_decode(
                q, kc, vc, cur_pos_tensor=pos, scale=0.125, compute_kernel_config=ckc
            )

        run("qkv_heads + 2 cache writes + attention (pos 300)", att)
        head = t((1, 1, D, 32000), ttnn.bfloat8_b)
        run("lm head D->32000 bfp8, 32 rows", lambda: ttnn.linear(x, head, compute_kernel_config=ckc), k=8)
        x4 = t((1, 1, 128, D))
        run("lm head D->32000 bfp8, 128 rows", lambda: ttnn.linear(x4, head, compute_kernel_config=ckc), k=8)
        lg = t((1, 1, 128, 32000))
        run("untilize + argmax, 128 rows", lambda: ttnn.argmax(ttnn.untilize(lg, use_multicore=True), dim=3, keepdim=False), k=8)
finally:
    json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "op_floor.json", "w"), indent=1)
    ttnn.close_mesh_device(dev)
