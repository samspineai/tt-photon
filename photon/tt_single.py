"""Chip (TTNN) version of the PHOTON-shaped model and the plain model, one stream, random weights.

Built from the torch modules in photon_ref.py so both sides hold the same weights.
The plain model and the two PHOTON encoders use a key/value cache on the chip (one new position per step).
The two PHOTON local decoders have at most 6 positions, so they redo the whole (32-row padded) chunk each pass:
on the chip a 32-row tile costs the same as one row, and no cache is needed.
"""

import torch
import ttnn

from photon.model import C1, C2, OPTS, R, VOCAB

PAD = 32  # rows a local chunk is padded to (one tile)
CFG = {"wdtype": ttnn.bfloat16, "fidelity": ttnn.MathFidelity.HiFi4}


def dev_t(t, dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev)


def lin_w(linear, dev):
    w = dev_t(linear.weight.detach().float().t().contiguous()[None, None], dev, CFG["wdtype"])
    b = None if linear.bias is None else dev_t(linear.bias.detach().float().reshape(1, 1, 1, -1), dev)
    return w, b


def norm_w(norm, dev):
    return dev_t(norm.weight.detach().float().reshape(1, 1, 1, -1), dev)


def decode_matmul_cfg(dev, K, N, act=None, block_w=4, max_sub=4):
    """One-row matmul spread over the widest core rectangle that divides the output width (after TT's xtts decode)."""
    Kt, Nt = K // 32, N // 32
    g = dev.compute_with_storage_grid_size()
    if Kt % block_w or K % 32 or N % 32:
        return None
    best = None
    for cols in range(g.x, 0, -1):
        rows = next((r for r in range(g.y, 0, -1) if Nt % (cols * r) == 0), None)
        if rows is not None and (best is None or cols * rows > best[0] * best[1]):
            best = (cols, rows)
    if best is None:
        return None
    cols, rows = best
    per_n = Nt // (cols * rows)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(cols, rows),
        in0_block_w=block_w,
        out_subblock_h=1,
        out_subblock_w=next(w for w in range(min(per_n, max_sub), 0, -1) if per_n % w == 0),
        per_core_M=1,
        per_core_N=per_n,
        fuse_batch=True,
        fused_activation=act,
        mcast_in0=True,
    )


class TtStack:
    def __init__(self, dev, stack, max_seq=None, tuned=True):
        assert not OPTS["rope"], "the chip version has no rotary position step yet"
        self.dev = dev
        self.D, self.H = stack.dim, stack.heads
        self.dh = self.D // self.H
        self.scale = 1.0 / self.dh**0.5
        self.ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=CFG["fidelity"], math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        self.blocks = []
        for b in stack.blocks:
            qkv = torch.cat([b.q.weight, b.k.weight, b.v.weight], 0).detach().float().t().contiguous()[None, None]
            self.blocks.append(
                dict(
                    n1=norm_w(b.n1, dev),
                    qkv=dev_t(qkv, dev, CFG["wdtype"]),
                    o=lin_w(b.o, dev)[0],
                    n2=norm_w(b.n2, dev),
                    w1=lin_w(b.w1, dev)[0],
                    w3=lin_w(b.w3, dev)[0],
                    w2=lin_w(b.w2, dev)[0],
                )
            )
        self.norm = norm_w(stack.norm, dev)
        ffn = stack.blocks[0].w1.weight.shape[0]
        silu = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)
        self.prg = dict(qkv=None, o=None, w1=None, w3=None, w2=None)
        if tuned:
            self.prg = dict(
                qkv=decode_matmul_cfg(dev, self.D, 3 * self.D),
                o=decode_matmul_cfg(dev, self.D, self.D),
                w1=decode_matmul_cfg(dev, self.D, ffn, silu),
                w3=decode_matmul_cfg(dev, self.D, ffn),
                w2=decode_matmul_cfg(dev, ffn, self.D),
            )
        self.max_seq = None
        if max_seq:
            self.max_seq = ((max_seq + 63) // 64) * 64  # the decode attention needs an even number of 32-row tiles
            z = torch.zeros(1, self.H, self.max_seq, self.dh)
            self.kc = [dev_t(z, dev) for _ in self.blocks]
            self.vc = [dev_t(z, dev) for _ in self.blocks]
            self.v_cfg = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 0))}),
                    (32, self.dh),
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            )

    def new_pos(self):
        return ttnn.from_torch(torch.zeros(1, dtype=torch.int32), device=self.dev)

    def _lin(self, x, w, key=None, single=False, act=None):
        prg = self.prg[key] if single else None
        if prg is not None:
            return ttnn.linear(x, w, compute_kernel_config=self.ckc, program_config=prg)
        return ttnn.linear(x, w, compute_kernel_config=self.ckc, activation=act)

    def _mlp(self, x, b, single):
        h = ttnn.rms_norm(x, weight=b["n2"], epsilon=1e-6, compute_kernel_config=self.ckc)
        g = self._lin(h, b["w1"], "w1", single, act="silu")
        u = self._lin(h, b["w3"], "w3", single)
        return ttnn.add(x, self._lin(ttnn.mul(g, u), b["w2"], "w2", single))

    def step(self, x, pos):
        """x: [1, 1, 1, D], one new position written at `pos` (a device int tensor)."""
        for i, b in enumerate(self.blocks):
            h = ttnn.rms_norm(x, weight=b["n1"], epsilon=1e-6, compute_kernel_config=self.ckc)
            qkv = self._lin(h, b["qkv"], "qkv", True)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(qkv, num_heads=self.H, num_kv_heads=self.H)
            ttnn.experimental.paged_fused_update_cache(
                self.kc[i], k, self.vc[i], ttnn.to_memory_config(v, self.v_cfg), update_idxs_tensor=pos, page_table=None
            )
            a = ttnn.transformer.scaled_dot_product_attention_decode(
                q, self.kc[i], self.vc[i], cur_pos_tensor=pos, scale=self.scale, compute_kernel_config=self.ckc
            )
            a = ttnn.reshape(a, (1, 1, 1, self.D))
            x = ttnn.add(x, self._lin(a, b["o"], "o", True))
            x = self._mlp(x, b, True)
        return ttnn.rms_norm(x, weight=self.norm, epsilon=1e-6, compute_kernel_config=self.ckc)

    def full(self, x):
        """x: [B, 1, PAD, D], causal pass over the whole padded chunk, no cache."""
        B = x.shape[0]
        for b in self.blocks:
            h = ttnn.rms_norm(x, weight=b["n1"], epsilon=1e-6, compute_kernel_config=self.ckc)
            qkv = self._lin(h, b["qkv"])
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv, num_heads=self.H, num_kv_heads=self.H, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            a = ttnn.transformer.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=self.scale, compute_kernel_config=self.ckc
            )
            a = ttnn.reshape(ttnn.experimental.nlp_concat_heads(a), (B, 1, PAD, self.D))
            x = ttnn.add(x, self._lin(a, b["o"]))
            x = self._mlp(x, b, False)
        return ttnn.rms_norm(x, weight=self.norm, epsilon=1e-6, compute_kernel_config=self.ckc)


def set_pos(t, p):
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([p], dtype=torch.int32)), t)


def argmax_ids(logits):
    """[1, 1, N, V] -> uint32 ids [1, N] on the chip."""
    ids = ttnn.argmax(ttnn.untilize(logits, use_multicore=True), dim=3, keepdim=False)
    return ttnn.reshape(ids, (1, logits.shape[2]))


class TtVanilla:
    def __init__(self, dev, ref, tuned=True):
        self.dev = dev
        self.stack = TtStack(dev, ref.stack, ref.stack.max_len, tuned)
        self.D = self.stack.D
        self.emb = dev_t(ref.emb.weight.detach().float(), dev, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.head = lin_w(ref.head, dev)[0]
        self.pos = self.stack.new_pos()
        self.ids = ttnn.from_torch(torch.zeros(1, 1, dtype=torch.int32), dtype=ttnn.uint32, device=dev)
        self.trace = None

    def ops(self, want_logits=False):
        x = ttnn.reshape(ttnn.embedding(self.ids, self.emb, layout=ttnn.TILE_LAYOUT), (1, 1, 1, self.D))
        x = self.stack.step(x, self.pos)
        logits = ttnn.linear(x, self.head, compute_kernel_config=self.stack.ckc)
        return logits if want_logits else argmax_ids(logits)

    def set_id(self, tok):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([[tok]], dtype=torch.int32), dtype=ttnn.uint32), self.ids)

    def capture(self):
        set_pos(self.pos, self.stack.max_seq - 1)
        self.ops()
        ttnn.synchronize_device(self.dev)
        self.trace = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self.out = self.ops()
        ttnn.end_trace_capture(self.dev, self.trace, cq_id=0)
        ttnn.synchronize_device(self.dev)

    def step(self, p):
        """One token: the id produced by the last step is already in self.ids."""
        set_pos(self.pos, p)
        if self.trace is None:
            out = self.ops()
        else:
            ttnn.execute_trace(self.dev, self.trace, cq_id=0, blocking=False)
            out = self.out
        ttnn.copy(out, self.ids)
        return out


class TtPhoton:
    def __init__(self, dev, ref, tuned=True):
        self.dev = dev
        self.D = D = ref.d
        self.enc1 = TtStack(dev, ref.enc1, ref.enc1.max_len, tuned)
        self.enc2 = TtStack(dev, ref.enc2, ref.enc2.max_len, tuned)
        self.dec2 = TtStack(dev, ref.dec2, None, tuned)
        self.dec1 = TtStack(dev, ref.dec1, None, tuned)
        self.ckc = self.enc1.ckc
        self.emb_in = dev_t(ref.emb_in.weight.detach().float(), dev, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.emb_dec = dev_t(ref.emb_dec.weight.detach().float(), dev, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.head = lin_w(ref.head, dev)[0]
        self.conv2 = lin_w(ref.conv2, dev)
        self.conv1 = lin_w(ref.conv1, dev)
        self.chunk2 = lin_w(ref.chunk2, dev)
        self.chunk2_norm = norm_w(ref.chunk2_norm, dev)
        self.zeros2 = [dev_t(torch.zeros(1, 1, PAD - R - j, D), dev) for j in range(C2)]
        self.zeros1 = [dev_t(torch.zeros(C2, 1, PAD - R - j, D), dev) for j in range(C1)]
        self.pos1 = [self.enc1.new_pos() for _ in range(C2)]
        self.pos2 = self.enc2.new_pos()
        self.x2 = dev_t(torch.zeros(1, 1, 1, D), dev)
        self.ids = ttnn.from_torch(torch.zeros(1, C1 * C2, dtype=torch.int32), dtype=ttnn.uint32, device=dev)
        self.trace = None

    def decode(self, x2, debug=None):
        """x2: [1, 1, 1, D] -> 16 token ids [1, 16] on the chip."""
        D = self.D
        u = ttnn.reshape(ttnn.linear(x2, self.conv2[0], bias=self.conv2[1], compute_kernel_config=self.ckc), (1, 1, R, D))
        lat = []
        for j in range(C2):
            y = self.dec2.full(ttnn.concat([u] + lat + [self.zeros2[j]], dim=2))
            lat.append(ttnn.slice(y, [0, 0, R - 1 + j, 0], [1, 1, R + j, D]))
        x1 = ttnn.concat(lat, dim=2)
        u = ttnn.linear(x1, self.conv1[0], bias=self.conv1[1], compute_kernel_config=self.ckc)
        u = ttnn.reshape(u, (C2, 1, R, D))
        emb, toks = [], []
        for j in range(C1):
            y = self.dec1.full(ttnn.concat([u] + emb + [self.zeros1[j]], dim=2))
            r = ttnn.reshape(ttnn.slice(y, [0, 0, R - 1 + j, 0], [C2, 1, R + j, D]), (1, 1, C2, D))
            logits = ttnn.linear(r, self.head, compute_kernel_config=self.ckc)
            t = argmax_ids(logits)
            toks.append(ttnn.reshape(t, (C2, 1)))
            if j < C1 - 1:
                emb.append(ttnn.reshape(ttnn.embedding(t, self.emb_dec, layout=ttnn.TILE_LAYOUT), (C2, 1, 1, D)))
            if debug is not None and j == 0:
                debug["x1"] = ttnn.to_torch(x1).float()
                debug["logits0"] = ttnn.to_torch(logits).float()
        return ttnn.reshape(ttnn.concat(toks, dim=1), (1, C1 * C2))

    def encode(self, ids):
        """ids: [1, 16] on the chip -> next level-2 state [1, 1, 1, D]; writes both encoder caches."""
        D = self.D
        a1 = ttnn.reshape(ttnn.embedding(ids, self.emb_in, layout=ttnn.TILE_LAYOUT), (1, 1, C2, D))
        outs = []
        for g in range(C2):
            outs.append(self.enc1.step(ttnn.slice(a1, [0, 0, g, 0], [1, 1, g + 1, D]), self.pos1[g]))
        a2 = ttnn.rms_norm(ttnn.concat(outs, dim=3), weight=self.chunk2_norm, epsilon=1e-6, compute_kernel_config=self.ckc)
        a2 = ttnn.linear(a2, self.chunk2[0], bias=self.chunk2[1], compute_kernel_config=self.ckc)
        return self.enc2.step(a2, self.pos2)

    def set_positions(self, chunk2_index):
        for g in range(C2):
            set_pos(self.pos1[g], chunk2_index * C2 + g)
        set_pos(self.pos2, chunk2_index)

    def set_ids(self, ids16):
        t = ttnn.from_torch(ids16.reshape(1, C1 * C2).to(torch.int32), dtype=ttnn.uint32)
        ttnn.copy_host_to_device_tensor(t, self.ids)

    def prefill_chunk(self, ids16, chunk2_index):
        """Feed 16 prompt tokens; leaves the level-2 state in self.x2."""
        self.set_ids(ids16)
        self.set_positions(chunk2_index)
        ttnn.copy(self.encode(self.ids), self.x2)

    def cycle_ops(self):
        ids = self.decode(self.x2)
        return ids, self.encode(ids)

    def capture(self):
        for g in range(C2):  # scratch slots, never real positions
            set_pos(self.pos1[g], self.enc1.max_seq - 1)
        set_pos(self.pos2, self.enc2.max_seq - 1)
        self.cycle_ops()
        ttnn.synchronize_device(self.dev)
        self.trace = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self.out_ids, self.out_x2 = self.cycle_ops()
        ttnn.end_trace_capture(self.dev, self.trace, cq_id=0)
        ttnn.synchronize_device(self.dev)

    def capture_part(self, part):
        """Trace only the top-down decode or only the bottom-up encode, to see where the time goes."""
        for g in range(C2):
            set_pos(self.pos1[g], self.enc1.max_seq - 1)
        set_pos(self.pos2, self.enc2.max_seq - 1)
        f = (lambda: self.decode(self.x2)) if part == "decode" else (lambda: self.encode(self.ids))
        f()
        ttnn.synchronize_device(self.dev)
        t = ttnn.begin_trace_capture(self.dev, cq_id=0)
        out = f()
        ttnn.end_trace_capture(self.dev, t, cq_id=0)
        ttnn.synchronize_device(self.dev)
        return t, out

    def cycle(self, chunk2_index):
        """Generate 16 tokens (returned as a chip tensor) and advance the state."""
        self.set_positions(chunk2_index)
        if self.trace is None:
            ids, x2 = self.cycle_ops()
        else:
            ttnn.execute_trace(self.dev, self.trace, cq_id=0, blocking=False)
            ids, x2 = self.out_ids, self.out_x2
        ttnn.copy(x2, self.x2)
        return ids
