"""Many-streams chip version: B streams share every pass over the weights. Works on one chip or a row of chips
(weights and streams are copied to each chip, so 4 chips carry 4 x B streams).

Local decoders lay rows out position-major (row = position * N + chunk, N chunks a multiple of 32) so every
piece is whole tiles, and use an attention mask that lets a row see only earlier positions of its own chunk.
"""

import torch
import ttnn

from photon.model import C1, C2, OPTS, R, rope_table
from photon.tt_single import CFG, decode_matmul_cfg

MESH = {"mapper": None, "composer": None}


def use_mesh(dev, chips):
    if chips > 1:
        MESH["mapper"] = ttnn.ReplicateTensorToMesh(dev)
        MESH["composer"] = ttnn.ConcatMeshToTensor(dev, dim=0)


def dev_t(t, dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, mesh_mapper=MESH["mapper"])


def host_t(t, dtype=None):
    return ttnn.from_torch(t, dtype=dtype, mesh_mapper=MESH["mapper"])


def read(t):
    """Chip tensor -> torch; with several chips the first dim is chips * original first dim."""
    return ttnn.to_torch(t, mesh_composer=MESH["composer"]) if MESH["composer"] else ttnn.to_torch(t)


def lin_w(linear, dev):
    w = dev_t(linear.weight.detach().float().t().contiguous()[None, None], dev, CFG["wdtype"])
    b = None if linear.bias is None else dev_t(linear.bias.detach().float().reshape(1, 1, 1, -1), dev)
    return w, b


def norm_w(norm, dev):
    return dev_t(norm.weight.detach().float().reshape(1, 1, 1, -1), dev)


def chunk_mask(positions, n, dev):
    """Additive mask [1, 1, S, S], S = positions * n: row (r, c) sees (r', c') only if c == c' and r' <= r."""
    i = torch.arange(positions * n)
    r, c = i // n, i % n
    ok = (c[:, None] == c[None, :]) & (r[None, :] <= r[:, None])
    m = torch.zeros(positions * n, positions * n).masked_fill(~ok, -1e9)
    return dev_t(m[None, None], dev)


class TtStackB:
    def __init__(self, dev, stack, batch, max_seq=None):
        self.dev, self.B = dev, batch
        self.rope = OPTS["rope"]
        self.D, self.H = stack.dim, stack.heads
        self.dh = self.D // self.H
        self.scale = 1.0 / self.dh**0.5
        self.ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=CFG["fidelity"], math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        self.blocks = []
        for b in stack.blocks:
            ws = [b.q.weight.detach().float(), b.k.weight.detach().float(), b.v.weight.detach().float()]
            if self.rope:
                # Rotary positions without extra matmuls: the same multiply also emits q and k with each (even, odd)
                # pair swapped and negated, so the rotation is q * cos + q_swapped * sin, two multiplies and an add.
                ws += [self._swap(ws[0]), self._swap(ws[1]), torch.zeros_like(ws[2])]
            qkv = torch.cat(ws, 0).t().contiguous()[None, None]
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
        one = dev.get_device(0) if hasattr(dev, "get_device") and MESH["mapper"] else dev
        self.prg = dict(
            qkv=decode_matmul_cfg(one, self.D, (6 if self.rope else 3) * self.D),
            o=decode_matmul_cfg(one, self.D, self.D),
            w1=decode_matmul_cfg(one, self.D, ffn, silu),
            w3=decode_matmul_cfg(one, self.D, ffn),
            w2=decode_matmul_cfg(one, ffn, self.D),
        )
        # The stock cached-decode ops take at most 32 streams, so more streams run as groups of 32 with their own caches.
        self.U = min(batch, 32)
        self.G = batch // self.U
        if max_seq:
            self.max_seq = ((max_seq + 63) // 64) * 64
            z = torch.zeros(self.U, self.H, self.max_seq, self.dh)
            self.kc = [[dev_t(z, dev) for _ in self.blocks] for _ in range(self.G)]
            self.vc = [[dev_t(z, dev) for _ in self.blocks] for _ in range(self.G)]

    @staticmethod
    def _swap(w):
        """Rows of a [D, D] weight: row 2i -> -row 2i+1, row 2i+1 -> row 2i (the output pair swapped and negated)."""
        o = torch.empty_like(w)
        o[0::2] = -w[1::2]
        o[1::2] = w[0::2]
        return o

    def _rot_rows(self, positions):
        """positions: [rows] ints -> (cos, sin) torch [1, 1, rows, 3D]; the v third is left alone (cos 1, sin 0)."""
        cos, sin = rope_table(self.dh, int(positions.max()) + 1)
        c = cos[positions].repeat_interleave(2, -1).repeat(1, self.H)
        s = sin[positions].repeat_interleave(2, -1).repeat(1, self.H)
        return (
            torch.cat([c, c, torch.ones_like(c)], -1)[None, None].contiguous(),
            torch.cat([s, s, torch.zeros_like(s)], -1)[None, None].contiguous(),
        )

    def new_rot(self, positions=None):
        """Chip (cos, sin) pair; default is one for a cached step (U rows, rewritten every step)."""
        if not self.rope:
            return None
        if positions is None:
            positions = torch.zeros(self.U, dtype=torch.long)
        c, s = self._rot_rows(positions)
        return dev_t(c, self.dev), dev_t(s, self.dev)

    def set_rot(self, rot, p):
        if not self.rope:
            return
        c, s = self._rot_rows(torch.full((self.U,), p, dtype=torch.long))
        for t, dst in ((c, rot[0]), (s, rot[1])):
            h = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=MESH["mapper"])
            ttnn.copy_host_to_device_tensor(h, dst)

    def _rotate(self, qkv, rot, rows):
        if not self.rope:
            return qkv
        D3 = 3 * self.D
        a = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, rows, D3])
        b = ttnn.slice(qkv, [0, 0, 0, D3], [1, 1, rows, 2 * D3])
        return ttnn.add(ttnn.mul(a, rot[0]), ttnn.mul(b, rot[1]))

    def new_pos(self):
        return ttnn.from_torch(torch.zeros(self.U, dtype=torch.int32), device=self.dev, mesh_mapper=MESH["mapper"])

    def set_pos(self, t, p):
        ttnn.copy_host_to_device_tensor(host_t(torch.full((self.U,), p, dtype=torch.int32)), t)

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

    def step(self, x, pos, rot=None):
        """x: [1, 1, B, D], one new position per stream, written at pos ([32] ints on the chip)."""
        if self.G == 1:
            return self._step(x, pos, 0, rot)
        U = self.U
        outs = [
            self._step(ttnn.slice(x, [0, 0, g * U, 0], [1, 1, (g + 1) * U, self.D]), pos, g, rot) for g in range(self.G)
        ]
        return ttnn.concat(outs, dim=2)

    def _step(self, x, pos, g, rot):
        for i, b in enumerate(self.blocks):
            h = ttnn.rms_norm(x, weight=b["n1"], epsilon=1e-6, compute_kernel_config=self.ckc)
            qkv = self._rotate(self._lin(h, b["qkv"], "qkv", True), rot, self.U)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(qkv, num_heads=self.H, num_kv_heads=self.H)
            ttnn.experimental.paged_update_cache(self.kc[g][i], k, update_idxs_tensor=pos, page_table=None)
            ttnn.experimental.paged_update_cache(self.vc[g][i], v, update_idxs_tensor=pos, page_table=None)
            a = ttnn.transformer.scaled_dot_product_attention_decode(
                q, self.kc[g][i], self.vc[g][i], cur_pos_tensor=pos, scale=self.scale, compute_kernel_config=self.ckc
            )
            a = ttnn.reshape(a, (1, 1, self.U, self.D))
            x = ttnn.add(x, self._lin(a, b["o"], "o", True))
            x = self._mlp(x, b, True)
        return ttnn.rms_norm(x, weight=self.norm, epsilon=1e-6, compute_kernel_config=self.ckc)

    def full(self, x, mask, rot=None):
        """x: [1, 1, S, D], all chunks in one sequence; mask keeps chunks apart and causal."""
        S = x.shape[2]
        for b in self.blocks:
            h = ttnn.rms_norm(x, weight=b["n1"], epsilon=1e-6, compute_kernel_config=self.ckc)
            qkv = self._rotate(self._lin(h, b["qkv"]), rot, S)
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv, num_heads=self.H, num_kv_heads=self.H, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            a = ttnn.transformer.scaled_dot_product_attention(
                q, k, v, is_causal=False, attn_mask=mask, scale=self.scale, compute_kernel_config=self.ckc
            )
            a = ttnn.reshape(ttnn.experimental.nlp_concat_heads(a), (1, 1, S, self.D))
            x = ttnn.add(x, self._lin(a, b["o"]))
            x = self._mlp(x, b, False)
        return ttnn.rms_norm(x, weight=self.norm, epsilon=1e-6, compute_kernel_config=self.ckc)


def argmax_ids(logits):
    ids = ttnn.argmax(ttnn.untilize(logits, use_multicore=True), dim=3, keepdim=False)
    return ttnn.reshape(ids, (1, logits.shape[2]))


class TtVanillaB:
    def __init__(self, dev, ref, batch):
        assert batch % 32 == 0
        self.dev, self.B = dev, batch
        self.stack = TtStackB(dev, ref.stack, batch, ref.stack.max_len)
        self.D = self.stack.D
        self.emb = dev_t(ref.emb.weight.detach().float(), dev, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.head = lin_w(ref.head, dev)[0]
        self.pos = self.stack.new_pos()
        self.rot = self.stack.new_rot()
        self.ids = ttnn.from_torch(
            torch.zeros(1, batch, dtype=torch.int32), dtype=ttnn.uint32, device=dev, mesh_mapper=MESH["mapper"]
        )
        self.trace = None

    def ops(self, want_logits=False):
        x = ttnn.reshape(ttnn.embedding(self.ids, self.emb, layout=ttnn.TILE_LAYOUT), (1, 1, self.B, self.D))
        x = self.stack.step(x, self.pos, self.rot)
        logits = ttnn.linear(x, self.head, compute_kernel_config=self.stack.ckc)
        return logits if want_logits else argmax_ids(logits)

    def set_ids(self, toks):
        ttnn.copy_host_to_device_tensor(host_t(toks.reshape(1, self.B).to(torch.int32), ttnn.uint32), self.ids)

    def capture(self):
        self.set_p(self.stack.max_seq - 1)
        self.ops()
        ttnn.synchronize_device(self.dev)
        self.trace = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self.out = self.ops()
        ttnn.end_trace_capture(self.dev, self.trace, cq_id=0)
        ttnn.synchronize_device(self.dev)

    def set_p(self, p):
        self.stack.set_pos(self.pos, p)
        self.stack.set_rot(self.rot, p)

    def step(self, p):
        self.set_p(p)
        if self.trace is None:
            out = self.ops()
        else:
            ttnn.execute_trace(self.dev, self.trace, cq_id=0, blocking=False)
            out = self.out
        ttnn.copy(out, self.ids)
        return out


class TtPhotonB:
    def __init__(self, dev, ref, batch, mode="open"):
        assert batch % 32 == 0 and mode in ("open", "closed")
        self.dev, self.B, self.mode = dev, batch, mode
        self.D = D = ref.d
        self.E = ref.emb_in.weight.shape[1]
        self.enc1 = TtStackB(dev, ref.enc1, batch, ref.enc1.max_len)
        self.enc2 = TtStackB(dev, ref.enc2, batch, ref.enc2.max_len)
        self.dec2 = TtStackB(dev, ref.dec2, batch)
        self.dec1 = TtStackB(dev, ref.dec1, batch)
        self.ckc = self.enc1.ckc
        self.emb_in = dev_t(ref.emb_in.weight.detach().float(), dev, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.emb_dec = dev_t(ref.emb_dec.weight.detach().float(), dev, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.head = lin_w(ref.head, dev)[0]
        self.conv2 = lin_w(ref.conv2, dev)
        if mode == "open":  # the open-mode flag is a constant added before conv2, so it folds into the bias
            b_open = ref.conv2.bias.detach().float() + ref.conv2.weight.detach().float() @ ref.open_flag.detach().float()
            self.conv2 = (self.conv2[0], dev_t(b_open.reshape(1, 1, 1, -1), dev))
        self.conv1 = lin_w(ref.conv1, dev)
        self.chunk2 = lin_w(ref.chunk2, dev)
        self.chunk2_norm = norm_w(ref.chunk2_norm, dev)
        self.mask2 = [chunk_mask(R + j, batch, dev) for j in range(C2)]
        self.mask1 = [chunk_mask(R + j, C2 * batch, dev) for j in range(C1)]
        self.pos1 = [self.enc1.new_pos() for _ in range(C2)]
        self.pos2 = self.enc2.new_pos()
        self.rot_e1 = [self.enc1.new_rot() for _ in range(C2)]
        self.rot_e2 = self.enc2.new_rot()
        # local decoders: rows are position-major, so row i sits at position i // N
        self.rot2 = [self.dec2.new_rot(torch.arange((R + j) * batch) // batch) for j in range(C2)]
        self.rot1 = [self.dec1.new_rot(torch.arange((R + j) * C2 * batch) // (C2 * batch)) for j in range(C1)]
        self.rot1c = [self.dec1.new_rot(torch.arange((R + j) * batch) // batch) for j in range(C1)]  # closed mode: B chunks
        self.x2 = dev_t(torch.zeros(1, 1, batch, D), dev)
        self.ids = [
            ttnn.from_torch(
                torch.zeros(1, C2 * batch, dtype=torch.int32), dtype=ttnn.uint32, device=dev, mesh_mapper=MESH["mapper"]
            )
            for _ in range(C1)
        ]
        self.trace = None

    def _split(self, u, n):
        D = self.D
        return [ttnn.slice(u, [0, 0, 0, r * D], [1, 1, n, (r + 1) * D]) for r in range(R)]

    def decode(self, x2, debug=None):
        """x2: [1, 1, B, D] -> 4 id tensors [1, 4B]; ids[j'][j * B + b] is token 4 * j + j' of stream b."""
        B, D, N = self.B, self.D, C2 * self.B
        u = self._split(ttnn.linear(x2, self.conv2[0], bias=self.conv2[1], compute_kernel_config=self.ckc), B)
        lat = []
        for j in range(C2):
            y = self.dec2.full(ttnn.concat(u + lat, dim=2), self.mask2[j], self.rot2[j])
            lat.append(ttnn.slice(y, [0, 0, (R - 1 + j) * B, 0], [1, 1, (R + j) * B, D]))
        x1 = ttnn.concat(lat, dim=2)
        u = self._split(ttnn.linear(x1, self.conv1[0], bias=self.conv1[1], compute_kernel_config=self.ckc), N)
        emb, toks = [], []
        for j in range(C1):
            y = self.dec1.full(ttnn.concat(u + emb, dim=2), self.mask1[j], self.rot1[j])
            r = ttnn.slice(y, [0, 0, (R - 1 + j) * N, 0], [1, 1, (R + j) * N, D])
            logits = ttnn.linear(r, self.head, compute_kernel_config=self.ckc)
            t = argmax_ids(logits)
            toks.append(t)
            if j < C1 - 1:
                emb.append(ttnn.reshape(ttnn.embedding(t, self.emb_dec, layout=ttnn.TILE_LAYOUT), (1, 1, N, D)))
            if debug is not None and j == 0:
                debug["x1"] = read(x1).float()
                debug["logits0"] = read(logits).float()
        return toks

    def encode(self, toks):
        """toks: 4 id tensors [1, 4B] -> next level-2 state [1, 1, B, D]; writes both encoder caches."""
        B, D, N = self.B, self.D, C2 * self.B
        e = [ttnn.reshape(ttnn.embedding(t, self.emb_in, layout=ttnn.TILE_LAYOUT), (1, 1, N, self.E)) for t in toks]
        a1 = ttnn.concat(e, dim=3)
        outs = []
        for g in range(C2):
            outs.append(self.enc1.step(ttnn.slice(a1, [0, 0, g * B, 0], [1, 1, (g + 1) * B, D]), self.pos1[g], self.rot_e1[g]))
        a2 = ttnn.rms_norm(ttnn.concat(outs, dim=3), weight=self.chunk2_norm, epsilon=1e-6, compute_kernel_config=self.ckc)
        a2 = ttnn.linear(a2, self.chunk2[0], bias=self.chunk2[1], compute_kernel_config=self.ckc)
        return self.enc2.step(a2, self.pos2, self.rot_e2)

    def set_positions(self, chunk2_index, p1=None):
        for g in range(C2):
            p = chunk2_index * C2 + g if p1 is None else p1
            self.enc1.set_pos(self.pos1[g], p)
            self.enc1.set_rot(self.rot_e1[g], p)
        self.enc2.set_pos(self.pos2, chunk2_index)
        self.enc2.set_rot(self.rot_e2, chunk2_index)

    def to_layout(self, toks16):
        """[B, 16] stream-major tokens -> [4, 4B] in the chip layout."""
        return toks16.view(self.B, C2, C1).permute(2, 1, 0).reshape(C1, C2 * self.B)

    def from_layout(self, ids):
        """[4, 4B] -> [B, 16]."""
        return ids.view(C1, C2, self.B).permute(2, 1, 0).reshape(self.B, C1 * C2)

    def prefill_chunk(self, toks16, chunk2_index):
        lay = self.to_layout(toks16).to(torch.int32)
        for j in range(C1):
            ttnn.copy_host_to_device_tensor(host_t(lay[j : j + 1].contiguous(), ttnn.uint32), self.ids[j])
        self.set_positions(chunk2_index)
        ttnn.copy(self.encode(self.ids), self.x2)

    def closed_ops(self, debug=None):
        """Closed-loop cycle: 4 tokens at a time; each unit is encoded as soon as it is written and the level-2
        decoder reads those true states. Returns 16 id tensors [1, B] (unit-major: index 4 * j + i) and the new state."""
        B, D = self.B, self.D
        u = self._split(ttnn.linear(self.x2, self.conv2[0], bias=self.conv2[1], compute_kernel_config=self.ckc), B)
        x1s, toks = [], []
        for j in range(C2):
            y = self.dec2.full(ttnn.concat(u + x1s, dim=2), self.mask2[j], self.rot2[j])
            z = ttnn.slice(y, [0, 0, (R - 1 + j) * B, 0], [1, 1, (R + j) * B, D])
            u1 = self._split(ttnn.linear(z, self.conv1[0], bias=self.conv1[1], compute_kernel_config=self.ckc), B)
            emb, unit = [], []
            for i in range(C1):
                y1 = self.dec1.full(ttnn.concat(u1 + emb, dim=2), self.mask2[i], self.rot1c[i])
                r = ttnn.slice(y1, [0, 0, (R - 1 + i) * B, 0], [1, 1, (R + i) * B, D])
                logits = ttnn.linear(r, self.head, compute_kernel_config=self.ckc)
                if debug is not None and j == 0 and i == 0:
                    debug["z0"] = read(z).float()
                    debug["logits0"] = read(logits).float()
                t = argmax_ids(logits)
                unit.append(t)
                if i < C1 - 1:
                    emb.append(ttnn.reshape(ttnn.embedding(t, self.emb_dec, layout=ttnn.TILE_LAYOUT), (1, 1, B, D)))
            toks += unit
            e = [ttnn.reshape(ttnn.embedding(t, self.emb_in, layout=ttnn.TILE_LAYOUT), (1, 1, B, self.E)) for t in unit]
            x1s.append(self.enc1.step(ttnn.concat(e, dim=3), self.pos1[j], self.rot_e1[j]))
        a2 = ttnn.rms_norm(ttnn.concat(x1s, dim=3), weight=self.chunk2_norm, epsilon=1e-6, compute_kernel_config=self.ckc)
        a2 = ttnn.linear(a2, self.chunk2[0], bias=self.chunk2[1], compute_kernel_config=self.ckc)
        return toks, self.enc2.step(a2, self.pos2, self.rot_e2)

    def tokens(self, reads):
        """Host tensors read from one cycle (one chip's rows) -> [B, 16] in stream order."""
        if self.mode == "closed":
            return torch.stack([r.reshape(self.B) for r in reads], 1)
        return self.from_layout(torch.cat([r.reshape(1, -1) for r in reads], 0))

    def cycle_ops(self):
        if self.mode == "closed":
            return self.closed_ops()
        toks = self.decode(self.x2)
        return toks, self.encode(toks)

    def capture(self):
        self.set_positions(self.enc2.max_seq - 1, self.enc1.max_seq - 1)  # scratch slots, never real positions
        self.cycle_ops()
        ttnn.synchronize_device(self.dev)
        self.trace = ttnn.begin_trace_capture(self.dev, cq_id=0)
        self.out_toks, self.out_x2 = self.cycle_ops()
        ttnn.end_trace_capture(self.dev, self.trace, cq_id=0)
        ttnn.synchronize_device(self.dev)

    def cycle(self, chunk2_index):
        self.set_positions(chunk2_index)
        if self.trace is None:
            toks, x2 = self.cycle_ops()
        else:
            ttnn.execute_trace(self.dev, self.trace, cq_id=0, blocking=False)
            toks, x2 = self.out_toks, self.out_x2
        ttnn.copy(x2, self.x2)
        return toks
