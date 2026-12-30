"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # Simple slot packing that just uses one slot per instruction bundle
        instrs = []
        for engine, slot in slots:
            instrs.append({engine: [slot]})
        return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_hash(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
            slots.append(("alu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi))))

        return slots

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        import heapq
        from collections import defaultdict
        HASH_SCALAR_VALS = [
            4097,
            0x7ED55D16,
            0xC761C23C,
            19,
            33,
            0x165667B1,
            0xD3A2646C,
            9,
            0xFD7046C5,
            0xB55A4F09,
            16,
        ]
        BIG_HASH_VALS = [
            0x7ED55D16,
            0xC761C23C,
            0x165667B1,
            0xD3A2646C,
            0xFD7046C5,
            0xB55A4F09,
        ]

        class Reg:
            __slots__ = ("id", "addr")
            def __init__(self, rid, addr=None):
                self.id = rid
                self.addr = addr

        class Node:
            __slots__ = ("id","kind","engine","slot","reads","writes","vec","rnd",
                         "flex_opn","flex_dest","flex_a","flex_b","p6","tag")
            def __init__(self):
                self.p6 = None
                self.tag = None

        def build_generated(forest_height, n_nodes, batch_size, rounds, cfg):
            assert batch_size % VLEN == 0
            nvec = batch_size // VLEN
            wrap_period = forest_height + 1

            depth4_rounds = []
            if forest_height >= 4:
                depth4_rounds = [r for r in range(rounds) if (r % wrap_period) == 4]

            conv_set = set()
            if cfg.get("conv_override") is not None:
                conv_set = {(int(v), int(r)) for v, r in cfg["conv_override"]}
            else:
                if depth4_rounds and (rounds - 1) in depth4_rounds:
                    r_last4 = rounds - 1
                    if cfg.get("conv_last_vectors") is not None:
                        for v in cfg["conv_last_vectors"]:
                            conv_set.add((int(v), r_last4))
                    else:
                        K15 = int(cfg.get("K15", 0))
                        cands = list(range(nvec))
                        if cfg.get("conv_from_end", False):
                            chosen = cands[-min(K15, len(cands)):] if K15 > 0 else []
                        else:
                            chosen = cands[:min(K15, len(cands))] if K15 > 0 else []
                        for v in chosen:
                            conv_set.add((v, r_last4))
                K4 = int(cfg.get("K4", 0))
                if K4 > 0:
                    cands4 = []
                    for v in range(nvec):
                        for r in depth4_rounds:
                            if r != rounds - 1:
                                cands4.append((v, r))
                    conv_set |= set(cands4[:min(K4, len(cands4))])
            # only allow conversions at real depth-4 rounds
            conv_set = {(v, r) for (v, r) in conv_set if r in depth4_rounds}

            need_d4_node = bool(depth4_rounds)
            need_runtime_consts = need_d4_node
            need_tree4 = bool(conv_set)
            spec_vecs = set(cfg.get("spec_vecs", ()))
            early_madd_vecs = set(cfg.get("early_madd_vecs", ()))
            d1_madd_vecs = set(cfg.get("d1_madd_vecs", ()))
            use_fast_setup = bool(cfg.get("fast_setup", False))
            flow_val_addrs = int(cfg.get("flow_val_addrs", 11))
            d0_alu_vecs = set(cfg.get("d0_alu_vecs", ()))

            next_rid = 0
            fresh_regs = []
            fresh_ids = {}
            def new_reg(addr=None):
                nonlocal next_rid
                r = Reg(next_rid, addr)
                next_rid += 1
                return r
            def new_temp():
                nonlocal next_rid
                r = Reg(next_rid, None)
                next_rid += 1
                fresh_regs.append(r)
                fresh_ids[r.id] = r
                return r

            sp = 0
            def alloc(length=1):
                nonlocal sp
                a = sp
                sp += length
                assert sp <= SCRATCH_SIZE, f"out of scratch {sp}"
                return a

            val_regs = [new_reg(alloc(VLEN)) for _ in range(nvec)]
            k_regs = [new_reg(alloc(VLEN)) for _ in range(nvec)]
            # k_regs holds b0 through depth 4, then the actual memory address
            # P + idx through depths 4..forest_height.

            raw_vals = list(HASH_SCALAR_VALS) + [1, 2, 4, 6, 8, 15]
            scalar_vals = []
            for v in raw_vals:
                if v not in scalar_vals:
                    scalar_vals.append(v)
            sa = {v: alloc(1) for v in scalar_vals}
            s_zero = alloc(1) if use_fast_setup else None
            p_forest = alloc(1)
            p_values = alloc(1)
            p_tmp = alloc(1)
            s_tmp = alloc(1)
            hc_mem = bool(cfg.get("hc_mem", False))
            hc_val_addr_slots = [alloc(1) for _ in range(nvec)] if hc_mem else None
            if need_runtime_consts:
                s_1mP = alloc(1)
                s_2mP = alloc(1)
                p_base4 = alloc(1)
                p_base4_p8 = alloc(1)

            required_vec_vals = list(HASH_SCALAR_VALS) + [1, 2, 4]
            if need_runtime_consts:
                required_vec_vals.append(8)
            vec_vals_unique = []
            for v in required_vec_vals:
                if v not in vec_vals_unique:
                    vec_vals_unique.append(v)
            vec_const = {}
            for v in vec_vals_unique:
                vec_const[v] = new_reg(alloc(VLEN))
            if need_runtime_consts:
                vc_1mP = new_reg(alloc(VLEN))
                vc_2mP = new_reg(alloc(VLEN))
                vc_base4 = new_reg(alloc(VLEN))
                vc_base4_p8 = new_reg(alloc(VLEN))
            else:
                vc_1mP = vc_2mP = vc_base4 = vc_base4_p8 = None

            mux_depth_max = min(3, forest_height)
            n_tree_consts = (1 << (mux_depth_max + 1)) - 1
            tree_consts = [new_reg(alloc(VLEN)) for _ in range(n_tree_consts)]
            tree_diff1 = new_reg(alloc(VLEN)) if d1_madd_vecs else None
            tree_diff2 = [new_reg(alloc(VLEN)) for _ in range(2)] if early_madd_vecs else None
            tree_diff3 = [new_reg(alloc(VLEN)) for _ in range(4)] if early_madd_vecs else None
            tree4_consts = None
            if need_tree4:
                tree4_consts = [new_reg(alloc(VLEN)) for _ in range(16)]

            nodes = []
            cur_vec = -1
            cur_rnd = -1

            def word_keys(tok):
                if isinstance(tok, int):
                    return [("s", tok)]
                reg, j = tok
                return [(reg.id, j)]
            def vreg_keys(reg):
                return [(reg.id, j) for j in range(VLEN)]

            def add_node(kind, engine=None, slot=None, reads=(), writes=(), vec=None, rnd=None,
                         flex_opn=None, flex_dest=None, flex_a=None, flex_b=None):
                n = Node()
                n.id = len(nodes)
                n.kind = kind
                n.engine = engine
                n.slot = slot
                n.reads = set(reads)
                n.writes = set(writes)
                n.vec = cur_vec if vec is None else vec
                n.rnd = cur_rnd if rnd is None else rnd
                n.flex_opn = flex_opn
                n.flex_dest = flex_dest
                n.flex_a = flex_a
                n.flex_b = flex_b
                nodes.append(n)
                return n

            def emit_alu(opn, dest_tok, a_tok, b_tok, vec=-1, rnd=-1):
                return add_node("fixed", "alu", (opn, dest_tok, a_tok, b_tok),
                         word_keys(a_tok)+word_keys(b_tok), word_keys(dest_tok), vec, rnd)
            def emit_add_imm(dest_tok, a_tok, imm, vec=-1, rnd=-1):
                return add_node("fixed", "flow", ("add_imm", dest_tok, a_tok, imm),
                         word_keys(a_tok), word_keys(dest_tok), vec, rnd)
            def emit_valu(opn, dest_reg, a_reg, b_reg, vec=-1, rnd=-1):
                return add_node("fixed", "valu", (opn, dest_reg, a_reg, b_reg),
                         vreg_keys(a_reg)+vreg_keys(b_reg), vreg_keys(dest_reg), vec, rnd)
            def emit_madd(dest_reg, a_reg, b_reg, c_reg, vec=None, rnd=None):
                return add_node("fixed", "valu", ("multiply_add", dest_reg, a_reg, b_reg, c_reg),
                         vreg_keys(a_reg)+vreg_keys(b_reg)+vreg_keys(c_reg), vreg_keys(dest_reg), vec, rnd)
            def emit_vselect(dest_reg, cond_reg, a_reg, b_reg, vec=None, rnd=None):
                add_node("fixed", "flow", ("vselect", dest_reg, cond_reg, a_reg, b_reg),
                         vreg_keys(cond_reg)+vreg_keys(a_reg)+vreg_keys(b_reg), vreg_keys(dest_reg), vec, rnd)
            def emit_vload(dest_reg, addr_tok, vec=-1, rnd=-1):
                return add_node("fixed", "load", ("vload", dest_reg, addr_tok),
                         word_keys(addr_tok), vreg_keys(dest_reg), vec, rnd)
            def emit_vstore(addr_tok, src_reg, vec=None, rnd=None):
                add_node("fixed", "store", ("vstore", addr_tok, src_reg),
                         word_keys(addr_tok)+vreg_keys(src_reg), [], vec, rnd)
            def emit_load_scalar(dest_tok, addr_tok, vec=None, rnd=None):
                return add_node("fixed", "load", ("load", dest_tok, addr_tok),
                         word_keys(addr_tok), word_keys(dest_tok), vec, rnd)
            def emit_load_const(dest_addr, val):
                return add_node("fixed", "load", ("const", dest_addr, val), [], [("s", dest_addr)],
                         vec=-1, rnd=-1)
            def emit_vbroadcast(dest_reg, src_tok, vec=-1, rnd=-1):
                return add_node("fixed", "valu", ("vbroadcast", dest_reg, src_tok),
                         word_keys(src_tok), vreg_keys(dest_reg), vec, rnd)

            def operand_keys(spec):
                if spec[0] == "r":
                    return vreg_keys(spec[1])
                else:
                    v = spec[1]
                    return [("s", sa[v])] + vreg_keys(vec_const[v])

            def emit_flex(opn, dest_reg, a_spec, b_spec, vec=None, rnd=None):
                reads = operand_keys(a_spec) + operand_keys(b_spec)
                return add_node("flex", reads=reads, writes=vreg_keys(dest_reg), vec=vec, rnd=rnd,
                         flex_opn=opn, flex_dest=dest_reg, flex_a=a_spec, flex_b=b_spec)

            def emit_tri(dest_reg, bit_reg, vec=None, rnd=None):
                reads = vreg_keys(bit_reg) + vreg_keys(vc_1mP) + vreg_keys(vc_2mP) + [("s", s_1mP)]
                nd = add_node("tri", reads=reads, writes=vreg_keys(dest_reg), vec=vec, rnd=rnd)
                nd.p6 = (dest_reg, bit_reg, s_1mP, vc_1mP, vc_2mP)
                return nd

            def emit_dual(dest_reg, cond_reg, vec=None, rnd=None):
                reads = vreg_keys(cond_reg) + vreg_keys(vc_base4) + vreg_keys(vc_base4_p8) + vreg_keys(vec_const[8])
                nd = add_node("dual", reads=reads, writes=vreg_keys(dest_reg), vec=vec, rnd=rnd)
                nd.p6 = (dest_reg, cond_reg, vc_base4, vc_base4_p8, vec_const[8])
                return nd

            def emit_addr4(dest_reg, b0_reg, b1_reg, b2_reg, b3_reg, rnd):
                t1 = new_temp()
                n1 = emit_dual(t1, b0_reg, rnd=rnd)
                t2 = new_temp()
                n2 = emit_madd(t2, b1_reg, vec_const[4], t1, rnd=rnd)
                t3 = new_temp()
                n3 = emit_madd(t3, b2_reg, vec_const[2], t2, rnd=rnd)
                n4 = emit_flex("+", dest_reg, ("r", t3), ("r", b3_reg), rnd=rnd)
                n1.tag = n2.tag = n3.tag = n4.tag = "addr"

            def emit_value_addrs_alu():
                G = min(8, nvec)
                off_tok = {1: sa[8]}
                if G >= 2:
                    off_reg = new_temp()
                    for c in range(2, G + 1):
                        off_tok[c] = (off_reg, c - 2)
                    for c in range(2, G + 1):
                        a = c // 2
                        b = c - a
                        emit_alu("+", off_tok[c], off_tok[a], off_tok[b], vec=-1, rnd=-1)
                off_step = off_tok[G]
                nblocks = (nvec + VLEN - 1) // VLEN
                addr_regs = [new_temp() for _ in range(nblocks)]
                tokens = [None] * nvec
                tokens[0] = p_values
                starts = [p_values]
                for c in range(1, G):
                    tok = (addr_regs[c // VLEN], c % VLEN)
                    emit_alu("+", tok, p_values, off_tok[c], vec=-1, rnd=-1)
                    tokens[c] = tok
                    starts.append(tok)
                for c in range(G):
                    prev = starts[c]
                    m = 1
                    while c + m * G < nvec:
                        i = c + m * G
                        tok = (addr_regs[i // VLEN], i % VLEN)
                        emit_alu("+", tok, prev, off_step, vec=-1, rnd=-1)
                        tokens[i] = tok
                        prev = tok
                        m += 1
                return tokens

            def emit_value_addrs_fast():
                nblocks = (nvec + VLEN - 1) // VLEN
                addr_regs = [new_temp() for _ in range(nblocks)]
                tokens = [None] * nvec
                tokens[0] = p_values
                if nvec == 1:
                    return tokens
                tokens[1] = (addr_regs[0], 1)
                nd_a1 = emit_alu("+", tokens[1], p_values, sa[8], vec=-1, rnd=-1)
                extra[nd_a1.id] = 96000.0
                if nvec == 2:
                    return tokens
                tokens[2] = (addr_regs[0], 2)
                nd_f2 = emit_add_imm(tokens[2], p_values, 16, vec=-1, rnd=-1)
                extra[nd_f2.id] = 95000.0
                flow_used = 1
                p0 = tokens[1]
                p1 = tokens[2]
                for i in range(3, nvec):
                    tok = (addr_regs[i // VLEN], i % VLEN)
                    if (i % 2 == 0) and flow_used < flow_val_addrs:
                        nd = emit_add_imm(tok, p1, 16, vec=-1, rnd=-1)
                        extra[nd.id] = 95000.0 - i * 10.0
                        p1 = tok
                        flow_used += 1
                    elif i % 2 == 1:
                        nd = emit_alu("+", tok, p0, sa[16], vec=-1, rnd=-1)
                        extra[nd.id] = 95000.0 - i * 10.0
                        p0 = tok
                    else:
                        nd = emit_alu("+", tok, p1, sa[16], vec=-1, rnd=-1)
                        extra[nd.id] = 95000.0 - i * 10.0
                        p1 = tok
                    tokens[i] = tok
                return tokens

            # --- setup ---
            extra = {}
            cur_vec = -1; cur_rnd = -1
            const_load_nodes = {}
            hc_extra_loads = []
            hc_addr_load_nodes = None
            if hc_mem:
                for v in scalar_vals:
                    nd = emit_load_const(sa[v], v)
                    const_load_nodes[v] = nd
                p_forest_load_node = emit_load_const(p_forest, 7)
                p_tmp_load_node = emit_load_const(p_tmp, 15)
                p_values_load_node = p_tmp_load_node
                hc_runtime_load_nodes = {}
                if need_runtime_consts:
                    hc_runtime_load_nodes["s1"] = emit_load_const(s_1mP, (1 - 7) % (2**32))
                    hc_runtime_load_nodes["s2"] = emit_load_const(s_2mP, (2 - 7) % (2**32))
                    hc_runtime_load_nodes["b4"] = emit_load_const(p_base4, 22)
                    hc_runtime_load_nodes["b4p8"] = emit_load_const(p_base4_p8, 30)
                pval = 7 + n_nodes + batch_size
                hc_addr_load_nodes = [emit_load_const(hc_val_addr_slots[i], pval + VLEN * i)
                                      for i in range(nvec)]
            elif use_fast_setup:
                const_load_nodes[4] = emit_load_const(sa[4], 4)
                const_load_nodes[6] = emit_load_const(sa[6], 6)
                n_4097 = emit_add_imm(sa[4097], s_zero, 4097, vec=-1, rnd=-1)
                extra[n_4097.id] = 200000.0
                n_c0 = emit_add_imm(sa[0x7ED55D16], s_zero, 0x7ED55D16, vec=-1, rnd=-1)
                extra[n_c0.id] = 199000.0
                n_s1 = emit_alu("==", sa[1], s_zero, s_zero, vec=-1, rnd=-1)
                extra[n_s1.id] = 190000.0
                n_s2 = emit_alu("+", sa[2], sa[1], sa[1], vec=-1, rnd=-1)
                extra[n_s2.id] = 189000.0
                n_s8 = emit_alu("+", sa[8], sa[4], sa[4], vec=-1, rnd=-1)
                extra[n_s8.id] = 188000.0
                n_s16 = emit_alu("*", sa[16], sa[4], sa[4], vec=-1, rnd=-1)
                extra[n_s16.id] = 187500.0
                n_s3 = emit_alu("-", s_tmp, sa[4], sa[1], vec=-1, rnd=-1)
                extra[n_s3.id] = 187000.0
                n_s19 = emit_alu("+", sa[19], sa[16], s_tmp, vec=-1, rnd=-1)
                extra[n_s19.id] = 186500.0
                n_s9 = emit_alu("+", sa[9], sa[8], sa[1], vec=-1, rnd=-1)
                extra[n_s9.id] = 186000.0
                n_s15 = emit_alu("-", sa[15], sa[16], sa[1], vec=-1, rnd=-1)
                extra[n_s15.id] = 185000.0
                n_s33 = emit_alu("+", sa[33], sa[16], sa[16], vec=-1, rnd=-1)
                extra[n_s33.id] = 182000.0
                n_s33b = emit_alu("+", sa[33], sa[33], sa[1], vec=-1, rnd=-1)
                extra[n_s33b.id] = 181000.0
                for v in BIG_HASH_VALS:
                    if v == 0x7ED55D16:
                        continue
                    const_load_nodes[v] = emit_load_const(sa[v], v)
                p_forest_load_node = emit_load_scalar(p_forest, sa[4], vec=-1, rnd=-1)
                p_values_load_node = emit_load_scalar(p_values, sa[6], vec=-1, rnd=-1)
                emit_alu("+", p_tmp, p_forest, sa[8], vec=-1, rnd=-1)
                if need_runtime_consts:
                    emit_alu("-", s_1mP, sa[1], p_forest, vec=-1, rnd=-1)
                    emit_alu("-", s_2mP, sa[2], p_forest, vec=-1, rnd=-1)
                    emit_alu("+", p_base4, p_forest, sa[15], vec=-1, rnd=-1)
                    emit_alu("+", p_base4_p8, p_base4, sa[8], vec=-1, rnd=-1)
            else:
                def make_const(v):
                    nd = emit_load_const(sa[v], v)
                    const_load_nodes[v] = nd
                    return nd
                for v in [4, 6] + BIG_HASH_VALS:
                    make_const(v)
                # scalar ALU constant generation
                emit_alu("==", sa[1], sa[4], sa[4], vec=-1, rnd=-1)
                emit_alu("+", sa[2], sa[1], sa[1], vec=-1, rnd=-1)
                emit_alu("+", sa[8], sa[4], sa[4], vec=-1, rnd=-1)
                emit_alu("<<", sa[16], sa[4], sa[2], vec=-1, rnd=-1)
                emit_alu("-", sa[15], sa[16], sa[1], vec=-1, rnd=-1)
                emit_alu("+", sa[19], sa[16], sa[2], vec=-1, rnd=-1)
                emit_alu("+", sa[19], sa[19], sa[1], vec=-1, rnd=-1)
                emit_alu("+", sa[33], sa[16], sa[16], vec=-1, rnd=-1)
                emit_alu("+", sa[33], sa[33], sa[1], vec=-1, rnd=-1)
                emit_alu("+", sa[9], sa[8], sa[1], vec=-1, rnd=-1)
                emit_alu("+", s_tmp, sa[8], sa[2], vec=-1, rnd=-1)
                emit_alu("<<", sa[4097], sa[4], s_tmp, vec=-1, rnd=-1)
                emit_alu("+", sa[4097], sa[4097], sa[1], vec=-1, rnd=-1)

                p_forest_load_node = emit_load_scalar(p_forest, sa[4], vec=-1, rnd=-1)
                p_values_load_node = emit_load_scalar(p_values, sa[6], vec=-1, rnd=-1)
                emit_alu("+", p_tmp, p_forest, sa[8], vec=-1, rnd=-1)
                if need_runtime_consts:
                    emit_alu("-", s_1mP, sa[1], p_forest, vec=-1, rnd=-1)
                    emit_alu("-", s_2mP, sa[2], p_forest, vec=-1, rnd=-1)
                    emit_alu("+", p_base4, p_forest, sa[15], vec=-1, rnd=-1)
                    emit_alu("+", p_base4_p8, p_base4, sa[8], vec=-1, rnd=-1)

            tree_low = new_temp()
            tree_low_node = emit_vload(tree_low, p_forest, vec=-1, rnd=-1)
            tree_high = None
            tree_high_node = None
            if n_tree_consts > 8:
                tree_high = new_temp()
                tree_high_node = emit_vload(tree_high, p_tmp, vec=-1, rnd=-1)
            tree4_low = tree4_high = None
            tree4_low_node = tree4_high_node = None
            if need_tree4:
                tree4_low = new_temp()
                tree4_low_node = emit_vload(tree4_low, p_base4, vec=-1, rnd=-1)
                tree4_high = new_temp()
                tree4_high_node = emit_vload(tree4_high, p_base4_p8, vec=-1, rnd=-1)

            for v in vec_vals_unique:
                nd = emit_vbroadcast(vec_const[v], sa[v], vec=-1, rnd=-1)
                if use_fast_setup and v in (4097, 0x7ED55D16, 19, 0xC761C23C):
                    extra[nd.id] = 150000.0
            if need_runtime_consts:
                emit_vbroadcast(vc_1mP, s_1mP, vec=-1, rnd=-1)
                emit_vbroadcast(vc_2mP, s_2mP, vec=-1, rnd=-1)
                emit_vbroadcast(vc_base4, p_base4, vec=-1, rnd=-1)
                emit_vbroadcast(vc_base4_p8, p_base4_p8, vec=-1, rnd=-1)
            for idx in range(n_tree_consts):
                src = (tree_low, idx) if idx < 8 else (tree_high, idx - 8)
                nd = emit_vbroadcast(tree_consts[idx], src, vec=-1, rnd=-1)
                if use_fast_setup:
                    extra[nd.id] = 140000.0 - idx * 100.0
            if d1_madd_vecs:
                nd = emit_flex("-", tree_diff1, ("r", tree_consts[2]), ("r", tree_consts[1]), rnd=-1)
                extra[nd.id] = 136000.0
            if early_madd_vecs:
                nd = emit_valu("-", tree_diff2[0], tree_consts[5], tree_consts[3], vec=-1, rnd=-1)
                extra[nd.id] = 135000.0
                nd = emit_valu("-", tree_diff2[1], tree_consts[6], tree_consts[4], vec=-1, rnd=-1)
                extra[nd.id] = 134900.0
                for oo in range(4):
                    nd = emit_valu("-", tree_diff3[oo], tree_consts[11+oo], tree_consts[7+oo], vec=-1, rnd=-1)
                    extra[nd.id] = 134800.0 - oo * 100.0
            tree4_bcast_nodes = []
            if need_tree4:
                for idx in range(16):
                    src = (tree4_low, idx) if idx < 8 else (tree4_high, idx - 8)
                    tree4_bcast_nodes.append(emit_vbroadcast(tree4_consts[idx], src, vec=-1, rnd=-1))
            if hc_mem:
                val_addr_tokens = hc_val_addr_slots
            elif use_fast_setup:
                val_addr_tokens = emit_value_addrs_fast()
            else:
                val_addr_tokens = emit_value_addrs_alu()
            val_load_nodes = []
            for i in range(nvec):
                val_load_nodes.append(emit_vload(val_regs[i], val_addr_tokens[i], vec=-1, rnd=-1))

            # load ordering for startup
            load_order_nodes = []
            add_load_order = load_order_nodes.append
            if hc_mem:
                add_load_order(p_forest_load_node)
                add_load_order(hc_addr_load_nodes[0])
                add_load_order(tree_low_node)
                add_load_order(val_load_nodes[0])
                for v in [4097, 0x7ED55D16, 0xC761C23C, 19]:
                    add_load_order(const_load_nodes[v])
                add_load_order(p_tmp_load_node)
                for v in [33, 0x165667B1, 0xD3A2646C, 9]:
                    add_load_order(const_load_nodes[v])
                for v in [0xFD7046C5, 0xB55A4F09, 16]:
                    add_load_order(const_load_nodes[v])
                for v in [1, 2, 4, 6, 8, 15]:
                    if v in const_load_nodes:
                        add_load_order(const_load_nodes[v])
                if tree_high_node is not None:
                    add_load_order(tree_high_node)
                if need_runtime_consts:
                    for key in ("b4", "b4p8", "s1", "s2"):
                        add_load_order(hc_runtime_load_nodes[key])
                for i in range(1, nvec):
                    add_load_order(hc_addr_load_nodes[i])
                    add_load_order(val_load_nodes[i])
                if tree4_low_node is not None:
                    add_load_order(tree4_low_node)
                if tree4_high_node is not None:
                    add_load_order(tree4_high_node)
            elif use_fast_setup:
                add_load_order(const_load_nodes[4])
                add_load_order(const_load_nodes[6])
                add_load_order(p_forest_load_node)
                add_load_order(p_values_load_node)
                add_load_order(tree_low_node)
                add_load_order(val_load_nodes[0])
                interleave_pairs = [
                    (1, 0xC761C23C), (2, 19), (3, 33), (4, 0x165667B1),
                    (5, 0xD3A2646C), (6, 9), (7, 0xFD7046C5), (8, 0xB55A4F09), (9, 16),
                ]
                for vi, cv in interleave_pairs:
                    if vi < nvec:
                        add_load_order(val_load_nodes[vi])
                    if cv in const_load_nodes:
                        add_load_order(const_load_nodes[cv])
                for v in [1, 8, 2, 15]:
                    if v in const_load_nodes:
                        add_load_order(const_load_nodes[v])
                if tree_high_node is not None:
                    add_load_order(tree_high_node)
                for i in range(10, nvec):
                    add_load_order(val_load_nodes[i])
                if tree4_low_node is not None:
                    add_load_order(tree4_low_node)
                if tree4_high_node is not None:
                    add_load_order(tree4_high_node)
            else:
                add_load_order(const_load_nodes[4])
                add_load_order(const_load_nodes[6])
                add_load_order(p_forest_load_node)
                add_load_order(p_values_load_node)
                add_load_order(tree_low_node)
                add_load_order(val_load_nodes[0])
                for v in BIG_HASH_VALS:
                    add_load_order(const_load_nodes[v])
                for i in range(1, nvec):
                    add_load_order(val_load_nodes[i])
                if tree_high_node is not None:
                    add_load_order(tree_high_node)
                if tree4_low_node is not None:
                    add_load_order(tree4_low_node)
                if tree4_high_node is not None:
                    add_load_order(tree4_high_node)
            seen_ids = {nd.id for nd in load_order_nodes}
            for nd in nodes:
                if nd.kind == "fixed" and nd.engine == "load" and nd.id not in seen_ids and nd.vec < 0:
                    add_load_order(nd)
            for rank, nd in enumerate(load_order_nodes):
                extra[nd.id] = 100000.0 - rank * 100.0

            # --- main rounds ---
            def emit_hash(val_reg, rnd):
                emit_madd(val_reg, val_reg, vec_const[4097], vec_const[0x7ED55D16], rnd=rnd)
                t = new_temp()
                emit_flex("^", t, ("r", val_reg), ("c", 0xC761C23C), rnd=rnd)
                emit_flex(">>", val_reg, ("r", val_reg), ("c", 19), rnd=rnd)
                emit_flex("^", val_reg, ("r", t), ("r", val_reg), rnd=rnd)
                emit_madd(val_reg, val_reg, vec_const[33], vec_const[0x165667B1], rnd=rnd)
                t = new_temp()
                emit_flex("+", t, ("r", val_reg), ("c", 0xD3A2646C), rnd=rnd)
                emit_flex("<<", val_reg, ("r", val_reg), ("c", 9), rnd=rnd)
                emit_flex("^", val_reg, ("r", t), ("r", val_reg), rnd=rnd)
                emit_madd(val_reg, val_reg, vec_const[9], vec_const[0xFD7046C5], rnd=rnd)
                t = new_temp()
                emit_flex("^", t, ("r", val_reg), ("c", 0xB55A4F09), rnd=rnd)
                emit_flex(">>", val_reg, ("r", val_reg), ("c", 16), rnd=rnd)
                emit_flex("^", val_reg, ("r", t), ("r", val_reg), rnd=rnd)

            for i in range(nvec):
                cur_vec = i
                val = val_regs[i]
                k = k_regs[i]
                bit1 = bit2 = bit3 = None
                for r in range(rounds):
                    cur_rnd = r
                    depth = r % wrap_period
                    last = r == rounds - 1
                    do_update = not (last or depth == forest_height)
                    use_spec = (i in spec_vecs) and (r < 4)
                    did_xor = False
                    if depth == 0:
                        if r == 0 and i in d0_alu_vecs:
                            for j in range(VLEN):
                                emit_alu("^", (val, j), (val, j), (tree_low, 0), vec=i, rnd=r)
                            did_xor = True
                        else:
                            node = tree_consts[0]
                    elif depth == 1:
                        if i in d1_madd_vecs and r < 4:
                            node = new_temp()
                            emit_madd(node, k, tree_diff1, tree_consts[1], rnd=r)
                        elif use_spec:
                            v1 = new_temp(); v2 = new_temp()
                            emit_flex("^", v1, ("r", val), ("r", tree_consts[1]), rnd=r)
                            emit_flex("^", v2, ("r", val), ("r", tree_consts[2]), rnd=r)
                            emit_vselect(val, k, v2, v1, rnd=r)
                            did_xor = True
                        else:
                            node = new_temp()
                            emit_vselect(node, k, tree_consts[2], tree_consts[1], rnd=r)
                    elif depth == 2:
                        q1 = new_temp(); q2 = new_temp()
                        if i in early_madd_vecs and r < 4:
                            emit_madd(q1, k, tree_diff2[0], tree_consts[3], rnd=r)
                            emit_madd(q2, k, tree_diff2[1], tree_consts[4], rnd=r)
                        else:
                            emit_vselect(q1, k, tree_consts[5], tree_consts[3], rnd=r)
                            emit_vselect(q2, k, tree_consts[6], tree_consts[4], rnd=r)
                        if use_spec:
                            v1 = new_temp(); v2 = new_temp()
                            emit_flex("^", v1, ("r", val), ("r", q1), rnd=r)
                            emit_flex("^", v2, ("r", val), ("r", q2), rnd=r)
                            emit_vselect(val, bit1, v2, v1, rnd=r)
                            did_xor = True
                        else:
                            node = new_temp()
                            emit_vselect(node, bit1, q2, q1, rnd=r)
                    elif depth == 3:
                        pv = [new_temp() for _ in range(4)]
                        if i in early_madd_vecs and r < 4:
                            for oo in range(4):
                                emit_madd(pv[oo], k, tree_diff3[oo], tree_consts[7+oo], rnd=r)
                        else:
                            for oo in range(4):
                                emit_vselect(pv[oo], k, tree_consts[11+oo], tree_consts[7+oo], rnd=r)
                        qv = [new_temp() for _ in range(2)]
                        for bb in range(2):
                            emit_vselect(qv[bb], bit1, pv[2+bb], pv[bb], rnd=r)
                        if use_spec:
                            v1 = new_temp(); v2 = new_temp()
                            emit_flex("^", v1, ("r", val), ("r", qv[0]), rnd=r)
                            emit_flex("^", v2, ("r", val), ("r", qv[1]), rnd=r)
                            emit_vselect(val, bit2, v2, v1, rnd=r)
                            did_xor = True
                        else:
                            node = new_temp()
                            emit_vselect(node, bit2, qv[1], qv[0], rnd=r)
                    elif depth == 4:
                        if (i, r) in conv_set:
                            p = [new_temp() for _ in range(8)]
                            for idx in range(8):
                                emit_vselect(p[idx], k, tree4_consts[8+idx], tree4_consts[idx], rnd=r)
                            q = [new_temp() for _ in range(4)]
                            for idx in range(4):
                                emit_vselect(q[idx], bit1, p[4+idx], p[idx], rnd=r)
                            rr = [new_temp() for _ in range(2)]
                            for idx in range(2):
                                emit_vselect(rr[idx], bit2, q[2+idx], q[idx], rnd=r)
                            node = new_temp()
                            emit_vselect(node, bit3, rr[1], rr[0], rnd=r)
                            if do_update:
                                emit_addr4(k, k, bit1, bit2, bit3, r)
                        else:
                            emit_addr4(k, k, bit1, bit2, bit3, r)
                            node = new_temp()
                            for j in range(VLEN):
                                emit_load_scalar((node, j), (k, j), rnd=r)
                    else:
                        node = new_temp()
                        for j in range(VLEN):
                            emit_load_scalar((node, j), (k, j), rnd=r)
                    if not did_xor:
                        emit_flex("^", val, ("r", val), ("r", node), rnd=r)
                    emit_hash(val, r)
                    if last or depth == forest_height:
                        continue
                    if depth == 0:
                        emit_flex("&", k, ("r", val), ("c", 1), rnd=r)
                    elif depth == 1:
                        bit1 = new_temp()
                        emit_flex("&", bit1, ("r", val), ("c", 1), rnd=r)
                    elif depth == 2:
                        bit2 = new_temp()
                        emit_flex("&", bit2, ("r", val), ("c", 1), rnd=r)
                    elif depth == 3:
                        bit3 = new_temp()
                        emit_flex("&", bit3, ("r", val), ("c", 1), rnd=r)
                    else:
                        vb = new_temp()
                        nb = emit_flex("&", vb, ("r", val), ("c", 1), rnd=r)
                        step = new_temp()
                        ns = emit_tri(step, vb, rnd=r)
                        na = emit_madd(k, k, vec_const[2], step, rnd=r)
                        nb.tag = ns.tag = na.tag = "addr"

            # final stores
            cur_vec = -1; cur_rnd = -1
            for i in range(nvec):
                emit_vstore(val_addr_tokens[i], val_regs[i], vec=i, rnd=-1)

            # --- DAG build ---
            extra_dag_edges = []
            delay_marker = cfg.get("tree4_delay_marker")
            if delay_marker is not None and tree4_bcast_nodes:
                mv, mr = int(delay_marker[0]), int(delay_marker[1])
                cands = [nd for nd in nodes if nd.vec == mv and nd.rnd == mr]
                if cands:
                    src_node = max(cands, key=lambda nd: nd.id)
                    for bnd in tree4_bcast_nodes:
                        extra_dag_edges.append((src_node.id, bnd.id, 1))
            n_ops = len(nodes)
            preds = [{} for _ in range(n_ops)]
            last_writer = {}
            readers = {}
            def add_edge(u, v, lat):
                d = preds[v]
                old = d.get(u)
                if old is None or old < lat:
                    d[u] = lat
            for nd in nodes:
                oid = nd.id
                for w in nd.writes:
                    lw = last_writer.get(w)
                    if lw is not None:
                        add_edge(lw, oid, 1)
                    rs = readers.get(w)
                    if rs:
                        for r in rs:
                            add_edge(r, oid, 0)
                    last_writer[w] = oid
                    readers[w] = set()
                for w in nd.reads:
                    if w in nd.writes:
                        continue
                    lw = last_writer.get(w)
                    if lw is not None:
                        add_edge(lw, oid, 1)
                    rs = readers.get(w)
                    if rs is None:
                        readers[w] = {oid}
                    else:
                        rs.add(oid)
            for eu, ev, elat in extra_dag_edges:
                add_edge(eu, ev, elat)
            succs = [[] for _ in range(n_ops)]
            pred_count = [0] * n_ops
            for v in range(n_ops):
                d = preds[v]
                pred_count[v] = len(d)
                for u, lat in d.items():
                    succs[u].append((v, lat))
            del preds

            height = [0] * n_ops
            for u in range(n_ops - 1, -1, -1):
                h = 0
                for v, lat in succs[u]:
                    hv = lat + height[v]
                    if hv > h:
                        h = hv
                height[u] = h

            meta = dict(
                nvec=nvec, wrap_period=wrap_period, nodes=nodes, succs=succs,
                pred_count=pred_count, height=height, fresh_regs=fresh_regs,
                fresh_ids=fresh_ids, vec_const=vec_const, sa=sa, sp=sp,
                val_regs=val_regs, k_regs=k_regs, tree_consts=tree_consts,
                tree4_consts=tree4_consts, conv15=conv_set, conv4=set(),
                extra=extra, rounds=rounds, forest_height=forest_height,
            )
            return meta

        def flex_vslot(nd, meta):
            opn = nd.flex_opn
            a = nd.flex_a; b = nd.flex_b
            atok = a[1] if a[0] == "r" else meta["vec_const"][a[1]]
            btok = b[1] if b[0] == "r" else meta["vec_const"][b[1]]
            return (opn, nd.flex_dest, atok, btok)

        def flex_aslot(nd, meta, j):
            opn = nd.flex_opn
            a = nd.flex_a; b = nd.flex_b
            atok = (a[1], j) if a[0] == "r" else meta["sa"][a[1]]
            btok = (b[1], j) if b[0] == "r" else meta["sa"][b[1]]
            return (opn, (nd.flex_dest, j), atok, btok)

        def tri_slot_flow(nd):
            dest, bit, s1mP, vc1, vc2 = nd.p6
            return ("vselect", dest, bit, vc2, vc1)
        def tri_slot_valu(nd):
            dest, bit, s1mP, vc1, vc2 = nd.p6
            return ("+", dest, bit, vc1)
        def tri_aslot(nd, j):
            dest, bit, s1mP, vc1, vc2 = nd.p6
            return ("+", (dest, j), (bit, j), s1mP)
        def dual_slot_flow(nd):
            dest, cond, vcb4, vcb4p8, vc8 = nd.p6
            return ("vselect", dest, cond, vcb4p8, vcb4)
        def dual_slot_valu(nd):
            dest, cond, vcb4, vcb4p8, vc8 = nd.p6
            return ("multiply_add", dest, cond, vc8, vcb4)

        ENGINES = ("alu", "valu", "load", "store", "flow")
        LIMITS = {"alu": 12, "valu": 6, "load": 2, "store": 2, "flow": 1}

        def make_score(meta, alpha=32.0, decay=0.98, setup_bonus=0.0, extra=None):
            nodes = meta["nodes"]
            if extra is None:
                extra = meta.get("extra")
            n_ops = len(nodes)
            nvec = meta["nvec"]
            rounds = max(1, max(nd.rnd for nd in nodes if nd.rnd is not None and nd.rnd >= 0) + 1) if any(nd.rnd is not None and nd.rnd >= 0 for nd in nodes) else 1
            score = [0.0] * n_ops
            height = meta["height"]
            denom = max(1, rounds - 1)
            for u in range(n_ops):
                nd = nodes[u]
                s = float(height[u])
                v = nd.vec
                if v >= 0 and nd.rnd is not None and nd.rnd >= 0:
                    fac = 1.0 - decay * nd.rnd / denom
                    if fac < 0.0:
                        fac = 0.0
                    s += alpha * (nvec - 1 - v) * fac
                elif v < 0:
                    s += setup_bonus
                if extra is not None:
                    if isinstance(extra, dict):
                        s += extra.get(u, 0.0)
                    else:
                        s += extra[u]
                score[u] = s
            return score

        def run_schedule(meta, score, cfg=None):
            if cfg is None:
                cfg = {}
            nodes = meta["nodes"]
            succs = meta["succs"]
            pred_count_base = meta["pred_count"]
            fresh_ids = meta["fresh_ids"]
            n_ops = len(nodes)
            rem = list(pred_count_base)
            est = [0] * n_ops
            start_cycle = [-1] * n_ops
            end_cycle = [-1] * n_ops
            done_count = 0
            Rv = sum(1 for nd in nodes if nd.kind == "fixed" and nd.engine == "valu")
            Ra = sum(1 for nd in nodes if nd.kind == "fixed" and nd.engine == "alu")
            Rf = sum(1 for nd in nodes if nd.kind == "flex")
            Rt = sum(1 for nd in nodes if nd.kind == "tri")
            Rd = sum(1 for nd in nodes if nd.kind == "dual")
            Rm = sum(1 for nd in nodes if nd.kind == "fixed" and nd.engine == "flow")
            credit = 1.0
            flex_bias_base = cfg.get("flex_bias", 0.5)
            tail_fb_t = cfg.get("tail_fb_t", 985)
            tail_fb = cfg.get("tail_fb", flex_bias_base)
            flow_policy = cfg.get("flow_policy", "dynbudget_score")
            budget_bias = cfg.get("budget_bias", 50.0)
            mand_after_t = cfg.get("mand_after_t", 99999)
            max_opt_flow = cfg.get("max_opt_flow", 99999)
            hard_cap_opt = cfg.get("hard_cap_opt", False)
            opt_used = 0
            nosplit_vecs = set(cfg.get("nosplit_vecs", ()))
            nosplit_rnd_max = int(cfg.get("nosplit_rnd_max", 4))

            fwmin = {}
            fwmax = {}
            frmax = {}
            def lifetime_write(nd, cyc):
                for rid, j in nd.writes:
                    if rid in fresh_ids:
                        old = fwmin.get(rid)
                        if old is None:
                            fwmin[rid] = cyc
                            fwmax[rid] = cyc
                        else:
                            if cyc < old: fwmin[rid] = cyc
                            if cyc > fwmax[rid]: fwmax[rid] = cyc
            def lifetime_read(nd, cyc):
                for rid, j in nd.reads:
                    if rid in fresh_ids:
                        old = frmax.get(rid)
                        if old is None or cyc > old:
                            frmax[rid] = cyc

            heaps = {e: [] for e in ENGINES}
            h_flex = []
            h_tri = []
            h_dual = []
            future = defaultdict(list)

            def push_ready(u):
                nd = nodes[u]
                item = (-score[u], u)
                if nd.kind == "flex":
                    heapq.heappush(h_flex, item)
                elif nd.kind == "tri":
                    heapq.heappush(h_tri, item)
                elif nd.kind == "dual":
                    heapq.heappush(h_dual, item)
                else:
                    heapq.heappush(heaps[nd.engine], item)

            t_cur = 0
            def release(u, end_c):
                for v, lat in succs[u]:
                    cand = end_c + lat
                    if cand > est[v]:
                        est[v] = cand
                    rem[v] -= 1
                    if rem[v] == 0:
                        if est[v] <= t_cur:
                            push_ready(v)
                        else:
                            future[est[v]].append(v)

            for u in range(n_ops):
                if rem[u] == 0:
                    push_ready(u)

            bundles = []
            spill_u = None
            spill_left = 0
            t = 0
            while done_count < n_ops:
                t_cur = t
                due = future.pop(t, None)
                if due:
                    for u in due:
                        push_ready(u)
                bundle = {e: [] for e in ENGINES}
                be = {e: 0 for e in ENGINES}
                flex_bias = tail_fb if t >= tail_fb_t else flex_bias_base
                prog = True
                while prog:
                    prog = False
                    while be["flow"] < 1:
                        hf = heaps["flow"]
                        if not hf and not h_tri and not h_dual:
                            break
                        mand = hf[0] if hf else None
                        opt = None
                        opt_kind = None
                        if h_tri and (opt is None or h_tri[0] < opt):
                            opt = h_tri[0]; opt_kind = "tri"
                        if h_dual and (opt is None or h_dual[0] < opt):
                            opt = h_dual[0]; opt_kind = "dual"
                        if mand is not None and opt is None:
                            cm = True
                        elif mand is None:
                            if hard_cap_opt and opt_used >= max_opt_flow:
                                break
                            cm = False
                        elif t >= mand_after_t or opt_used >= max_opt_flow:
                            cm = True
                        elif flow_policy == "mand_first":
                            cm = True
                        elif flow_policy == "dynbudget_score":
                            Wc = Rv + (Ra + spill_left) / 8.0 + Rf + Rt + Rd
                            ystar = (Wc - 7.5 * Rm - budget_bias) / 8.5
                            cm = True if ystar <= 0.0 else (-mand[0] >= -opt[0])
                        else:
                            cm = (-mand[0] >= -opt[0])
                        if cm:
                            _, u = heapq.heappop(hf)
                            nd = nodes[u]
                            bundle["flow"].append(nd.slot)
                            be["flow"] += 1
                            start_cycle[u] = t; end_cycle[u] = t
                            lifetime_write(nd, t); lifetime_read(nd, t)
                            done_count += 1; Rm -= 1
                            release(u, t)
                            prog = True
                        else:
                            h = h_tri if opt_kind == "tri" else h_dual
                            _, u = heapq.heappop(h)
                            nd = nodes[u]
                            slot = tri_slot_flow(nd) if opt_kind == "tri" else dual_slot_flow(nd)
                            if opt_kind == "tri":
                                Rt -= 1
                            else:
                                Rd -= 1
                            bundle["flow"].append(slot)
                            be["flow"] += 1
                            start_cycle[u] = t; end_cycle[u] = t
                            lifetime_write(nd, t); lifetime_read(nd, t)
                            done_count += 1; opt_used += 1
                            release(u, t)
                            prog = True
                    h = heaps["load"]
                    while be["load"] < 2 and h:
                        _, u = heapq.heappop(h)
                        nd = nodes[u]
                        bundle["load"].append(nd.slot)
                        be["load"] += 1
                        start_cycle[u] = t; end_cycle[u] = t
                        lifetime_write(nd, t); lifetime_read(nd, t)
                        done_count += 1
                        release(u, t)
                        prog = True
                    h = heaps["store"]
                    while be["store"] < 2 and h:
                        _, u = heapq.heappop(h)
                        nd = nodes[u]
                        bundle["store"].append(nd.slot)
                        be["store"] += 1
                        start_cycle[u] = t; end_cycle[u] = t
                        lifetime_write(nd, t); lifetime_read(nd, t)
                        done_count += 1
                        release(u, t)
                        prog = True
                    if spill_u is not None and be["alu"] < 12:
                        avail = 12 - be["alu"]
                        place = min(spill_left, avail)
                        nd = nodes[spill_u]
                        j0 = 8 - spill_left
                        for j in range(j0, j0 + place):
                            bundle["alu"].append(flex_aslot(nd, meta, j) if nd.kind == "flex" else tri_aslot(nd, j))
                            be["alu"] += 1
                        spill_left -= place
                        if place > 0:
                            prog = True
                        if spill_left == 0:
                            u = spill_u; spill_u = None
                            end_cycle[u] = t
                            lifetime_write(nd, t); lifetime_read(nd, t)
                            done_count += 1
                            release(u, t)
                    if nosplit_vecs and t < 75 and h_flex and (be["alu"] > 4 or spill_u is not None):
                        while be["valu"] < 6 and h_flex:
                            u_top = h_flex[0][1]
                            nd_top = nodes[u_top]
                            if nd_top.vec in nosplit_vecs and nd_top.rnd is not None and nd_top.rnd <= nosplit_rnd_max:
                                heapq.heappop(h_flex)
                                slot = flex_vslot(nd_top, meta); Rf -= 1
                                bundle["valu"].append(slot); be["valu"] += 1
                                start_cycle[u_top] = t; end_cycle[u_top] = t
                                lifetime_write(nd_top, t); lifetime_read(nd_top, t)
                                done_count += 1
                                release(u_top, t)
                                prog = True
                            else:
                                break
                    hv = heaps["valu"]
                    while be["valu"] < 6 and hv:
                        _, u = heapq.heappop(hv)
                        nd = nodes[u]
                        bundle["valu"].append(nd.slot)
                        be["valu"] += 1
                        start_cycle[u] = t; end_cycle[u] = t
                        lifetime_write(nd, t); lifetime_read(nd, t)
                        done_count += 1; Rv -= 1
                        release(u, t)
                        prog = True
                    ha = heaps["alu"]
                    while be["alu"] < 12 and ha:
                        _, u = heapq.heappop(ha)
                        nd = nodes[u]
                        bundle["alu"].append(nd.slot)
                        be["alu"] += 1
                        start_cycle[u] = t; end_cycle[u] = t
                        lifetime_write(nd, t); lifetime_read(nd, t)
                        done_count += 1; Ra -= 1
                        release(u, t)
                        prog = True

                    def sched_v(u):
                        nonlocal done_count, Rf, Rt, Rd
                        nd = nodes[u]
                        if nd.kind == "flex":
                            slot = flex_vslot(nd, meta); Rf -= 1
                        elif nd.kind == "tri":
                            slot = tri_slot_valu(nd); Rt -= 1
                        else:
                            slot = dual_slot_valu(nd); Rd -= 1
                        bundle["valu"].append(slot); be["valu"] += 1
                        start_cycle[u] = t; end_cycle[u] = t
                        lifetime_write(nd, t); lifetime_read(nd, t)
                        done_count += 1
                        release(u, t)

                    def sched_a(u):
                        nonlocal done_count, Rf, Rt, spill_u, spill_left
                        nd = nodes[u]
                        if nd.kind == "flex":
                            Rf -= 1
                        else:
                            Rt -= 1
                        avail = 12 - be["alu"]
                        place = min(8, avail)
                        for jj in range(place):
                            bundle["alu"].append(flex_aslot(nd, meta, jj) if nd.kind == "flex" else tri_aslot(nd, jj))
                            be["alu"] += 1
                        start_cycle[u] = t
                        lifetime_write(nd, t); lifetime_read(nd, t)
                        if place < 8:
                            spill_u = u; spill_left = 8 - place
                        else:
                            end_cycle[u] = t
                            done_count += 1
                            release(u, t)

                    def best_valuable():
                        best = None
                        for h in (h_flex, h_tri, h_dual):
                            if h and (best is None or h[0] < best):
                                best = h[0]
                        return best

                    def pop_aluable(avoid_split):
                        if not avoid_split:
                            best = None
                            for h in (h_flex, h_tri):
                                if h and (best is None or h[0] < best):
                                    best = h[0]
                            if best is None:
                                return None
                            u = best[1]; nd = nodes[u]
                            heapq.heappop(h_flex if nd.kind == "flex" else h_tri)
                            return u
                        best_item = None; best_h = None; best_idx = -1
                        for h in (h_flex, h_tri):
                            for idx, item in enumerate(h):
                                u = item[1]; nd = nodes[u]
                                if nd.vec in nosplit_vecs and nd.rnd is not None and nd.rnd <= nosplit_rnd_max:
                                    continue
                                if best_item is None or item < best_item:
                                    best_item = item; best_h = h; best_idx = idx
                        if best_item is None:
                            best = None
                            for h in (h_flex, h_tri):
                                if h and (best is None or h[0] < best):
                                    best = h[0]
                            if best is None:
                                return None
                            u = best[1]; nd = nodes[u]
                            heapq.heappop(h_flex if nd.kind == "flex" else h_tri)
                            return u
                        u = best_item[1]
                        best_h[best_idx] = best_h[-1]; best_h.pop(); heapq.heapify(best_h)
                        return u

                    while True:
                        can_v = be["valu"] < 6
                        can_a = be["alu"] < 12 and spill_u is None
                        if (not can_v and not can_a) or (not h_flex and not h_tri and not h_dual):
                            break
                        R_at = Rf + Rt
                        Rv_tot = Rv + Rd
                        Ra_eff = Ra + spill_left
                        if R_at > 0:
                            x_need = max(0.0, min(float(R_at), (Ra_eff + 8 * R_at - 2 * Rv_tot) / 10.0 + flex_bias))
                            p_v = x_need / R_at
                        else:
                            p_v = 1.0
                        credit += p_v
                        want_v = credit >= 1.0
                        avoid_split = bool(nosplit_vecs) and (12 - be["alu"]) < 8
                        if want_v:
                            if can_v:
                                u = best_valuable()[1]; nd = nodes[u]
                                heapq.heappop(h_flex if nd.kind == "flex" else (h_tri if nd.kind == "tri" else h_dual))
                                sched_v(u); credit -= 1.0
                            elif can_a:
                                u = pop_aluable(avoid_split)
                                if u is None:
                                    break
                                sched_a(u)
                            else:
                                break
                        else:
                            if can_a:
                                u = pop_aluable(avoid_split)
                                if u is not None:
                                    sched_a(u)
                                elif can_v:
                                    u = best_valuable()[1]; nd = nodes[u]
                                    heapq.heappop(h_flex if nd.kind == "flex" else (h_tri if nd.kind == "tri" else h_dual))
                                    sched_v(u); credit -= 1.0
                                else:
                                    break
                            elif can_v:
                                u = best_valuable()[1]; nd = nodes[u]
                                heapq.heappop(h_flex if nd.kind == "flex" else (h_tri if nd.kind == "tri" else h_dual))
                                sched_v(u); credit -= 1.0
                            else:
                                break
                        prog = True
                if any(bundle[e] for e in ENGINES):
                    bundles.append(bundle)
                t += 1
                if t > 50000:
                    raise RuntimeError("schedule runaway")

            # colorize fresh regs
            items = []
            for rid in fresh_ids:
                a = fwmin.get(rid)
                if a is None:
                    continue
                b = max(fwmax[rid] + 1, frmax.get(rid, -1))
                items.append((a, b, rid))
            items.sort()
            active = []
            free = []
            reg_block = {}
            K = 0
            for a, b, rid in items:
                while active and active[0][0] <= a:
                    _, c = heapq.heappop(active)
                    heapq.heappush(free, c)
                if free:
                    c = heapq.heappop(free)
                else:
                    c = K; K += 1
                reg_block[rid] = c
                heapq.heappush(active, (b, c))

            return dict(bundles=bundles, start=start_cycle, end=end_cycle,
                        K=K, reg_block=reg_block, n_cycles=len(bundles))

        def resolve(tok):
            if isinstance(tok, int):
                return tok
            if isinstance(tok, Reg):
                return tok.addr
            reg, j = tok
            return reg.addr + j

        def rewrite_slot(slot):
            name = slot[0]
            if name == "const":
                return ("const", slot[1], slot[2])
            if name == "add_imm":
                return ("add_imm", resolve(slot[1]), resolve(slot[2]), slot[3])
            out = [name]
            for x in slot[1:]:
                out.append(resolve(x))
            return tuple(out)

        def materialize(kb, meta, sched):
            base = meta["sp"]
            max_blocks = (SCRATCH_SIZE - base) // VLEN
            if sched["K"] > max_blocks:
                return False, None
            block_addrs = [base + b * VLEN for b in range(sched["K"])]
            for rid, r in meta["fresh_ids"].items():
                b = sched["reg_block"].get(rid)
                if b is not None:
                    r.addr = block_addrs[b]
                else:
                    r.addr = 0
            program = []
            for bundle in sched["bundles"]:
                instr = {}
                for e in ENGINES:
                    if bundle[e]:
                        instr[e] = [rewrite_slot(sl) for sl in bundle[e]]
                if instr:
                    program.append(instr)
            kb.instrs.extend(program)
            kb.scratch_ptr = base + sched["K"] * VLEN
            kb.scratch = {}
            kb.scratch_debug = {}
            kb.const_map = {}
            return True, len(program)

        nvec = batch_size // VLEN
        is_hot = (forest_height == 10 and rounds == 16 and nvec == 32)
        if is_hot:
            base_cfg = {
                "K15": 15,
                "conv_last_vectors": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 22, 31],
                "spec_vecs": (0,),
                "early_madd_vecs": (1, 2, 3),
                "d1_madd_vecs": (1, 2, 3),
                "d0_alu_vecs": (0, 1, 2, 3),
                "fast_setup": True,
                "flow_val_addrs": 12,
                "hc_mem": False,
                "flow_policy": "dynbudget_score",
                "budget_bias": 54.5,
                "flex_bias": 0.5,
                "tail_fb": -0.5,
                "tail_fb_t": 985,
                "nosplit_vecs": (0, 1, 2, 3),
                "nosplit_rnd_max": 4,
                "tree4_delay_marker": (0, 11),
            }
            hot_cfg = dict(base_cfg)
            hot_cfg.update({
                "budget_bias": 88.17530619713807,
                "flex_bias": 0.9387728437697652,
                "tail_fb": -0.050983355348453996,
                "tail_fb_t": 980,
                "max_opt_flow": 99999,
            })
            P0 = [
                128.0, 120.0, 112.0, 104.0, 96.0, 97.23721677623215, 80.0, 72.0,
                37.70497267971707, 56.0, 48.0, 36.560583785133154, 39.82979932526468,
                23.8958444167015, 16.0, 18.37111502352365, 0.0, -8.0, -16.0, -24.0,
                -32.0, -40.0, -63.85265062793699, -56.0, -64.0, -72.0, -80.0, -88.0,
                -96.0, -104.0, -112.0, -120.0,
            ]
            Q0 = [
                -46.82829251950054, 32.36724674506668, -14.117153827308003,
                -12.59184608024868, -31.781598234409188, 62.33896440866159,
                35.28113530997745, 58.712302597843276, -9.84523229820088,
                -15.68524531852202, 51.19339590031738, 26.259167124854507,
                -11.941957581137483, -22.882060249211726, -55.87062440226059,
                -47.241503003949624,
            ]
            d_vr = {
                (22, 12): -7000.0, (22, 13): -6000.0, (22, 14): -6000.0, (22, 15): -6000.0,
                (15, 11): 1000.0, (23, 6): -15000.0, (4, 13): -4000.0, (4, 14): -4000.0,
                (4, 15): -4000.0, (2, 2): -12000.0, (6, 3): 8000.0, (22, 8): -4000.0,
                (22, 9): -4000.0, (22, 10): 11000.0, (22, 11): -4000.0, (13, 5): -1000.0,
                (0, 2): 2000.0, (22, 1): -8000.0, (25, 12): -200.0, (1, 4): -200.0,
                (14, 4): -4000.0, (14, 5): -4000.0, (14, 6): -4000.0, (14, 7): -4000.0,
                (14, 8): -4000.0, (14, 9): -3500.0, (14, 10): -4000.0, (14, 11): -4000.0,
                (14, 12): -4000.0, (14, 13): -4000.0, (14, 14): -4000.0, (14, 15): -4000.0,
                (31, 13): 4000.0, (20, 13): -14000.0, (16, 10): -4000.0, (16, 11): -4000.0,
                (16, 12): -200.0, (16, 13): -4000.0, (16, 14): -4000.0, (16, 15): -4000.0,
                (4, 8): 1000.0, (15, 12): -4000.0, (8, 15): 500.0, (24, 13): 4000.0,
                (26, 0): -2000.0, (19, 3): 500.0, (19, 5): -1000.0, (17, 4): 4000.0,
                (23, 12): -9000.0, (23, 13): -9000.0, (23, 14): -9000.0, (23, 15): -9000.0,
                (20, 8): -2000.0, (20, 9): -2000.0, (20, 10): -2000.0, (20, 11): -3000.0,
                (20, 12): -15000.0, (20, 14): -15000.0, (20, 15): -15000.0, (28, 10): -2000.0,
                (23, 11): -1000.0, (3, 0): 4000.0, (0, 7): -3000.0, (26, 10): 200.0,
                (2, 4): 2000.0, (5, 0): 4000.0, (5, 4): 8000.0, (18, 6): -8000.0,
                (18, 7): -8000.0, (18, 8): -8000.0, (18, 9): -8000.0, (18, 10): -8000.0,
                (18, 11): -8000.0, (18, 12): -8000.0, (18, 13): -8000.0, (18, 14): -8000.0,
                (18, 15): -8000.0, (25, 13): -8000.0, (25, 14): -8000.0, (25, 15): -200.0,
                (31, 8): 2000.0, (31, 9): 2000.0, (31, 10): -200.0, (31, 11): 2000.0,
                (31, 12): 2000.0, (31, 14): 2000.0, (31, 15): 2000.0, (23, 0): -6000.0,
                (29, 15): -500.0, (27, 12): -500.0, (23, 10): 4000.0, (8, 4): -12000.0,
            }
            d_fl = {
                (5, 13): 3000.0, (20, 12): 3000.0, (23, 12): 1000.0, (6, 3): -6000.0,
                (27, 14): 2000.0, (22, 2): 1000.0, (29, 12): 10000.0, (6, 2): -2000.0,
                (21, 14): 1000.0, (28, 14): -10000.0, (25, 14): 2000.0,
            }
            d_ld = {
                (15, 5): 6000.0, (17, 4): -6000.0, (24, 10): -1000.0,
            }
            meta = build_generated(forest_height, n_nodes, batch_size, rounds, base_cfg)
            nodes = meta["nodes"]
            nn = len(nodes)
            height = meta["height"]
            extra = meta["extra"]
            maxb = (SCRATCH_SIZE - meta["sp"]) // VLEN
            score = [
                float(height[u]) + extra.get(u, 0.0) + (
                    P0[nd.vec] + (Q0[nd.rnd] if nd.rnd is not None and nd.rnd >= 0 else 0.0)
                    if nd.vec >= 0 else 0.0
                )
                for u, nd in enumerate(nodes)
            ]
            rev_succs = [[] for _ in range(nn)]
            for u, lst in enumerate(meta["succs"]):
                for v, lat in lst:
                    rev_succs[v].append((u, lat))
            meta_rev = dict(meta)
            meta_rev["succs"] = rev_succs
            meta_rev["pred_count"] = [len(meta["succs"][u]) for u in range(nn)]
            jcfg = dict(base_cfg)
            jcfg["nosplit_vecs"] = ()
            jcfg["mand_after_t"] = 99999
            jcfg["max_opt_flow"] = 99999
            jcfg["hard_cap_opt"] = False
            sc = run_schedule(meta, score, base_cfg)
            best_sc = sc if sc["K"] <= maxb else None
            base_fs = list(score)
            cur = sc
            for _ in range(10):
                rscore = [cur["end"][u] * 1000.0 + score[u] * 1e-3 for u in range(nn)]
                sr = run_schedule(meta_rev, rscore, jcfg)
                Lr = sr["n_cycles"]
                fscore = [-(Lr - 1 - sr["end"][u]) * 1000.0 + score[u] * 1e-3 for u in range(nn)]
                sf = run_schedule(meta, fscore, base_cfg)
                if sf["K"] <= maxb and (best_sc is None or sf["n_cycles"] < best_sc["n_cycles"]):
                    best_sc = sf
                    base_fs = list(fscore)
                cur = sf
            fs = list(base_fs)
            for u, nd in enumerate(nodes):
                if nd.vec >= 0 and nd.rnd is not None and nd.rnd >= 0:
                    key = (nd.vec, nd.rnd)
                    dv = d_vr.get(key, 0.0)
                    if dv:
                        fs[u] += dv
                    if nd.kind == "fixed" and nd.engine == "flow":
                        df = d_fl.get(key, 0.0)
                        if df:
                            fs[u] += df
                    elif nd.kind == "fixed" and nd.engine == "load":
                        dl = d_ld.get(key, 0.0)
                        if dl:
                            fs[u] += dl
            sched = run_schedule(meta, fs, hot_cfg)
        else:
            cfg = {
                "K15": min(9, nvec),
                "flow_policy": "mand_first",
                "flex_bias": 0.0,
            }
            meta = build_generated(forest_height, n_nodes, batch_size, rounds, cfg)
            score = make_score(meta, alpha=10.0, decay=0.0)
            sched = run_schedule(meta, score, cfg)
        ok, _ = materialize(self, meta, sched)
        if ok:
            return
        raise RuntimeError("Unable to fit kernel within scratch space")

BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
