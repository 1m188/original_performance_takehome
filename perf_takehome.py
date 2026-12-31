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

        C0 = 0x7ED55D16
        C1 = 0xC761C23C
        C2 = 0x165667B1
        C3 = 0xD3A2646C
        C4 = 0xFD7046C5
        C5 = 0xB55A4F09
        C23 = (C2 + C3) % (2**32)
        C2_512 = (C2 * 512) % (2**32)
        M3 = (-512 * C3) % (2**32)

        ENGINES = ("alu", "valu", "load", "store", "flow")

        class Reg:
            __slots__ = ("id", "addr")
            def __init__(self, rid, addr=None):
                self.id = rid
                self.addr = addr

        class Node:
            __slots__ = (
                "id", "kind", "engine", "slot", "reads", "writes", "vec", "rnd",
                "flex_opn", "flex_dest", "flex_a", "flex_b", "p6", "tag",
            )
            def __init__(self):
                self.p6 = None
                self.tag = None

        def build_generated(forest_height, n_nodes, batch_size, rounds, cfg):
            use_par23 = bool(cfg.get("par23", True))
            if use_par23:
                HASH_SCALAR_VALS = [4097, C0, C1, 19, 33, C23, 16896, C2_512, 9, C4, C5, 16]
                BIG_HASH_VALS = [C0, C1, C23, C2_512, C4, C5]
            else:
                HASH_SCALAR_VALS = [4097, C0, C1, 19, 33, C23, 512, M3, 9, C4, C5, 16]
                BIG_HASH_VALS = [C0, C1, C23, M3, C4, C5]
            assert batch_size % VLEN == 0
            nvec = batch_size // VLEN
            wrap_period = forest_height + 1

            depth4_rounds = (
                [r for r in range(rounds) if (r % wrap_period) == 4]
                if forest_height >= 4
                else []
            )

            conv_set = set()
            if (
                cfg.get("conv_last_vectors") is not None
                and depth4_rounds
                and (rounds - 1) in depth4_rounds
            ):
                r_last4 = rounds - 1
                for v in cfg["conv_last_vectors"]:
                    conv_set.add((int(v), r_last4))
            elif depth4_rounds and (rounds - 1) in depth4_rounds:
                K15 = int(cfg.get("K15", 0))
                r_last4 = rounds - 1
                for v in range(min(K15, nvec)):
                    conv_set.add((v, r_last4))
            if cfg.get("conv_r4_vectors") is not None and 4 in depth4_rounds:
                for v in cfg["conv_r4_vectors"]:
                    conv_set.add((int(v), 4))
            conv_set = {(v, r) for (v, r) in conv_set if r in depth4_rounds}

            # fold_mem_depth: 0 (off), or 4, 5, 6, 7 (in-place C5-XOR of tree depths 4..fold_mem_depth in mem)
            fold_mem_depth = int(cfg.get("fold_mem_depth", 0))
            if fold_mem_depth > forest_height:
                fold_mem_depth = forest_height
            if fold_mem_depth < 4:
                fold_mem_depth = 0

            need_d4_node = bool(depth4_rounds)
            need_runtime_consts = need_d4_node
            need_tree4 = bool(conv_set) or (fold_mem_depth >= 4)
            spec_vecs = set(cfg.get("spec_vecs", (0,)))
            spec_s0_vecs = set(cfg.get("spec_s0_vecs", ()))
            spec_tail_vecs = set(cfg.get("spec_tail_vecs", ()))
            early_madd_vecs = set(cfg.get("early_madd_vecs", ()))
            d1_madd_vecs = set(cfg.get("d1_madd_vecs", ()))
            dual_leaf_d1 = bool(cfg.get("dual_leaf_d1", True))
            dual_leaf_d2 = bool(cfg.get("dual_leaf_d2", True))
            dual_leaf_d3 = bool(cfg.get("dual_leaf_d3", True))
            dual_leaf_d4 = bool(cfg.get("dual_leaf_d4", True))
            flow_val_addrs = int(cfg.get("flow_val_addrs", 0))
            d0_alu_all = bool(cfg.get("d0_alu_all", False))
            d0_alu_vecs = set(range(nvec)) if d0_alu_all else set(cfg.get("d0_alu_vecs", (0, 1, 2, 3)))
            alu_only_c5 = bool(cfg.get("alu_only_c5", False))
            dyn_vk = bool(cfg.get("dyn_vk", False))
            valu_init_consts = bool(cfg.get("valu_init_consts", False))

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

            if dyn_vk:
                val_regs = [new_temp() for _ in range(nvec)]
                k_regs_p1 = [new_temp() for _ in range(nvec)]
                k_regs_p2 = [new_temp() for _ in range(nvec)]
            else:
                val_regs = [new_reg(alloc(VLEN)) for _ in range(nvec)]
                k_regs_p1 = [new_reg(alloc(VLEN)) for _ in range(nvec)]
                k_regs_p2 = k_regs_p1

            raw_vals = list(HASH_SCALAR_VALS) + [1, 2, 4, 6, 8, 15, -2, -4, -8, -16]
            scalar_vals = []
            for v in raw_vals:
                if v not in scalar_vals:
                    scalar_vals.append(v)
            sa = {v: alloc(1) for v in scalar_vals}
            s_zero = alloc(1)
            p_forest = alloc(1)
            p_values = alloc(1)
            p_tmp = alloc(1)
            s_tmp = alloc(1)
            if need_runtime_consts:
                s_1mP = alloc(1)
                s_2mP = alloc(1)
                p_base4 = alloc(1)
                p_base4_p8 = alloc(1)
                p_addr4_hi = alloc(1)
                p_addr4_lo = alloc(1)
                p_addr5_hi = s_tmp

            required_vec_vals = [
                v for v in HASH_SCALAR_VALS if not (alu_only_c5 and v == C5)
            ] + [1, 2]
            if need_runtime_consts:
                required_vec_vals += [-2, -4, -8]
            vec_vals_unique = []
            for v in required_vec_vals:
                if v not in vec_vals_unique:
                    vec_vals_unique.append(v)
            vec_const = {}
            for v in vec_vals_unique:
                vec_const[v] = new_reg(alloc(VLEN))
            if need_runtime_consts:
                vc_1mP = new_temp()
                vc_2mP = new_temp()
                vc_addr4_hi = new_temp()
                vc_addr4_lo = new_temp()
                need_r4_inv = any(r == 4 for (_, r) in conv_set)
                vc_addr5_hi = new_temp() if need_r4_inv else None
            else:
                vc_1mP = vc_2mP = vc_addr4_hi = vc_addr4_lo = None
                need_r4_inv = False
                vc_addr5_hi = None

            mux_depth_max = min(3, forest_height)
            n_tree_consts = (1 << (mux_depth_max + 1)) - 1
            tree_consts = [new_temp() for _ in range(n_tree_consts)]
            tree0_c5 = new_temp()
            need_d1_diff = (mux_depth_max >= 1) and (dual_leaf_d1 or bool(d1_madd_vecs))
            need_d2_diff = (mux_depth_max >= 2) and (dual_leaf_d2 or bool(early_madd_vecs))
            need_d3_diff = (mux_depth_max >= 3) and (dual_leaf_d3 or bool(early_madd_vecs))
            tree_diff1 = new_temp() if need_d1_diff else None
            tree_diff2 = [new_temp() for _ in range(2)] if need_d2_diff else None
            tree_diff3 = [new_temp() for _ in range(4)] if need_d3_diff else None
            tree4_consts = None
            tree_diff4 = None
            k_dual_d4 = int(cfg.get("k_dual_d4", 8 if dual_leaf_d4 else 0))
            if bool(conv_set):
                tree4_consts = [new_temp() for _ in range(16)]
                if dual_leaf_d4 and k_dual_d4 > 0:
                    tree_diff4 = [new_temp() for _ in range(k_dual_d4)]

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

            def add_node(
                kind, engine=None, slot=None, reads=(), writes=(), vec=None, rnd=None,
                flex_opn=None, flex_dest=None, flex_a=None, flex_b=None,
            ):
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
                return add_node(
                    "fixed", "alu", (opn, dest_tok, a_tok, b_tok),
                    word_keys(a_tok) + word_keys(b_tok), word_keys(dest_tok), vec, rnd,
                )

            def emit_add_imm(dest_tok, a_tok, imm, vec=-1, rnd=-1):
                return add_node(
                    "fixed", "flow", ("add_imm", dest_tok, a_tok, imm),
                    word_keys(a_tok), word_keys(dest_tok), vec, rnd,
                )

            def emit_madd(dest_reg, a_reg, b_reg, c_reg, vec=None, rnd=None):
                return add_node(
                    "fixed", "valu", ("multiply_add", dest_reg, a_reg, b_reg, c_reg),
                    vreg_keys(a_reg) + vreg_keys(b_reg) + vreg_keys(c_reg),
                    vreg_keys(dest_reg), vec, rnd,
                )

            def emit_vselect(dest_reg, cond_reg, a_reg, b_reg, vec=None, rnd=None):
                return add_node(
                    "fixed", "flow", ("vselect", dest_reg, cond_reg, a_reg, b_reg),
                    vreg_keys(cond_reg) + vreg_keys(a_reg) + vreg_keys(b_reg),
                    vreg_keys(dest_reg), vec, rnd,
                )

            def emit_vload(dest_reg, addr_tok, vec=-1, rnd=-1):
                return add_node(
                    "fixed", "load", ("vload", dest_reg, addr_tok),
                    word_keys(addr_tok), vreg_keys(dest_reg), vec, rnd,
                )

            def emit_vstore(addr_tok, src_reg, vec=None, rnd=None):
                return add_node(
                    "fixed", "store", ("vstore", addr_tok, src_reg),
                    word_keys(addr_tok) + vreg_keys(src_reg), [], vec, rnd,
                )

            def emit_load_scalar(dest_tok, addr_tok, vec=None, rnd=None):
                return add_node(
                    "fixed", "load", ("load", dest_tok, addr_tok),
                    word_keys(addr_tok), word_keys(dest_tok), vec, rnd,
                )

            def emit_load_const(dest_addr, val):
                return add_node(
                    "fixed", "load", ("const", dest_addr, val),
                    [], [("s", dest_addr)], vec=-1, rnd=-1,
                )

            def emit_vbroadcast(dest_reg, src_tok, vec=-1, rnd=-1):
                return add_node(
                    "fixed", "valu", ("vbroadcast", dest_reg, src_tok),
                    word_keys(src_tok), vreg_keys(dest_reg), vec, rnd,
                )

            def operand_keys(spec):
                if spec[0] == "r":
                    return vreg_keys(spec[1])
                v = spec[1]
                return [("s", sa[v])] + vreg_keys(vec_const[v])

            def emit_flex(opn, dest_reg, a_spec, b_spec, vec=None, rnd=None):
                reads = operand_keys(a_spec) + operand_keys(b_spec)
                return add_node(
                    "flex", reads=reads, writes=vreg_keys(dest_reg), vec=vec, rnd=rnd,
                    flex_opn=opn, flex_dest=dest_reg, flex_a=a_spec, flex_b=b_spec,
                )

            def emit_tri(dest_reg, bit_reg, inverted=False, vec=None, rnd=None):
                if not inverted:
                    reads = vreg_keys(bit_reg) + vreg_keys(vc_1mP) + vreg_keys(vc_2mP) + [("s", s_1mP)]
                    nd = add_node("tri", reads=reads, writes=vreg_keys(dest_reg), vec=vec, rnd=rnd)
                    nd.p6 = (dest_reg, bit_reg, s_1mP, vc_1mP, vc_2mP, False)
                else:
                    reads = vreg_keys(bit_reg) + vreg_keys(vc_1mP) + vreg_keys(vc_2mP) + [("s", s_2mP)]
                    nd = add_node("tri", reads=reads, writes=vreg_keys(dest_reg), vec=vec, rnd=rnd)
                    nd.p6 = (dest_reg, bit_reg, s_2mP, vc_1mP, vc_2mP, True)
                return nd

            def emit_dual_mux(dest_reg, cond_reg, val_true, val_false, diff_tf, vec=None, rnd=None):
                reads = (
                    vreg_keys(cond_reg)
                    + vreg_keys(val_true)
                    + vreg_keys(val_false)
                    + vreg_keys(diff_tf)
                )
                nd = add_node("dual", reads=reads, writes=vreg_keys(dest_reg), vec=vec, rnd=rnd)
                nd.p6 = (dest_reg, cond_reg, val_false, val_true, diff_tf)
                return nd

            def emit_addr4(dest_reg, ib0_reg, ib1_reg, ib2_reg, b3_reg, rnd, b3_inv=False):
                t1 = new_temp()
                n1 = emit_dual_mux(t1, ib0_reg, vc_addr4_lo, vc_addr4_hi, vec_const[-8], rnd=rnd)
                t2 = new_temp()
                n2 = emit_madd(t2, ib1_reg, vec_const[-4], t1, rnd=rnd)
                t3 = new_temp()
                n3 = emit_madd(t3, ib2_reg, vec_const[-2], t2, rnd=rnd)
                opn = "-" if b3_inv else "+"
                n4 = emit_flex(opn, dest_reg, ("r", t3), ("r", b3_reg), rnd=rnd)
                n1.tag = n2.tag = n3.tag = n4.tag = "addr"

            def emit_addr5_base(dest_reg, ib0_reg, ib1_reg, ib2_reg, ib3_reg, rnd):
                u1 = new_temp()
                n1 = emit_madd(u1, ib0_reg, vec_const[2], ib1_reg, rnd=rnd)
                t2 = new_temp()
                n2 = emit_madd(t2, u1, vec_const[-8], vc_addr5_hi, rnd=rnd)
                t3 = new_temp()
                n3 = emit_madd(t3, ib2_reg, vec_const[-4], t2, rnd=rnd)
                n4 = emit_madd(dest_reg, ib3_reg, vec_const[-2], t3, rnd=rnd)
                n1.tag = n2.tag = n3.tag = n4.tag = "addr"

            def emit_value_addrs():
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
                if flow_val_addrs > 0:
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
                            p1 = tok
                            flow_used += 1
                        elif i % 2 == 1:
                            nd = emit_alu("+", tok, p0, sa[16], vec=-1, rnd=-1)
                            p0 = tok
                        else:
                            nd = emit_alu("+", tok, p1, sa[16], vec=-1, rnd=-1)
                            p1 = tok
                        extra[nd.id] = 95000.0 - i * 10.0
                        tokens[i] = tok
                else:
                    tokens[2] = (addr_regs[0], 2)
                    nd_a2 = emit_alu("+", tokens[2], p_values, sa[16], vec=-1, rnd=-1)
                    extra[nd_a2.id] = 95000.0
                    p0 = tokens[1]
                    p1 = tokens[2]
                    for i in range(3, nvec):
                        tok = (addr_regs[i // VLEN], i % VLEN)
                        if i % 2 == 1:
                            nd = emit_alu("+", tok, p0, sa[16], vec=-1, rnd=-1)
                            p0 = tok
                        else:
                            nd = emit_alu("+", tok, p1, sa[16], vec=-1, rnd=-1)
                            p1 = tok
                        extra[nd.id] = 95000.0 - i * 10.0
                        tokens[i] = tok
                return tokens

            # --- setup ---
            extra = {}
            cur_vec = -1
            cur_rnd = -1
            const_load_nodes = {}
            const_load_nodes[4] = emit_load_const(sa[4], 4)
            const_load_nodes[6] = emit_load_const(sa[6], 6)
            n_4097 = emit_add_imm(sa[4097], s_zero, 4097, vec=-1, rnd=-1)
            extra[n_4097.id] = 200000.0
            n_c0 = emit_add_imm(sa[C0], s_zero, C0, vec=-1, rnd=-1)
            extra[n_c0.id] = 199000.0
            use_flow_c1 = bool(cfg.get("flow_c1", False))
            if use_flow_c1:
                n_c1 = emit_add_imm(sa[C1], s_zero, C1, vec=-1, rnd=-1)
                extra[n_c1.id] = 198000.0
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
            n_s15 = emit_alu("-", sa[15], sa[16], sa[1], vec=-1, rnd=-1)
            extra[n_s15.id] = 185000.0
            if not (valu_init_consts and need_runtime_consts):
                n_s9 = emit_alu("+", sa[9], sa[8], sa[1], vec=-1, rnd=-1)
                extra[n_s9.id] = 186000.0
                n_s33 = emit_alu("+", sa[33], sa[16], sa[16], vec=-1, rnd=-1)
                extra[n_s33.id] = 182000.0
                n_s33b = emit_alu("+", sa[33], sa[33], sa[1], vec=-1, rnd=-1)
                extra[n_s33b.id] = 181000.0
                if use_par23:
                    emit_alu("<<", sa[16896], sa[33], sa[9], vec=-1, rnd=-1)
                else:
                    emit_alu("<<", sa[512], sa[1], sa[9], vec=-1, rnd=-1)
                emit_alu("-", sa[-2], s_zero, sa[2], vec=-1, rnd=-1)
                emit_alu("-", sa[-4], s_zero, sa[4], vec=-1, rnd=-1)
                emit_alu("-", sa[-8], s_zero, sa[8], vec=-1, rnd=-1)

            for v in BIG_HASH_VALS:
                if v == C0 or (use_flow_c1 and v == C1):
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
                if fold_mem_depth >= 4:
                    # p_addr4_hi = p_forest + 30 = p_base4 + 15
                    emit_alu("+", p_addr4_hi, p_base4, sa[15], vec=-1, rnd=-1)
                else:
                    # p_addr4_hi = p_forest + 29 = p_base4_p8 + 6
                    emit_alu("+", p_addr4_hi, p_base4_p8, sa[6], vec=-1, rnd=-1)
                emit_alu("-", p_addr4_lo, p_addr4_hi, sa[8], vec=-1, rnd=-1)
                if need_r4_inv:
                    # When fold_mem_depth >= 5, p_addr5_hi = p_forest + 62 = (p_forest + 30) + 32!
                    # When fold_mem_depth == 4, p_addr5_hi = p_forest + 61 = (p_forest + 30) + 31 (need -1)
                    # When fold_mem_depth == 0, p_addr5_hi = p_forest + 61 = (p_forest + 29) + 32!
                    emit_alu("+", p_addr5_hi, p_addr4_hi, sa[16], vec=-1, rnd=-1)
                    if fold_mem_depth == 4:
                        emit_alu("+", p_addr5_hi, p_addr5_hi, sa[15], vec=-1, rnd=-1)
                    else:
                        emit_alu("+", p_addr5_hi, p_addr5_hi, sa[16], vec=-1, rnd=-1)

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

            if valu_init_consts and need_runtime_consts:
                vinit_set = {1, 2, -2, -4, -8, 9, 16, 33, 16896 if use_par23 else 512}
                def emit_vop(opn, dest, a, b, pri):
                    nd = add_node(
                        "fixed", "valu", (opn, dest, a, b),
                        vreg_keys(a) + vreg_keys(b), vreg_keys(dest), vec=-1, rnd=-1,
                    )
                    extra[nd.id] = pri
                    return nd
                emit_vop("==", vec_const[1], vec_const[1], vec_const[1], 195000.0)
                emit_vop("+", vec_const[2], vec_const[1], vec_const[1], 194000.0)
                emit_vop("-", vec_const[-2], vec_const[-2], vec_const[2], 193000.0)
                emit_vop("+", vec_const[-4], vec_const[-2], vec_const[-2], 192500.0)
                emit_vop("+", vec_const[-8], vec_const[-4], vec_const[-4], 192000.0)
                emit_vop("*", vec_const[16], vec_const[-4], vec_const[-4], 191800.0)
                emit_vop("-", vec_const[9], vec_const[1], vec_const[-8], 191500.0)
                nd33 = emit_madd(vec_const[33], vec_const[16], vec_const[2], vec_const[1], vec=-1, rnd=-1)
                extra[nd33.id] = 191400.0
                if use_par23:
                    emit_vop("<<", vec_const[16896], vec_const[33], vec_const[9], 191200.0)
                else:
                    emit_vop("<<", vec_const[512], vec_const[1], vec_const[9], 191200.0)
            else:
                vinit_set = set()
            for v in vec_vals_unique:
                if v in vinit_set:
                    continue
                nd = emit_vbroadcast(vec_const[v], sa[v], vec=-1, rnd=-1)
                if v in (4097, C0, 19, C1, C23, C2_512, M3, C4, C5):
                    extra[nd.id] = 150000.0
            if need_runtime_consts:
                emit_vbroadcast(vc_1mP, s_1mP, vec=-1, rnd=-1)
                emit_vbroadcast(vc_2mP, s_2mP, vec=-1, rnd=-1)
                emit_vbroadcast(vc_addr4_hi, p_addr4_hi, vec=-1, rnd=-1)
                emit_vbroadcast(vc_addr4_lo, p_addr4_lo, vec=-1, rnd=-1)
                if need_r4_inv:
                    emit_vbroadcast(vc_addr5_hi, p_addr5_hi, vec=-1, rnd=-1)

            if not d0_alu_all:
                nd_t0 = emit_vbroadcast(tree_consts[0], (tree_low, 0), vec=-1, rnd=-1)
                extra[nd_t0.id] = 145000.0
            tree_low_c5 = new_temp()
            if alu_only_c5:
                for j in range(VLEN):
                    emit_alu("^", (tree_low_c5, j), (tree_low, j), sa[C5], vec=-1, rnd=-1)
            else:
                nd_tlc5 = emit_flex("^", tree_low_c5, ("r", tree_low), ("c", C5), vec=-1, rnd=-1)
                extra[nd_tlc5.id] = 144000.0
            nd_t0c5 = emit_vbroadcast(tree0_c5, (tree_low_c5, 0), vec=-1, rnd=-1)
            extra[nd_t0c5.id] = 130000.0

            tree_high_c5 = None
            if n_tree_consts > 8:
                tree_high_c5 = new_temp()
                if alu_only_c5:
                    for j in range(VLEN):
                        emit_alu("^", (tree_high_c5, j), (tree_high, j), sa[C5], vec=-1, rnd=-1)
                else:
                    nd_thc5 = emit_flex("^", tree_high_c5, ("r", tree_high), ("c", C5), vec=-1, rnd=-1)
                    extra[nd_thc5.id] = 143000.0

            for idx in range(1, n_tree_consts):
                src = (tree_low_c5, idx) if idx < 8 else (tree_high_c5, idx - 8)
                nd = emit_vbroadcast(tree_consts[idx], src, vec=-1, rnd=-1)
                extra[nd.id] = 140000.0 - idx * 100.0

            if need_d1_diff:
                nd = emit_flex("-", tree_diff1, ("r", tree_consts[1]), ("r", tree_consts[2]), vec=-1, rnd=-1)
                extra[nd.id] = 136000.0
            if need_d2_diff:
                nd = emit_flex("-", tree_diff2[0], ("r", tree_consts[3]), ("r", tree_consts[5]), vec=-1, rnd=-1)
                extra[nd.id] = 135000.0
                nd = emit_flex("-", tree_diff2[1], ("r", tree_consts[4]), ("r", tree_consts[6]), vec=-1, rnd=-1)
                extra[nd.id] = 134900.0
            if need_d3_diff:
                for oo in range(4):
                    nd = emit_flex("-", tree_diff3[oo], ("r", tree_consts[7 + oo]), ("r", tree_consts[11 + oo]), vec=-1, rnd=-1)
                    extra[nd.id] = 134800.0 - oo * 100.0

            tree4_bcast_nodes = []
            depth_vstore_nodes = defaultdict(list)  # depth -> list of vstore Node ids
            mem_prexor_load_nodes = []
            if need_tree4:
                tree4_low_c5 = new_temp()
                tree4_high_c5 = new_temp()
                if alu_only_c5:
                    for j in range(VLEN):
                        n1 = emit_alu("^", (tree4_low_c5, j), (tree4_low, j), sa[C5], vec=-1, rnd=-1)
                        n2 = emit_alu("^", (tree4_high_c5, j), (tree4_high, j), sa[C5], vec=-1, rnd=-1)
                        if fold_mem_depth >= 4:
                            extra[n1.id] = 92000.0
                            extra[n2.id] = 92000.0
                        else:
                            tree4_bcast_nodes.append(n1)
                            tree4_bcast_nodes.append(n2)
                else:
                    n1 = emit_flex("^", tree4_low_c5, ("r", tree4_low), ("c", C5), vec=-1, rnd=-1)
                    n2 = emit_flex("^", tree4_high_c5, ("r", tree4_high), ("c", C5), vec=-1, rnd=-1)
                    if fold_mem_depth >= 4:
                        extra[n1.id] = 92000.0
                        extra[n2.id] = 92000.0
                    else:
                        tree4_bcast_nodes.append(n1)
                        tree4_bcast_nodes.append(n2)
                if fold_mem_depth >= 4:
                    vs0 = emit_vstore(p_base4, tree4_low_c5, vec=-1, rnd=-1)
                    vs1 = emit_vstore(p_base4_p8, tree4_high_c5, vec=-1, rnd=-1)
                    extra[vs0.id] = 91000.0
                    extra[vs1.id] = 91000.0
                    depth_vstore_nodes[4].extend([vs0.id, vs1.id])
                if bool(conv_set):
                    for idx in range(16):
                        src = (tree4_low_c5, idx) if idx < 8 else (tree4_high_c5, idx - 8)
                        tree4_bcast_nodes.append(emit_vbroadcast(tree4_consts[idx], src, vec=-1, rnd=-1))
                    if dual_leaf_d4 and k_dual_d4 > 0:
                        for idx in range(k_dual_d4):
                            tree4_bcast_nodes.append(
                                emit_flex("-", tree_diff4[idx], ("r", tree4_consts[idx]), ("r", tree4_consts[8 + idx]), vec=-1, rnd=-1)
                            )

            # In-place C5 pre-XOR for depths 5..fold_mem_depth (stored in mem during idle load slots!)
            if fold_mem_depth >= 5:
                # Count total chunks: d5=4, d6=8, d7=16 => max 28 chunks
                chunks = []
                for d in range(5, fold_mem_depth + 1):
                    n_chunks = (1 << d) // VLEN
                    for c in range(n_chunks):
                        chunks.append(d)
                n_ch = len(chunks)
                ch_addr_regs = [new_temp() for _ in range((n_ch + VLEN - 1) // VLEN)]
                ch_addrs = []
                # chunk 0 is at p_forest + 31 = p_base4_p8 + 8
                # chunk 1 is at p_forest + 39 = p_base4_p8 + 16
                tok0 = (ch_addr_regs[0], 0)
                na0 = emit_alu("+", tok0, p_base4_p8, sa[8], vec=-1, rnd=-1)
                extra[na0.id] = 89000.0
                ch_addrs.append(tok0)
                if n_ch >= 2:
                    tok1 = (ch_addr_regs[0], 1)
                    na1 = emit_alu("+", tok1, p_base4_p8, sa[16], vec=-1, rnd=-1)
                    extra[na1.id] = 88990.0
                    ch_addrs.append(tok1)
                for ci in range(2, n_ch):
                    tok = (ch_addr_regs[ci // VLEN], ci % VLEN)
                    na = emit_alu("+", tok, ch_addrs[ci - 2], sa[16], vec=-1, rnd=-1)
                    extra[na.id] = 88990.0 - ci * 5.0
                    ch_addrs.append(tok)
                for ci, d in enumerate(chunks):
                    buf = new_temp()
                    vl = emit_vload(buf, ch_addrs[ci], vec=-1, rnd=-1)
                    mem_prexor_load_nodes.append(vl)
                    if alu_only_c5:
                        for j in range(VLEN):
                            nx = emit_alu("^", (buf, j), (buf, j), sa[C5], vec=-1, rnd=-1)
                            extra[nx.id] = 95000.0 - ci * 10.0
                    else:
                        nx = emit_flex("^", buf, ("r", buf), ("c", C5), vec=-1, rnd=-1)
                        extra[nx.id] = 95000.0 - ci * 10.0
                    vs = emit_vstore(ch_addrs[ci], buf, vec=-1, rnd=-1)
                    extra[vs.id] = 96000.0 - ci * 10.0
                    depth_vstore_nodes[d].append(vs.id)

            val_addr_tokens = emit_value_addrs()
            val_load_nodes = [
                emit_vload(val_regs[i], val_addr_tokens[i], vec=-1, rnd=-1)
                for i in range(nvec)
            ]

            load_order_nodes = []
            add_load_order = load_order_nodes.append
            add_load_order(const_load_nodes[4])
            add_load_order(const_load_nodes[6])
            add_load_order(p_forest_load_node)
            add_load_order(p_values_load_node)
            add_load_order(tree_low_node)
            add_load_order(val_load_nodes[0])
            c_mid = C2_512 if use_par23 else M3
            lo_pairs = (
                [(1, C1), (2, C23), (3, c_mid), (4, C4), (5, C5)]
                if cfg.get("reorder_c1", False)
                else [(1, C5), (2, C1), (3, C23), (4, c_mid), (5, C4)]
            )
            for vi, cv in lo_pairs:
                if vi < nvec:
                    add_load_order(val_load_nodes[vi])
                if cv in const_load_nodes:
                    add_load_order(const_load_nodes[cv])
            if tree_high_node is not None:
                add_load_order(tree_high_node)
            for i in range(6, nvec):
                add_load_order(val_load_nodes[i])
            if tree4_low_node is not None:
                add_load_order(tree4_low_node)
            if tree4_high_node is not None:
                add_load_order(tree4_high_node)
            for vl in mem_prexor_load_nodes:
                add_load_order(vl)
            seen_ids = {nd.id for nd in load_order_nodes}
            for nd in nodes:
                if nd.kind == "fixed" and nd.engine == "load" and nd.id not in seen_ids and nd.vec < 0:
                    add_load_order(nd)
            for rank, nd in enumerate(load_order_nodes):
                extra[nd.id] = 100000.0 - rank * 100.0

            def emit_hash(val_reg, rnd, fold_c5=False, skip_s0=False):
                if not skip_s0:
                    emit_madd(val_reg, val_reg, vec_const[4097], vec_const[C0], rnd=rnd)
                t = new_temp()
                emit_flex("^", t, ("r", val_reg), ("c", C1), rnd=rnd)
                emit_flex(">>", val_reg, ("r", val_reg), ("c", 19), rnd=rnd)
                emit_flex("^", val_reg, ("r", t), ("r", val_reg), rnd=rnd)
                if use_par23:
                    t = new_temp()
                    emit_madd(t, val_reg, vec_const[16896], vec_const[C2_512], rnd=rnd)
                    emit_madd(val_reg, val_reg, vec_const[33], vec_const[C23], rnd=rnd)
                    emit_flex("^", val_reg, ("r", val_reg), ("r", t), rnd=rnd)
                else:
                    emit_madd(val_reg, val_reg, vec_const[33], vec_const[C23], rnd=rnd)
                    t = new_temp()
                    emit_madd(t, val_reg, vec_const[512], vec_const[M3], rnd=rnd)
                    emit_flex("^", val_reg, ("r", val_reg), ("r", t), rnd=rnd)
                emit_madd(val_reg, val_reg, vec_const[9], vec_const[C4], rnd=rnd)
                if fold_c5:
                    t = new_temp()
                    emit_flex(">>", t, ("r", val_reg), ("c", 16), rnd=rnd)
                    emit_flex("^", val_reg, ("r", val_reg), ("r", t), rnd=rnd)
                else:
                    t = new_temp()
                    if alu_only_c5:
                        for j in range(VLEN):
                            emit_alu("^", (t, j), (val_reg, j), sa[C5], vec=cur_vec, rnd=rnd)
                    else:
                        emit_flex("^", t, ("r", val_reg), ("c", C5), rnd=rnd)
                    emit_flex(">>", val_reg, ("r", val_reg), ("c", 16), rnd=rnd)
                    emit_flex("^", val_reg, ("r", t), ("r", val_reg), rnd=rnd)

            extra_dag_edges = []

            for i in range(nvec):
                cur_vec = i
                val = val_regs[i]
                k = k_regs_p1[i]
                ib1 = ib2 = b3 = None
                last_ib1_nd = last_ib2_nd = None
                for r in range(rounds):
                    cur_rnd = r
                    depth = r % wrap_period
                    if r == wrap_period:
                        k = k_regs_p2[i]
                    last = r == rounds - 1
                    use_spec = ((i in spec_vecs) and (r < 4)) or ((i in spec_tail_vecs) and (r >= wrap_period + 1))
                    use_spec_s0 = ((i in spec_s0_vecs) and (1 <= r <= 3))
                    did_xor = False
                    skip_s0 = False
                    next_r = r + 1
                    if not last:
                        next_depth = next_r % wrap_period
                        next_is_cached = (
                            (next_depth <= 3)
                            or (next_depth == 4 and (i, next_r) in conv_set)
                            or (4 <= next_depth <= fold_mem_depth)
                        )
                    else:
                        next_is_cached = False

                    if depth == 0:
                        if r == 0:
                            if i in d0_alu_vecs:
                                for j in range(VLEN):
                                    emit_alu("^", (val, j), (val, j), (tree_low, 0), vec=i, rnd=r)
                                did_xor = True
                            else:
                                node = tree_consts[0]
                        else:
                            node = tree0_c5
                    elif depth == 1:
                        if i in d1_madd_vecs and r < 4:
                            node = new_temp()
                            emit_madd(node, k, tree_diff1, tree_consts[2], rnd=r)
                        elif use_spec_s0:
                            v1 = new_temp()
                            v2 = new_temp()
                            emit_flex("^", v1, ("r", val), ("r", tree_consts[1]), rnd=r)
                            emit_flex("^", v2, ("r", val), ("r", tree_consts[2]), rnd=r)
                            s1 = new_temp()
                            s2 = new_temp()
                            emit_madd(s1, v1, vec_const[4097], vec_const[C0], rnd=r)
                            emit_madd(s2, v2, vec_const[4097], vec_const[C0], rnd=r)
                            emit_vselect(val, k, s1, s2, rnd=r)
                            did_xor = True
                            skip_s0 = True
                        elif use_spec:
                            v1 = new_temp()
                            v2 = new_temp()
                            emit_flex("^", v1, ("r", val), ("r", tree_consts[1]), rnd=r)
                            emit_flex("^", v2, ("r", val), ("r", tree_consts[2]), rnd=r)
                            emit_vselect(val, k, v1, v2, rnd=r)
                            did_xor = True
                        elif dual_leaf_d1:
                            node = new_temp()
                            emit_dual_mux(node, k, tree_consts[1], tree_consts[2], tree_diff1, rnd=r)
                        else:
                            node = new_temp()
                            emit_vselect(node, k, tree_consts[1], tree_consts[2], rnd=r)
                    elif depth == 2:
                        q1 = new_temp()
                        q2 = new_temp()
                        if i in early_madd_vecs and r < 4:
                            emit_madd(q1, k, tree_diff2[0], tree_consts[5], rnd=r)
                            emit_madd(q2, k, tree_diff2[1], tree_consts[6], rnd=r)
                        elif dual_leaf_d2:
                            emit_dual_mux(q1, k, tree_consts[3], tree_consts[5], tree_diff2[0], rnd=r)
                            emit_dual_mux(q2, k, tree_consts[4], tree_consts[6], tree_diff2[1], rnd=r)
                        else:
                            emit_vselect(q1, k, tree_consts[3], tree_consts[5], rnd=r)
                            emit_vselect(q2, k, tree_consts[4], tree_consts[6], rnd=r)
                        if use_spec_s0:
                            v1 = new_temp()
                            v2 = new_temp()
                            emit_flex("^", v1, ("r", val), ("r", q1), rnd=r)
                            emit_flex("^", v2, ("r", val), ("r", q2), rnd=r)
                            s1 = new_temp()
                            s2 = new_temp()
                            emit_madd(s1, v1, vec_const[4097], vec_const[C0], rnd=r)
                            emit_madd(s2, v2, vec_const[4097], vec_const[C0], rnd=r)
                            emit_vselect(val, ib1, s1, s2, rnd=r)
                            did_xor = True
                            skip_s0 = True
                        elif use_spec:
                            v1 = new_temp()
                            v2 = new_temp()
                            emit_flex("^", v1, ("r", val), ("r", q1), rnd=r)
                            emit_flex("^", v2, ("r", val), ("r", q2), rnd=r)
                            emit_vselect(val, ib1, v1, v2, rnd=r)
                            did_xor = True
                        else:
                            node = new_temp()
                            emit_vselect(node, ib1, q1, q2, rnd=r)
                    elif depth == 3:
                        pv = [new_temp() for _ in range(4)]
                        pv_nodes = []
                        if i in early_madd_vecs and r < 4:
                            for oo in range(4):
                                pv_nodes.append(emit_madd(pv[oo], k, tree_diff3[oo], tree_consts[11 + oo], rnd=r))
                        elif dual_leaf_d3:
                            for oo in range(4):
                                pv_nodes.append(emit_dual_mux(pv[oo], k, tree_consts[7 + oo], tree_consts[11 + oo], tree_diff3[oo], rnd=r))
                        else:
                            for oo in range(4):
                                pv_nodes.append(emit_vselect(pv[oo], k, tree_consts[7 + oo], tree_consts[11 + oo], rnd=r))
                        if cfg.get("anti_hoist", True) and last_ib1_nd is not None:
                            for ndp in pv_nodes:
                                extra_dag_edges.append((last_ib1_nd.id, ndp.id, 1))
                        qv = [new_temp() for _ in range(2)]
                        for bb in range(2):
                            emit_vselect(qv[bb], ib1, pv[bb], pv[2 + bb], rnd=r)
                        if use_spec_s0:
                            v1 = new_temp()
                            v2 = new_temp()
                            emit_flex("^", v1, ("r", val), ("r", qv[0]), rnd=r)
                            emit_flex("^", v2, ("r", val), ("r", qv[1]), rnd=r)
                            s1 = new_temp()
                            s2 = new_temp()
                            emit_madd(s1, v1, vec_const[4097], vec_const[C0], rnd=r)
                            emit_madd(s2, v2, vec_const[4097], vec_const[C0], rnd=r)
                            emit_vselect(val, ib2, s1, s2, rnd=r)
                            did_xor = True
                            skip_s0 = True
                        elif use_spec:
                            v1 = new_temp()
                            v2 = new_temp()
                            emit_flex("^", v1, ("r", val), ("r", qv[0]), rnd=r)
                            emit_flex("^", v2, ("r", val), ("r", qv[1]), rnd=r)
                            emit_vselect(val, ib2, v1, v2, rnd=r)
                            did_xor = True
                        else:
                            node = new_temp()
                            emit_vselect(node, ib2, qv[0], qv[1], rnd=r)
                    elif depth == 4:
                        if (i, r) in conv_set:
                            p = [new_temp() for _ in range(8)]
                            p_nodes = []
                            for idx in range(8):
                                if dual_leaf_d4 and idx < k_dual_d4:
                                    p_nodes.append(emit_dual_mux(p[idx], k, tree4_consts[idx], tree4_consts[8 + idx], tree_diff4[idx], rnd=r))
                                else:
                                    p_nodes.append(emit_vselect(p[idx], k, tree4_consts[idx], tree4_consts[8 + idx], rnd=r))
                            if cfg.get("anti_hoist", True) and last_ib2_nd is not None:
                                for ndp in p_nodes:
                                    extra_dag_edges.append((last_ib2_nd.id, ndp.id, 1))
                            q = [new_temp() for _ in range(4)]
                            for idx in range(4):
                                emit_vselect(q[idx], ib1, p[idx], p[4 + idx], rnd=r)
                            rr = [new_temp() for _ in range(2)]
                            for idx in range(2):
                                emit_vselect(rr[idx], ib2, q[idx], q[2 + idx], rnd=r)
                            if use_spec:
                                v1 = new_temp()
                                v2 = new_temp()
                                emit_flex("^", v1, ("r", val), ("r", rr[0]), rnd=r)
                                emit_flex("^", v2, ("r", val), ("r", rr[1]), rnd=r)
                                emit_vselect(val, b3, v1, v2, rnd=r)
                                did_xor = True
                            else:
                                node = new_temp()
                                emit_vselect(node, b3, rr[0], rr[1], rnd=r)
                            if not last:
                                emit_addr5_base(k, k, ib1, ib2, b3, r)
                        else:
                            emit_addr4(k, k, ib1, ib2, b3, r, b3_inv=(fold_mem_depth >= 4))
                            node = new_temp()
                            for j in range(VLEN):
                                ld = emit_load_scalar((node, j), (k, j), rnd=r)
                                if 4 in depth_vstore_nodes:
                                    for vs_id in depth_vstore_nodes[4]:
                                        extra_dag_edges.append((vs_id, ld.id, 1))
                    else:
                        node = new_temp()
                        for j in range(VLEN):
                            ld = emit_load_scalar((node, j), (k, j), rnd=r)
                            if depth in depth_vstore_nodes:
                                for vs_id in depth_vstore_nodes[depth]:
                                    extra_dag_edges.append((vs_id, ld.id, 1))

                    if not did_xor:
                        emit_flex("^", val, ("r", val), ("r", node), rnd=r)
                    emit_hash(val, r, fold_c5=next_is_cached, skip_s0=skip_s0)
                    if last or depth == forest_height:
                        continue
                    if depth == 0:
                        emit_flex("&", k, ("r", val), ("c", 1), rnd=r)
                    elif depth == 1:
                        ib1 = new_temp()
                        last_ib1_nd = emit_flex("&", ib1, ("r", val), ("c", 1), rnd=r)
                    elif depth == 2:
                        ib2 = new_temp()
                        last_ib2_nd = emit_flex("&", ib2, ("r", val), ("c", 1), rnd=r)
                    elif depth == 3:
                        b3 = new_temp()
                        emit_flex("&", b3, ("r", val), ("c", 1), rnd=r)
                    elif depth == 4 and (i, r) in conv_set:
                        vb = new_temp()
                        nb = emit_flex("&", vb, ("r", val), ("c", 1), rnd=r)
                        opn = "-" if next_is_cached else "+"
                        na = emit_flex(opn, k, ("r", k), ("r", vb), rnd=r)
                        nb.tag = na.tag = "addr"
                    else:
                        vb = new_temp()
                        nb = emit_flex("&", vb, ("r", val), ("c", 1), rnd=r)
                        step = new_temp()
                        ns = emit_tri(step, vb, inverted=next_is_cached, rnd=r)
                        na = emit_madd(k, k, vec_const[2], step, rnd=r)
                        nb.tag = ns.tag = na.tag = "addr"

            cur_vec = -1
            cur_rnd = -1
            for i in range(nvec):
                emit_vstore(val_addr_tokens[i], val_regs[i], vec=i, rnd=-1)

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

            return dict(
                nvec=nvec, wrap_period=wrap_period, nodes=nodes, succs=succs,
                pred_count=pred_count, height=height, fresh_regs=fresh_regs,
                fresh_ids=fresh_ids, vec_const=vec_const, sa=sa, sp=sp,
                extra=extra, rounds=rounds, forest_height=forest_height,
            )

        def flex_vslot(nd, meta):
            a = nd.flex_a
            b = nd.flex_b
            atok = a[1] if a[0] == "r" else meta["vec_const"][a[1]]
            btok = b[1] if b[0] == "r" else meta["vec_const"][b[1]]
            return (nd.flex_opn, nd.flex_dest, atok, btok)

        def flex_aslot(nd, meta, j):
            a = nd.flex_a
            b = nd.flex_b
            atok = (a[1], j) if a[0] == "r" else meta["sa"][a[1]]
            btok = (b[1], j) if b[0] == "r" else meta["sa"][b[1]]
            return (nd.flex_opn, (nd.flex_dest, j), atok, btok)

        def tri_slot_flow(nd):
            dest, bit, s_const, vc1, vc2, inv = nd.p6
            if not inv:
                return ("vselect", dest, bit, vc2, vc1)
            return ("vselect", dest, bit, vc1, vc2)

        def tri_slot_valu(nd):
            dest, bit, s_const, vc1, vc2, inv = nd.p6
            if not inv:
                return ("+", dest, bit, vc1)
            return ("-", dest, vc2, bit)

        def tri_aslot(nd, j):
            dest, bit, s_const, vc1, vc2, inv = nd.p6
            if not inv:
                return ("+", (dest, j), (bit, j), s_const)
            return ("-", (dest, j), s_const, (bit, j))

        def dual_slot_flow(nd):
            dest, cond, vfalse, vtrue, vdiff = nd.p6
            return ("vselect", dest, cond, vtrue, vfalse)

        def dual_slot_valu(nd):
            dest, cond, vfalse, vtrue, vdiff = nd.p6
            return ("multiply_add", dest, cond, vdiff, vfalse)

        def run_schedule(meta, score, cfg=None):
            if cfg is None:
                cfg = {}
            nodes = meta["nodes"]
            succs = meta["succs"]
            fresh_ids = meta["fresh_ids"]
            n_ops = len(nodes)
            rem = list(meta["pred_count"])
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
            flex_bias_base = cfg.get("flex_bias", 0.0)
            tail_fb_t = cfg.get("tail_fb_t", 960)
            tail_fb = cfg.get("tail_fb", flex_bias_base)
            flow_policy = cfg.get("flow_policy", "dynbudget_score")
            budget_bias = cfg.get("budget_bias", 20.0)
            nosplit_vecs = set(cfg.get("nosplit_vecs", ()))
            nosplit_rnd_max = int(cfg.get("nosplit_rnd_max", 4))
            flow_q_min = cfg.get("flow_q_min", 0)
            dual_pen = cfg.get("dual_pen", 0.0)
            flow_reserve = cfg.get("flow_reserve", -1000.0)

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
                            if cyc < old:
                                fwmin[rid] = cyc
                            if cyc > fwmax[rid]:
                                fwmax[rid] = cyc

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
                    if nd.engine == "load" and cfg.get("defer_r15_loads") and nd.rnd == 15:
                        heapq.heappush(heaps["load"], (1e9 - score[u], u))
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
                            opt = h_tri[0]
                            opt_kind = "tri"
                        if h_dual and (opt is None or h_dual[0] < opt):
                            opt = h_dual[0]
                            opt_kind = "dual"
                        if mand is not None and opt is None:
                            cm = True
                        elif mand is None:
                            cm = False
                        elif flow_policy == "mand_first":
                            cm = True
                        elif flow_policy == "dynbudget_score":
                            Wc = Rv + (Ra + spill_left) / 8.0 + Rf + Rt + Rd
                            ystar = (Wc - 7.5 * Rm - budget_bias) / 8.5
                            cm = True if ystar <= 0.0 else (-mand[0] >= -opt[0])
                        else:
                            cm = -mand[0] >= -opt[0]
                        if cm:
                            _, u = heapq.heappop(hf)
                            nd = nodes[u]
                            bundle["flow"].append(nd.slot)
                            be["flow"] += 1
                            start_cycle[u] = t
                            end_cycle[u] = t
                            lifetime_write(nd, t)
                            lifetime_read(nd, t)
                            done_count += 1
                            Rm -= 1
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
                            start_cycle[u] = t
                            end_cycle[u] = t
                            lifetime_write(nd, t)
                            lifetime_read(nd, t)
                            done_count += 1
                            release(u, t)
                            prog = True
                    h = heaps["load"]
                    while be["load"] < 2 and h:
                        _, u = heapq.heappop(h)
                        nd = nodes[u]
                        bundle["load"].append(nd.slot)
                        be["load"] += 1
                        start_cycle[u] = t
                        end_cycle[u] = t
                        lifetime_write(nd, t)
                        lifetime_read(nd, t)
                        done_count += 1
                        release(u, t)
                        prog = True
                    h = heaps["store"]
                    while be["store"] < 2 and h:
                        _, u = heapq.heappop(h)
                        nd = nodes[u]
                        bundle["store"].append(nd.slot)
                        be["store"] += 1
                        start_cycle[u] = t
                        end_cycle[u] = t
                        lifetime_write(nd, t)
                        lifetime_read(nd, t)
                        done_count += 1
                        release(u, t)
                        prog = True
                    if spill_u is not None and be["alu"] < 12:
                        avail = 12 - be["alu"]
                        place = min(spill_left, avail)
                        nd = nodes[spill_u]
                        j0 = 8 - spill_left
                        for j in range(j0, j0 + place):
                            bundle["alu"].append(
                                flex_aslot(nd, meta, j) if nd.kind == "flex" else tri_aslot(nd, j)
                            )
                            be["alu"] += 1
                        spill_left -= place
                        if place > 0:
                            prog = True
                        if spill_left == 0:
                            u = spill_u
                            spill_u = None
                            end_cycle[u] = t
                            lifetime_write(nd, t)
                            lifetime_read(nd, t)
                            done_count += 1
                            release(u, t)
                    urgent_vecs = cfg.get("urgent_valu_vecs", ())
                    if urgent_vecs and t < int(cfg.get("urgent_t", 65)):
                        hv_u = heaps["valu"]
                        extra_map = meta["extra"]
                        while be["valu"] < 6 and hv_u:
                            best_i = -1
                            best_key = None
                            for ii, item in enumerate(hv_u):
                                uu = item[1]
                                ndu = nodes[uu]
                                is_ess = (ndu.vec < 0 and extra_map.get(uu, 0.0) >= 139700.0)
                                is_urg = (ndu.vec in urgent_vecs and ndu.rnd is not None and ndu.rnd <= 4)
                                if is_ess or is_urg:
                                    kpri = (0 if is_ess else 1, ndu.vec, ndu.rnd if ndu.rnd is not None else 99, item[0])
                                    if best_key is None or kpri < best_key:
                                        best_key = kpri
                                        best_i = ii
                            if best_i < 0:
                                break
                            uu = hv_u[best_i][1]
                            hv_u[best_i] = hv_u[-1]
                            hv_u.pop()
                            heapq.heapify(hv_u)
                            ndu = nodes[uu]
                            bundle["valu"].append(ndu.slot)
                            be["valu"] += 1
                            start_cycle[uu] = t
                            end_cycle[uu] = t
                            lifetime_write(ndu, t)
                            lifetime_read(ndu, t)
                            done_count += 1
                            Rv -= 1
                            release(uu, t)
                            prog = True
                        while be["valu"] < 6 and h_flex:
                            best_i = -1
                            best_key = None
                            for ii, item in enumerate(h_flex):
                                uu = item[1]
                                ndu = nodes[uu]
                                if ndu.vec in urgent_vecs and ndu.rnd is not None and ndu.rnd <= 4:
                                    kpri = (ndu.vec, ndu.rnd, item[0])
                                    if best_key is None or kpri < best_key:
                                        best_key = kpri
                                        best_i = ii
                            if best_i < 0:
                                break
                            uu = h_flex[best_i][1]
                            h_flex[best_i] = h_flex[-1]
                            h_flex.pop()
                            heapq.heapify(h_flex)
                            ndu = nodes[uu]
                            bundle["valu"].append(flex_vslot(ndu, meta))
                            be["valu"] += 1
                            Rf -= 1
                            start_cycle[uu] = t
                            end_cycle[uu] = t
                            lifetime_write(ndu, t)
                            lifetime_read(ndu, t)
                            done_count += 1
                            release(uu, t)
                            prog = True
                    if nosplit_vecs and t < 75 and h_flex and (be["alu"] > 4 or spill_u is not None):
                        while be["valu"] < 6 and h_flex:
                            u_top = h_flex[0][1]
                            nd_top = nodes[u_top]
                            if (
                                nd_top.vec in nosplit_vecs
                                and nd_top.rnd is not None
                                and nd_top.rnd <= nosplit_rnd_max
                            ):
                                heapq.heappop(h_flex)
                                bundle["valu"].append(flex_vslot(nd_top, meta))
                                be["valu"] += 1
                                Rf -= 1
                                start_cycle[u_top] = t
                                end_cycle[u_top] = t
                                lifetime_write(nd_top, t)
                                lifetime_read(nd_top, t)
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
                        start_cycle[u] = t
                        end_cycle[u] = t
                        lifetime_write(nd, t)
                        lifetime_read(nd, t)
                        done_count += 1
                        Rv -= 1
                        release(u, t)
                        prog = True
                    ha = heaps["alu"]
                    while be["alu"] < 12 and ha:
                        _, u = heapq.heappop(ha)
                        nd = nodes[u]
                        bundle["alu"].append(nd.slot)
                        be["alu"] += 1
                        start_cycle[u] = t
                        end_cycle[u] = t
                        lifetime_write(nd, t)
                        lifetime_read(nd, t)
                        done_count += 1
                        Ra -= 1
                        release(u, t)
                        prog = True

                    def sched_v(u):
                        nonlocal done_count, Rf, Rt, Rd
                        nd = nodes[u]
                        if nd.kind == "flex":
                            slot = flex_vslot(nd, meta)
                            Rf -= 1
                        elif nd.kind == "tri":
                            slot = tri_slot_valu(nd)
                            Rt -= 1
                        else:
                            slot = dual_slot_valu(nd)
                            Rd -= 1
                        bundle["valu"].append(slot)
                        be["valu"] += 1
                        start_cycle[u] = t
                        end_cycle[u] = t
                        lifetime_write(nd, t)
                        lifetime_read(nd, t)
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
                            bundle["alu"].append(
                                flex_aslot(nd, meta, jj) if nd.kind == "flex" else tri_aslot(nd, jj)
                            )
                            be["alu"] += 1
                        start_cycle[u] = t
                        lifetime_write(nd, t)
                        lifetime_read(nd, t)
                        if place < 8:
                            spill_u = u
                            spill_left = 8 - place
                        else:
                            end_cycle[u] = t
                            done_count += 1
                            release(u, t)

                    def best_valuable(steal_flow_ok):
                        if not steal_flow_ok and h_flex:
                            return h_flex[0]
                        best = None
                        best_k = None
                        if h_flex:
                            best = h_flex[0]
                            best_k = h_flex[0][0]
                        for h in (h_tri, h_dual):
                            if h:
                                k = h[0][0] + dual_pen
                                if best is None or k < best_k:
                                    best = h[0]
                                    best_k = k
                        return best

                    def pop_aluable(avoid_split, steal_flow_ok):
                        hs = (h_flex,) if (not steal_flow_ok and h_flex) else (h_flex, h_tri)
                        if not avoid_split:
                            best = None
                            best_k = None
                            for h in hs:
                                if h:
                                    k = h[0][0] + (dual_pen if h is h_tri else 0.0)
                                    if best is None or k < best_k:
                                        best = h[0]
                                        best_k = k
                            if best is None:
                                return None
                            u = best[1]
                            nd = nodes[u]
                            heapq.heappop(h_flex if nd.kind == "flex" else h_tri)
                            return u
                        best_item = None
                        best_k = None
                        best_h = None
                        best_idx = -1
                        for h in hs:
                            pen = dual_pen if h is h_tri else 0.0
                            for idx, item in enumerate(h):
                                u = item[1]
                                nd = nodes[u]
                                if (
                                    nd.vec in nosplit_vecs
                                    and nd.rnd is not None
                                    and nd.rnd <= nosplit_rnd_max
                                ):
                                    continue
                                k = item[0] + pen
                                if best_item is None or k < best_k:
                                    best_item = item
                                    best_k = k
                                    best_h = h
                                    best_idx = idx
                        if best_item is None:
                            best = None
                            best_k = None
                            for h in hs:
                                if h:
                                    k = h[0][0] + (dual_pen if h is h_tri else 0.0)
                                    if best is None or k < best_k:
                                        best = h[0]
                                        best_k = k
                            if best is None:
                                return None
                            u = best[1]
                            nd = nodes[u]
                            heapq.heappop(h_flex if nd.kind == "flex" else h_tri)
                            return u
                        u = best_item[1]
                        best_h[best_idx] = best_h[-1]
                        best_h.pop()
                        heapq.heapify(best_h)
                        return u

                    while True:
                        can_v = be["valu"] < 6
                        can_a = be["alu"] < 12 and spill_u is None
                        if (not can_v and not can_a) or (not h_flex and not h_tri and not h_dual):
                            break
                        R_at = Rf + Rt
                        Ra_eff = Ra + spill_left
                        C_est = (Rv + Ra_eff / 8.0 + Rf + Rt + Rd + Rm) / 8.5
                        flow_ready = len(heaps["flow"]) + len(h_tri) + len(h_dual)
                        steal_flow_ok = (flow_ready > flow_q_min) and (
                            (Rm + Rt + Rd) > (C_est + flow_reserve)
                        )
                        if R_at > 0:
                            opt_fl_est = max(0.0, min(float(Rt + Rd), C_est - Rm))
                            W_va = Rv + Ra_eff / 8.0 + Rf + Rt + Rd - opt_fl_est
                            alu_need = max(0.0, 0.2 * W_va - Ra_eff / 8.0 - flex_bias)
                            p_v = max(0.0, min(1.0, 1.0 - alu_need / R_at))
                        else:
                            p_v = 1.0
                        credit += p_v
                        want_v = credit >= 1.0
                        avoid_split = bool(nosplit_vecs) and (12 - be["alu"]) < 8
                        if want_v:
                            if can_v:
                                u = best_valuable(steal_flow_ok)[1]
                                nd = nodes[u]
                                heapq.heappop(
                                    h_flex if nd.kind == "flex" else (h_tri if nd.kind == "tri" else h_dual)
                                )
                                sched_v(u)
                                credit -= 1.0
                            elif can_a:
                                u = pop_aluable(avoid_split, steal_flow_ok)
                                if u is None:
                                    break
                                sched_a(u)
                            else:
                                break
                        else:
                            if can_a:
                                u = pop_aluable(avoid_split, steal_flow_ok)
                                if u is not None:
                                    sched_a(u)
                                elif can_v:
                                    u = best_valuable(steal_flow_ok)[1]
                                    nd = nodes[u]
                                    heapq.heappop(
                                        h_flex if nd.kind == "flex" else (h_tri if nd.kind == "tri" else h_dual)
                                    )
                                    sched_v(u)
                                    credit -= 1.0
                                else:
                                    break
                            elif can_v:
                                u = best_valuable(steal_flow_ok)[1]
                                nd = nodes[u]
                                heapq.heappop(
                                    h_flex if nd.kind == "flex" else (h_tri if nd.kind == "tri" else h_dual)
                                )
                                sched_v(u)
                                credit -= 1.0
                            else:
                                break
                        if credit > 2.0:
                            credit = 2.0
                        elif credit < -1.0:
                            credit = -1.0
                        prog = True
                if any(bundle[e] for e in ENGINES):
                    bundles.append(bundle)
                t += 1
                if t > 50000:
                    raise RuntimeError("schedule runaway")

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
                c = heapq.heappop(free) if free else K
                if c == K:
                    K += 1
                reg_block[rid] = c
                heapq.heappush(active, (b, c))

            return dict(
                bundles=bundles, start=start_cycle, end=end_cycle,
                K=K, reg_block=reg_block, n_cycles=len(bundles),
            )

        def run_fbj(meta, meta_rev, base_score, init_score, cfg, jcfg, maxb, fbj_rounds=10, setup_loads=()):
            nn = len(meta["nodes"])
            extra = meta["extra"]
            def pin(s):
                if not setup_loads:
                    return list(s)
                o = list(s)
                for u in setup_loads:
                    o[u] = 1e8 + extra.get(u, 0.0)
                return o
            cur_s = pin(init_score)
            cur = run_schedule(meta, cur_s, cfg)
            best_sc = cur if cur["K"] <= maxb else None
            best_fs = list(cur_s)
            best_k = cur["K"]
            for _ in range(fbj_rounds):
                rscore = [cur["end"][u] * 1000.0 + base_score[u] * 1e-3 for u in range(nn)]
                sr = run_schedule(meta_rev, rscore, jcfg)
                Lr = sr["n_cycles"]
                fscore = pin([-(Lr - 1 - sr["end"][u]) * 1000.0 + base_score[u] * 1e-3 for u in range(nn)])
                sf = run_schedule(meta, fscore, cfg)
                if sf["K"] <= maxb and (
                    best_sc is None
                    or sf["n_cycles"] < best_sc["n_cycles"]
                    or (sf["n_cycles"] == best_sc["n_cycles"] and sf["K"] < best_sc["K"])
                ):
                    best_sc = sf
                    best_fs = list(fscore)
                elif best_sc is None and sf["K"] < best_k:
                    best_k = sf["K"]
                    best_fs = list(fscore)
                cur = sf
            return best_sc, best_fs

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
                r.addr = block_addrs[b] if b is not None else 0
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
        nvec = batch_size // VLEN
        is_hot = (forest_height == 10 and rounds == 16 and nvec == 32)
        if is_hot:
            base_cfg = {
                "par23": True,
                "fold_mem_depth": 7,
                "conv_r4_vectors": list(range(17, 32)),
                "conv_last_vectors": list(range(15)) + [31],
                "spec_vecs": (0,),
                "spec_s0_vecs": (),
                "spec_tail_vecs": (30, 31),
                "flow_c1": True,
                "reorder_c1": True,
                "early_madd_vecs": (),
                "d1_madd_vecs": (),
                "dual_leaf_d1": False,
                "dual_leaf_d2": False,
                "dual_leaf_d3": True,
                "dual_leaf_d4": True,
                "k_dual_d4": 8,
                "flow_val_addrs": 11,
                "d0_alu_all": False,
                "d0_alu_vecs": (0, 1, 2, 3),
                "alu_only_c5": True,
                "dyn_vk": True,
                "valu_init_consts": True,
                "flow_policy": "dynbudget_score",
                "budget_bias": 20.0,
                "flex_bias": -2.0,
                "tail_fb": -2.0,
                "tail_fb_t": 900,
                "flow_q_min": 6,
                "dual_pen": 5000.0,
                "nosplit_vecs": (0, 1, 2, 3),
                "nosplit_rnd_max": 4,
                "tree4_delay_marker": (0, 7),
                "urgent_valu_vecs": (0, 1, 2),
                "urgent_t": 65,
                "anti_hoist": True,
                "defer_r15_loads": True,
            }
            hot_cfg = dict(base_cfg)
            hot_cfg.update({
                "budget_bias": -10.0,
                "flex_bias": -2.0,
                "tail_fb": -4.0,
                "tail_fb_t": 900,
                "flow_q_min": 0,
                "dual_pen": 0.0,
            })
            meta = build_generated(forest_height, n_nodes, batch_size, rounds, base_cfg)
            nodes = meta["nodes"]
            nn = len(nodes)
            height = meta["height"]
            extra = meta["extra"]
            maxb = (SCRATCH_SIZE - meta["sp"]) // VLEN
            setup_loads = tuple(
                u for u, nd in enumerate(nodes)
                if nd.vec < 0 and (nd.engine == "load" or extra.get(u, 0.0) >= 84000.0)
            )
            score = [
                float(height[u]) + extra.get(u, 0.0) + (
                    80.0 * (nvec - 1 - nd.vec) * (1.0 - 0.50 * (nd.rnd / 15.0))
                    if nd.vec >= 0 and nd.rnd is not None and nd.rnd >= 0 else 0.0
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
            jcfg["flow_q_min"] = 0
            jcfg["dual_pen"] = 0.0
            jcfg["urgent_valu_vecs"] = ()
            jcfg["defer_r15_loads"] = False

            _, fs1 = run_fbj(meta, meta_rev, score, score, base_cfg, jcfg, maxb, fbj_rounds=2, setup_loads=setup_loads)
            sched, best_fs = run_fbj(meta, meta_rev, score, fs1, hot_cfg, jcfg, maxb, fbj_rounds=5, setup_loads=setup_loads)
            rng_p = random.Random(960)
            for tr in range(12):
                amp = (150.0, 400.0, 1000.0, 2200.0)[tr % 4]
                ps = [best_fs[u] + rng_p.uniform(-amp, amp) for u in range(nn)]
                hc = dict(hot_cfg)
                hc["flex_bias"] = rng_p.choice([-12.0, -8.0, -5.0, -3.0, -1.0, 1.0, 3.0])
                hc["tail_fb"] = rng_p.choice([-12.0, -8.0, -4.0, -1.0, 2.0, 5.0])
                hc["tail_fb_t"] = rng_p.choice([870, 890, 910, 930])
                hc["budget_bias"] = -10.0 + rng_p.choice([-15.0, -5.0, 0.0, 10.0, 20.0])
                sc, fs = run_fbj(meta, meta_rev, score, ps, hc, jcfg, maxb, fbj_rounds=3, setup_loads=setup_loads)
                if sc and (sched is None or sc["n_cycles"] < sched["n_cycles"] or (sc["n_cycles"] == sched["n_cycles"] and sc["K"] < sched["K"])):
                    sched, best_fs = sc, fs
                    if sched["n_cycles"] <= 956:
                        break
        else:
            cfg = {
                "par23": False,
                "fold_mem_depth": 0,
                "anti_hoist": False,
                "defer_r15_loads": False,
                "K15": min(9, nvec),
                "spec_vecs": (),
                "d0_alu_vecs": (),
                "dual_leaf_d1": True,
                "dual_leaf_d2": True,
                "dual_leaf_d3": True,
                "dual_leaf_d4": False,
                "flow_policy": "mand_first",
                "flex_bias": 0.0,
            }
            meta = build_generated(forest_height, n_nodes, batch_size, rounds, cfg)
            nodes = meta["nodes"]
            height = meta["height"]
            extra = meta["extra"]
            score = [
                float(height[u]) + extra.get(u, 0.0) + (
                    10.0 * (nvec - 1 - nd.vec)
                    if nd.vec >= 0 and nd.rnd is not None and nd.rnd >= 0 else 0.0
                )
                for u, nd in enumerate(nodes)
            ]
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
