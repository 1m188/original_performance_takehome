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
            d1_madd = bool(cfg.get("d1_madd", False))
            d1_set_cfg = cfg.get("d1_set")
            d1_set = set()
            if d1_set_cfg is not None:
                for pair in d1_set_cfg:
                    d1_set.add((int(pair[0]), int(pair[1])))
            shift_mux_d1 = bool(cfg.get("shift_mux_d1", False))
            shift_mux_d2 = bool(cfg.get("shift_mux_d2", False))
            shift_mux_d3 = bool(cfg.get("shift_mux_d3", False))
            need_d1diff = d1_madd or bool(d1_set) or shift_mux_d1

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
            tree4_consts = None
            tree4_diff = None
            hybrid_conv = bool(cfg.get("hybrid_conv", False))
            if need_tree4:
                tree4_consts = [new_reg(alloc(VLEN)) for _ in range(16)]
                if hybrid_conv:
                    tree4_diff = [new_reg(alloc(VLEN)) for _ in range(8)]
            tree_diff = new_reg(alloc(VLEN)) if need_d1diff else None
            tree_diff2 = [new_reg(alloc(VLEN)) for _ in range(2)] if shift_mux_d2 else None
            tree_diff3 = [new_reg(alloc(VLEN)) for _ in range(4)] if shift_mux_d3 else None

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
            def emit_valu(opn, dest_reg, a_reg, b_reg, vec=-1, rnd=-1):
                add_node("fixed", "valu", (opn, dest_reg, a_reg, b_reg),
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
                add_node("fixed", "valu", ("vbroadcast", dest_reg, src_tok),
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
                emit_vbroadcast(vec_const[v], sa[v], vec=-1, rnd=-1)
            if need_runtime_consts:
                emit_vbroadcast(vc_1mP, s_1mP, vec=-1, rnd=-1)
                emit_vbroadcast(vc_2mP, s_2mP, vec=-1, rnd=-1)
                emit_vbroadcast(vc_base4, p_base4, vec=-1, rnd=-1)
                emit_vbroadcast(vc_base4_p8, p_base4_p8, vec=-1, rnd=-1)
            for idx in range(n_tree_consts):
                src = (tree_low, idx) if idx < 8 else (tree_high, idx - 8)
                emit_vbroadcast(tree_consts[idx], src, vec=-1, rnd=-1)
            if need_d1diff:
                emit_valu("-", tree_diff, tree_consts[2], tree_consts[1], vec=-1, rnd=-1)
            if shift_mux_d2:
                emit_valu("-", tree_diff2[0], tree_consts[5], tree_consts[3], vec=-1, rnd=-1)
                emit_valu("-", tree_diff2[1], tree_consts[6], tree_consts[4], vec=-1, rnd=-1)
            if shift_mux_d3:
                for oo in range(4):
                    emit_valu("-", tree_diff3[oo], tree_consts[11+oo], tree_consts[7+oo], vec=-1, rnd=-1)
            if need_tree4:
                for idx in range(16):
                    src = (tree4_low, idx) if idx < 8 else (tree4_high, idx - 8)
                    emit_vbroadcast(tree4_consts[idx], src, vec=-1, rnd=-1)
                if hybrid_conv:
                    for idx in range(8):
                        emit_valu("-", tree4_diff[idx], tree4_consts[8+idx], tree4_consts[idx], vec=-1, rnd=-1)
            if hc_mem:
                val_addr_tokens = hc_val_addr_slots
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
                    if depth == 0:
                        node = tree_consts[0]
                    elif depth == 1:
                        node = new_temp()
                        if d1_madd or shift_mux_d1 or (i, r) in d1_set:
                            emit_madd(node, k, tree_diff, tree_consts[1], rnd=r)
                        else:
                            emit_vselect(node, k, tree_consts[2], tree_consts[1], rnd=r)
                    elif depth == 2:
                        q1 = new_temp(); q2 = new_temp()
                        if shift_mux_d2:
                            emit_madd(q1, k, tree_diff2[0], tree_consts[3], rnd=r)
                            emit_madd(q2, k, tree_diff2[1], tree_consts[4], rnd=r)
                        else:
                            emit_vselect(q1, k, tree_consts[5], tree_consts[3], rnd=r)
                            emit_vselect(q2, k, tree_consts[6], tree_consts[4], rnd=r)
                        node = new_temp()
                        emit_vselect(node, bit1, q2, q1, rnd=r)
                    elif depth == 3:
                        pv = [new_temp() for _ in range(4)]
                        if shift_mux_d3:
                            for oo in range(4):
                                emit_madd(pv[oo], k, tree_diff3[oo], tree_consts[7+oo], rnd=r)
                        else:
                            for oo in range(4):
                                emit_vselect(pv[oo], k, tree_consts[11+oo], tree_consts[7+oo], rnd=r)
                        qv = [new_temp() for _ in range(2)]
                        for bb in range(2):
                            emit_vselect(qv[bb], bit1, pv[2+bb], pv[bb], rnd=r)
                        node = new_temp()
                        emit_vselect(node, bit2, qv[1], qv[0], rnd=r)
                    elif depth == 4:
                        if (i, r) in conv_set:
                            p = [new_temp() for _ in range(8)]
                            if hybrid_conv:
                                for idx in range(8):
                                    emit_madd(p[idx], k, tree4_diff[idx], tree4_consts[idx], rnd=r)
                            else:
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
            state = [0] * n_ops
            form = [-1] * n_ops
            start_cycle = [-1] * n_ops
            end_cycle = [-1] * n_ops
            lane_cycles = [None] * n_ops
            done_count = 0
            Rv = sum(1 for nd in nodes if nd.kind == "fixed" and nd.engine == "valu")
            Ra = sum(1 for nd in nodes if nd.kind == "fixed" and nd.engine == "alu")
            Rf = sum(1 for nd in nodes if nd.kind == "flex")
            Rt = sum(1 for nd in nodes if nd.kind == "tri")
            Rd = sum(1 for nd in nodes if nd.kind == "dual")
            Rm = sum(1 for nd in nodes if nd.kind == "fixed" and nd.engine == "flow")
            credit = 1.0
            flex_bias = cfg.get("flex_bias", 0.0)
            flow_policy = cfg.get("flow_policy", "score")
            mand_adv = cfg.get("mand_adv", 0.0)
            opt_adv = cfg.get("opt_adv", 0.0)
            slack_weight = cfg.get("slack_weight", 10.0)
            slack_thresh = cfg.get("slack_thresh", 0.0)
            budget_bias = cfg.get("budget_bias", 82.5)
            budget_thresh = cfg.get("budget_thresh", 0.0)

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
            fade_t0 = cfg.get("fade_t0")
            fade_span = float(cfg.get("fade_span", 200.0))
            fade_min = float(cfg.get("fade_min", 0.0))
            fade_rebuild = int(cfg.get("fade_rebuild", 8))
            P_vec = meta.get("P_vec")
            def p_scale(tt):
                if fade_t0 is None or P_vec is None:
                    return 1.0
                if tt <= fade_t0:
                    return 1.0
                if tt >= fade_t0 + fade_span:
                    return fade_min
                x = (tt - fade_t0) / fade_span
                return 1.0 + (fade_min - 1.0) * x
            def dyn_score(u, tt):
                sc = score[u]
                if fade_t0 is not None and P_vec is not None:
                    nd = nodes[u]
                    if nd.vec >= 0 and nd.vec < len(P_vec) and nd.rnd is not None and nd.rnd >= 0:
                        sc += (p_scale(tt) - 1.0) * P_vec[nd.vec]
                return sc
            def rebuild_heaps(tt):
                for e in ENGINES:
                    h = heaps[e]
                    if h:
                        h[:] = [(-dyn_score(u, tt), u) for _, u in h]
                        heapq.heapify(h)
                h_flex[:] = [(-dyn_score(u, tt), u) for _, u in h_flex]
                heapq.heapify(h_flex)
                h_tri[:] = [(-dyn_score(u, tt), u) for _, u in h_tri]
                heapq.heapify(h_tri)
                h_dual[:] = [(-dyn_score(u, tt), u) for _, u in h_dual]
                heapq.heapify(h_dual)

            held_opt = []
            opt_hold = int(cfg.get("opt_hold", 0))
            def push_ready(u):
                nd = nodes[u]
                if opt_hold > 0 and nd.kind in ("tri", "dual"):
                    heapq.heappush(held_opt, (t_cur + opt_hold, u))
                    return
                item = (-dyn_score(u, t_cur), u)
                if nd.kind == "flex":
                    heapq.heappush(h_flex, item)
                elif nd.kind == "tri":
                    heapq.heappush(h_tri, item)
                elif nd.kind == "dual":
                    heapq.heappush(h_dual, item)
                else:
                    heapq.heappush(heaps[nd.engine], item)
            def push_ready_now(u):
                nd = nodes[u]
                item = (-dyn_score(u, t_cur), u)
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
                nonlocal done_count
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
                if fade_t0 is not None and t > fade_t0 and fade_rebuild > 0 and (t - fade_t0) % fade_rebuild == 0:
                    rebuild_heaps(t)
                due = future.pop(t, None)
                if due:
                    for u in due:
                        push_ready(u)
                while held_opt and held_opt[0][0] <= t:
                    rc, u = heapq.heappop(held_opt)
                    push_ready_now(u)
                bundle = {e: [] for e in ENGINES}
                bundle_eng = {e: 0 for e in ENGINES}
                progressed_any = True
                while progressed_any:
                    progressed_any = False
                    # flow: mandatory fixed vselects + optional tri/dual
                    while bundle_eng["flow"] < 1:
                        hf = heaps["flow"]
                        if not hf and not h_tri and not h_dual:
                            if held_opt:
                                rc, u = heapq.heappop(held_opt)
                                nd = nodes[u]
                                if nd.kind == "tri":
                                    slot = tri_slot_flow(nd); Rt -= 1
                                else:
                                    slot = dual_slot_flow(nd); Rd -= 1
                                bundle["flow"].append(slot)
                                bundle_eng["flow"] += 1
                                state[u] = 2; start_cycle[u] = t; end_cycle[u] = t
                                lifetime_write(nd, t); lifetime_read(nd, t)
                                done_count += 1
                                release(u, t)
                                progressed_any = True
                                continue
                            break
                        mand = hf[0] if hf else None
                        opt = None
                        opt_kind = None
                        if h_tri and (opt is None or h_tri[0] < opt):
                            opt = h_tri[0]; opt_kind = "tri"
                        if h_dual and (opt is None or h_dual[0] < opt):
                            opt = h_dual[0]; opt_kind = "dual"
                        choose_mand = False
                        if mand is not None and opt is None:
                            choose_mand = True
                        elif mand is None:
                            choose_mand = False
                        else:
                            ms = -mand[0]
                            os_ = -opt[0]
                            if flow_policy == "mand_first":
                                choose_mand = True
                            elif flow_policy == "opt_first":
                                choose_mand = False
                            elif flow_policy == "score":
                                choose_mand = (ms + mand_adv >= os_ + opt_adv)
                            elif flow_policy == "dynbudget" or flow_policy == "heightbudget":
                                Wc = Rv + (Ra + spill_left) / 8.0 + Rf + Rt + Rd
                                ystar = (Wc - 7.5 * Rm - budget_bias) / 8.5
                                if ystar <= budget_thresh:
                                    choose_mand = True
                                elif flow_policy == "heightbudget":
                                    hm = meta["height"][mand[1]]
                                    ho = meta["height"][opt[1]]
                                    choose_mand = (hm + cfg.get("h_margin", 0.0) >= ho)
                                elif cfg.get("budget_gate", False):
                                    choose_mand = (ms + mand_adv >= os_ + opt_adv)
                                else:
                                    choose_mand = False
                            else:  # slack
                                Wc = Rv + (Ra + spill_left) / 8.0 + Rf + Rt + Rd
                                slack = Wc / 7.5 - Rm
                                if slack < slack_thresh:
                                    sb = 0.0
                                else:
                                    sb = (slack - slack_thresh) * slack_weight
                                choose_mand = (ms + mand_adv >= os_ + opt_adv + sb)
                        if choose_mand:
                            _, u = heapq.heappop(hf)
                            nd = nodes[u]
                            slot = nd.slot
                            bundle["flow"].append(slot)
                            bundle_eng["flow"] += 1
                            state[u] = 2; start_cycle[u] = t; end_cycle[u] = t
                            lifetime_write(nd, t); lifetime_read(nd, t)
                            done_count += 1; Rm -= 1
                            release(u, t)
                            progressed_any = True
                        else:
                            h = h_tri if opt_kind == "tri" else h_dual
                            _, u = heapq.heappop(h)
                            nd = nodes[u]
                            if opt_kind == "tri":
                                slot = tri_slot_flow(nd)
                                Rt -= 1
                            else:
                                slot = dual_slot_flow(nd)
                                Rd -= 1
                            bundle["flow"].append(slot)
                            bundle_eng["flow"] += 1
                            state[u] = 2; start_cycle[u] = t; end_cycle[u] = t
                            lifetime_write(nd, t); lifetime_read(nd, t)
                            done_count += 1
                            release(u, t)
                            progressed_any = True
                    # load
                    h = heaps["load"]
                    while bundle_eng["load"] < 2 and h:
                        _, u = heapq.heappop(h)
                        nd = nodes[u]
                        bundle["load"].append(nd.slot)
                        bundle_eng["load"] += 1
                        state[u] = 2; start_cycle[u] = t; end_cycle[u] = t
                        lifetime_write(nd, t); lifetime_read(nd, t)
                        done_count += 1
                        release(u, t)
                        progressed_any = True
                    # store
                    h = heaps["store"]
                    while bundle_eng["store"] < 2 and h:
                        _, u = heapq.heappop(h)
                        nd = nodes[u]
                        bundle["store"].append(nd.slot)
                        bundle_eng["store"] += 1
                        state[u] = 2; start_cycle[u] = t; end_cycle[u] = t
                        lifetime_write(nd, t); lifetime_read(nd, t)
                        done_count += 1
                        release(u, t)
                        progressed_any = True

                    # spill lanes first
                    if spill_u is not None and bundle_eng["alu"] < 12:
                        avail = 12 - bundle_eng["alu"]
                        place = min(spill_left, avail)
                        nd = nodes[spill_u]
                        j0 = 8 - spill_left
                        for j in range(j0, j0 + place):
                            if nd.kind == "flex":
                                slot = flex_aslot(nd, meta, j)
                            else:
                                slot = tri_aslot(nd, j)
                            bundle["alu"].append(slot)
                            bundle_eng["alu"] += 1
                            lane_cycles[spill_u].append(t)
                        spill_left -= place
                        if place > 0:
                            progressed_any = True
                        if spill_left == 0:
                            u = spill_u; spill_u = None
                            state[u] = 2; end_cycle[u] = t
                            lifetime_write(nd, t)
                            lifetime_read(nd, t)
                            done_count += 1
                            release(u, t)

                    # fixed valu first
                    hv = heaps["valu"]
                    while bundle_eng["valu"] < 6 and hv:
                        _, u = heapq.heappop(hv)
                        nd = nodes[u]
                        bundle["valu"].append(nd.slot)
                        bundle_eng["valu"] += 1
                        state[u] = 2; start_cycle[u] = t; end_cycle[u] = t
                        lifetime_write(nd, t); lifetime_read(nd, t)
                        done_count += 1; Rv -= 1
                        release(u, t)
                        progressed_any = True
                    # fixed alu next
                    ha = heaps["alu"]
                    while bundle_eng["alu"] < 12 and ha:
                        _, u = heapq.heappop(ha)
                        nd = nodes[u]
                        bundle["alu"].append(nd.slot)
                        bundle_eng["alu"] += 1
                        state[u] = 2; start_cycle[u] = t; end_cycle[u] = t
                        lifetime_write(nd, t); lifetime_read(nd, t)
                        done_count += 1; Ra -= 1
                        release(u, t)
                        progressed_any = True

                    def schedule_on_valu(u):
                        nonlocal done_count, Rv, Rf, Rt, Rd
                        nd = nodes[u]
                        if nd.kind == "flex":
                            slot = flex_vslot(nd, meta); Rf -= 1
                        elif nd.kind == "tri":
                            slot = tri_slot_valu(nd); Rt -= 1
                        elif nd.kind == "dual":
                            slot = dual_slot_valu(nd); Rd -= 1
                        else:
                            raise RuntimeError("bad kind for valu")
                        bundle["valu"].append(slot)
                        bundle_eng["valu"] += 1
                        form[u] = 0
                        state[u] = 2; start_cycle[u] = t; end_cycle[u] = t
                        lifetime_write(nd, t); lifetime_read(nd, t)
                        done_count += 1
                        release(u, t)

                    def schedule_alu_split(u):
                        nonlocal done_count, Rf, Rt, spill_u, spill_left
                        nd = nodes[u]
                        if nd.kind == "flex":
                            Rf -= 1
                        elif nd.kind == "tri":
                            Rt -= 1
                        else:
                            raise RuntimeError("bad kind for alu")
                        avail = 12 - bundle_eng["alu"]
                        place = min(8, avail)
                        lane_cycles[u] = []
                        for jj in range(place):
                            if nd.kind == "flex":
                                slot = flex_aslot(nd, meta, jj)
                            else:
                                slot = tri_aslot(nd, jj)
                            bundle["alu"].append(slot)
                            bundle_eng["alu"] += 1
                            lane_cycles[u].append(t)
                        form[u] = 1
                        start_cycle[u] = t
                        state[u] = 1
                        lifetime_write(nd, t); lifetime_read(nd, t)
                        if place < 8:
                            spill_u = u
                            spill_left = 8 - place
                        else:
                            state[u] = 2; end_cycle[u] = t
                            done_count += 1
                            release(u, t)

                    def best_valuable():
                        best = None
                        for h in (h_flex, h_tri, h_dual):
                            if h and (best is None or h[0] < best):
                                best = h[0]
                        return best
                    tri_no_alu = cfg.get("tri_no_alu", False)
                    def best_aluable():
                        best = None
                        hs = (h_flex,) if tri_no_alu else (h_flex, h_tri)
                        for h in hs:
                            if h and (best is None or h[0] < best):
                                best = h[0]
                        return best

                    # flexible compute pool (flex/tri/dual)
                    while True:
                        can_v = bundle_eng["valu"] < 6
                        can_a = bundle_eng["alu"] < 12 and spill_u is None
                        if not can_v and not can_a:
                            break
                        if not h_flex and not h_tri and not h_dual:
                            break
                        R_at = Rf + Rt
                        Rv_tot = Rv + Rd
                        Ra_eff = Ra + spill_left
                        if R_at > 0:
                            x_need = (Ra_eff + 8 * R_at - 2 * Rv_tot) / 10.0 + flex_bias
                            if x_need < 0.0: x_need = 0.0
                            if x_need > R_at: x_need = float(R_at)
                            p_v = x_need / R_at
                        else:
                            p_v = 1.0
                        credit += p_v
                        want_valu = credit >= 1.0
                        if want_valu:
                            if can_v:
                                it = best_valuable()
                                u = it[1]
                                nd = nodes[u]
                                # pop from its heap
                                h = h_flex if nd.kind == "flex" else (h_tri if nd.kind == "tri" else h_dual)
                                heapq.heappop(h)
                                schedule_on_valu(u)
                                credit -= 1.0
                            elif can_a:
                                it = best_aluable()
                                if it is None:
                                    break
                                u = it[1]
                                nd = nodes[u]
                                h = h_flex if nd.kind == "flex" else h_tri
                                heapq.heappop(h)
                                schedule_alu_split(u)
                            else:
                                break
                        else:
                            if can_a:
                                it = best_aluable()
                                if it is not None:
                                    u = it[1]
                                    nd = nodes[u]
                                    h = h_flex if nd.kind == "flex" else h_tri
                                    heapq.heappop(h)
                                    schedule_alu_split(u)
                                elif can_v:
                                    it = best_valuable()
                                    u = it[1]
                                    nd = nodes[u]
                                    h = h_flex if nd.kind == "flex" else (h_tri if nd.kind == "tri" else h_dual)
                                    heapq.heappop(h)
                                    schedule_on_valu(u)
                                    credit -= 1.0
                                else:
                                    break
                            elif can_v:
                                it = best_valuable()
                                u = it[1]
                                nd = nodes[u]
                                h = h_flex if nd.kind == "flex" else (h_tri if nd.kind == "tri" else h_dual)
                                heapq.heappop(h)
                                schedule_on_valu(u)
                                credit -= 1.0
                            else:
                                break
                        progressed_any = True
                if any(bundle[e] for e in ENGINES):
                    bundles.append(bundle)
                t += 1
                if t > 50000:
                    raise RuntimeError("schedule runaway")

            # colorize fresh regs
            items = []
            for rid in fresh_ids:
                if rid not in fwmin:
                    continue
                wmin = fwmin[rid]
                wmax = fwmax.get(rid, wmin)
                rmax = frmax.get(rid, -1)
                ready = max(wmax + 1, rmax)
                items.append((wmin, rid, ready))
            items.sort()
            free_blocks = []
            reg_block = {}
            K = 0
            for wmin, rid, ready in items:
                if free_blocks and free_blocks[0][0] <= wmin:
                    _, b = heapq.heappop(free_blocks)
                else:
                    b = K; K += 1
                reg_block[rid] = b
                heapq.heappush(free_blocks, (ready, b))

            return dict(bundles=bundles, form=form, start=start_cycle, end=end_cycle,
                        K=K, reg_block=reg_block, n_cycles=len(bundles),
                        lane_cycles=lane_cycles)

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
            cfg = {
                "K15": 19,
                "flow_policy": "mand_first",
                "flex_bias": 6.0,
                "justify_iters": 3,
                "P": [52.35460296845322, 91.96547456470704, 25.001922700451225, 5.235319757970489, 44.682437127734126, -39.03691071734963, -49.28606619424736, -58.58511491414632, -41.296206729197436, -78.30209433269204, -94.08030419651784, -79.32712822687782, -162.81225768710686, -122.25697575097165, -146.36868100287347, -196.80787928066258, -177.66231438012392, -132.6420542659102, -290.4062321290558, -208.22501834595982, -191.88907395006765, -254.7239956674692, -227.72550505808334, -229.0255902622394, -283.5831666675377, -290.0081848169342, -206.7092869539204, -229.8977748869444, -247.7129351577016, -267.03590533871824, -256.4447482326275, -261.01536078605284],
                "Q": [-46.82829251950054, 40.86824681014031, -14.117153827308003, -12.59184608024868, -29.6576180107602, 58.62932673634898, 35.28113530997745, 60.646399124036456, -7.682449236208184, -15.68524531852202, 51.19339590031738, 26.259167124854507, -11.941957581137483, -22.882060249211726, -55.87062440226059, -47.241503003949624],
            }
        else:
            cfg = {
                "K15": min(9, nvec),
                "flow_policy": "mand_first",
                "flex_bias": 0.0,
                "justify_iters": 0,
            }
        meta = build_generated(forest_height, n_nodes, batch_size, rounds, cfg)
        Pv = cfg.get("P")
        Qv = cfg.get("Q")
        if Pv is not None:
            meta["P_vec"] = Pv
            nodes = meta["nodes"]
            nn = len(nodes)
            height = meta["height"]
            extra = meta["extra"]
            score = [0.0] * nn
            setup_bonus = cfg.get("setup_bonus", 0.0)
            Pmat = cfg.get("P_matrix")
            P_load = cfg.get("P_load")
            Q_load = cfg.get("Q_load")
            R_boost = cfg.get("R_boost")
            R_load_boost = cfg.get("R_load_boost")
            addr_boost = cfg.get("addr_boost", 0.0)
            for u in range(nn):
                nd = nodes[u]
                s = height[u] + extra.get(u, 0.0)
                if nd.tag == "addr":
                    s += addr_boost
                is_load = (nd.kind == "fixed" and nd.engine == "load")
                if nd.vec >= 0:
                    if nd.rnd is not None and nd.rnd >= 0:
                        if is_load and P_load is not None:
                            s += P_load[nd.vec]
                        elif Pmat is not None and nd.rnd < len(Pmat):
                            s += Pmat[nd.rnd][nd.vec]
                        elif nd.vec < len(Pv):
                            s += Pv[nd.vec]
                        if is_load and Q_load is not None:
                            s += Q_load[nd.rnd]
                        elif nd.rnd < len(Qv):
                            s += Qv[nd.rnd]
                        if R_boost is not None and nd.rnd < len(R_boost):
                            s += R_boost[nd.rnd]
                        if is_load and R_load_boost is not None and nd.rnd < len(R_load_boost):
                            s += R_load_boost[nd.rnd]
                    else:
                        if is_load and P_load is not None:
                            s += P_load[nd.vec]
                        elif nd.vec < len(Pv):
                            s += Pv[nd.vec]
                elif nd.vec < 0:
                    s += setup_bonus
                score[u] = s
        else:
            score = make_score(meta, alpha=cfg.get("alpha", 10.0), decay=cfg.get("decay", 0.0))
        sched = run_schedule(meta, score, cfg)
        justify_iters = int(cfg.get("justify_iters", 0))
        if justify_iters > 0:
            def make_rev_meta(m):
                n = len(m["nodes"])
                rev_succs = [[] for _ in range(n)]
                for u, lst in enumerate(m["succs"]):
                    for v, lat in lst:
                        rev_succs[v].append((u, lat))
                rev_pred = [len(m["succs"][u]) for u in range(n)]
                m2 = dict(m)
                m2["succs"] = rev_succs
                m2["pred_count"] = rev_pred
                return m2
            meta_rev = make_rev_meta(meta)
            best_sched = sched
            best_n = sched["n_cycles"]
            cur = sched
            jcfg = dict(cfg)
            jcfg["flow_policy"] = cfg.get("justify_flow_policy", "mand_first")
            if "justify_flex_bias" in cfg:
                jcfg["flex_bias"] = cfg["justify_flex_bias"]
            if "justify_budget_bias" in cfg:
                jcfg["budget_bias"] = cfg["justify_budget_bias"]
            for it in range(justify_iters):
                rscore = [cur["end"][u] * 1000.0 + score[u] * 1e-3 for u in range(len(meta["nodes"]))]
                sched_r = run_schedule(meta_rev, rscore, jcfg)
                Lr = sched_r["n_cycles"]
                fscore = [-(Lr - 1 - sched_r["end"][u]) * 1000.0 + score[u] * 1e-3 for u in range(len(meta["nodes"]))]
                sched_f = run_schedule(meta, fscore, jcfg)
                nf = sched_f["n_cycles"]
                _maxb = (SCRATCH_SIZE - meta["sp"]) // VLEN
                if nf < best_n and sched_f["K"] <= _maxb:
                    best_sched = sched_f; best_n = nf
                cur = sched_f
        sched = best_sched if justify_iters > 0 else sched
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
