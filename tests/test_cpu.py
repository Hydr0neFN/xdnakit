# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU-only tests: reference arithmetic, packing, L1 map, and every layer form in the simulator."""
import os, sys
from fractions import Fraction
import numpy as np
import pytest
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from design import pack, reference as ref, tile as T   # noqa: E402
from design.conv import LAYERS, Layer, layer_design, small    # noqa: E402
from devices import npu1 as hw                         # noqa: E402
from tests.sim import Sim, unpack_w                    # noqa: E402


def test_round_shift_matches_python_round():
    g = np.random.default_rng(0)
    for s in (0, 1, 2, 7, 20, 31):
        x = np.concatenate([g.integers(-2 ** 40, 2 ** 40, 200), np.arange(-9, 10) << max(s - 1, 0)])
        assert ref.round_shift(x, s).tolist() == [round(Fraction(int(v), 2 ** s)) for v in x]


def test_mul32_is_a_shift_per_channel():
    """M = m << d at the block shift gives the same result as m at the channel's own shift."""
    g = np.random.default_rng(1); acc = g.integers(-2 ** 24, 2 ** 24, (500, 8)); m = g.integers(2 ** 14, 2 ** 15, 8); d = np.arange(8) * 2
    a = ref.requant(acc, T.RQ_MUL32, m << d, [34])
    b = np.stack([np.clip(ref.round_shift(acc[:, c] * m[c], 34 - d[c]), -128, 127) for c in range(8)], 1)
    assert np.array_equal(a, b)


def test_conv_acc_matches_torch():
    torch = pytest.importorskip("torch"); g = np.random.default_rng(2)
    for k, st, p in ((3, 1, 1), (3, 2, 1), (1, 1, 0)):
        x, w = g.integers(-128, 128, (12, 10, 16), np.int8), g.integers(-128, 128, (24, 16, k, k), np.int8)
        t = torch.nn.functional.conv2d(torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.int32)), torch.from_numpy(w.astype(np.int32)), stride=st, padding=p)
        assert np.array_equal(ref.conv_acc(x, w, 0, st, p), t[0].permute(1, 2, 0).numpy())


def test_l1_map_and_weight_packing():
    used, free = T.check_l1(); assert used + free == hw.L1_BYTES and free >= 0
    w = np.random.default_rng(3).integers(-128, 128, (T.N, T.K), np.int8)
    assert np.array_equal(unpack_w(T.pack_w(w)), w)


def test_layers_fit_the_memory_tile():
    for s in LAYERS.values(): d = layer_design(s); assert d.l2_bytes <= hw.L2_BYTES and max(d.bds["m0"]) <= hw.MEM_BDS_PER_PARITY


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("full", list(LAYERS))
def test_layer_in_simulator(full, seed):
    """Same channel counts, kernel and stride as the real layer; smaller grid with an odd tile count per column."""
    f = LAYERS[full]; s = small(f) if seed % 2 == 0 else Layer(full, f.k, f.stride, f.pad, f.ci, f.co, 48, 16)
    x, w, y, _ = pack.test_layer(s, (T.RQ_SHIFT8, T.RQ_MUL16, T.RQ_MUL32, T.RQ_FAST16)[seed], relu=seed == 1, seed=seed)
    out = np.zeros(s.y_bytes, np.int8)
    Sim(layer_design(s), {"x": x.reshape(-1), "w": w.view(np.int8), "y": out}, seed).run()
    assert np.array_equal(out.reshape(y.shape), y)


def test_simulator_finds_faults():
    """A wrong stride gives wrong data; a join BD that starts too early or a lost token is found too."""
    s = small(LAYERS["res3_3x3"]); x, w, y, sat = pack.test_layer(s, T.RQ_MUL16); assert 0.0 < sat < 0.9
    def bad(edit):
        d = layer_design(s); edit(d); out = np.zeros(s.y_bytes, np.int8)
        try: Sim(d, {"x": x.reshape(-1), "w": w.view(np.int8), "y": out}).run()
        except RuntimeError: return True
        return not np.array_equal(out.reshape(y.shape), y)
    assert not bad(lambda d: None)
    def stride(d): b = d.chans["m0", "MM2S", 0][0]; b.dims = [(n, 256 if t == 128 else t) for n, t in b.dims]
    def early(d):
        for b in d.chans["m0", "MM2S", 5]: b.acq = (b.acq[0], 1)
    def token(d): d.chans["m0", "MM2S", 2][0].rel = ("wc0_0", 1)
    assert bad(stride) and bad(early) and bad(token)


def test_timer_reads_have_the_bus_enabled():
    """Every design whose kernel reads a tile register must enable the core processor bus (else the core hangs)."""
    from design.build import BENCH_DESIGNS, DESIGNS
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for n, f in {**DESIGNS, **BENCH_DESIGNS}.items():
        src = open(f"{root}/kernels/aie2/{'conv_bench.cc' if n in BENCH_DESIGNS else 'conv_i8.cc'}").read()
        reads = "read_tm" in src or "conv_bench" in f().text()
        t = f().text()                                       # 1.3.4: attribute; 1.5.0: an arith.constant operand
        assert not reads or f"address = {hw.CORE_PROCESSOR_BUS:#x}" in t or f"arith.constant {hw.CORE_PROCESSOR_BUS} : i32" in t, n


def test_hardware_designs_never_read_the_timer():
    """The designs that run_tests.sh puts on the NPU: no tile register reads, no register writes (time on the host)."""
    from design.build import DESIGNS
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert "read_tm" not in open(f"{root}/kernels/aie2/conv_i8.cc").read()
    for n, f in DESIGNS.items():
        d = f(); t = d.text()
        if getattr(d, "rt", None):                                        # design/rt.py: writes only to memory-tile registers
            import re
            adr = [int(a) for a in re.findall(r"write32 \{address = (\d+)", t)]
            cst = dict(re.findall(r"(%nv\d+) = arith.constant (-?\d+) : i32", t))          # 1.5.0: SSA operands
            adr += [int(cst[a]) for a in re.findall(r"write32\((%nv\d+),", t)]
            assert "conv_bench" not in t and all((a >> hw.ROW_SHIFT) & 0x1F == hw.ROW_MEM for a in adr), n
            continue
        assert "conv_bench" not in t and "maskwrite32" not in t and "write32" not in t, n


def test_every_s2mm_transfer_has_its_own_wait():
    """npu1 gives each shim S2MM transfer a completion token; one wait per token, else later runs hang (docs/dma-rules.md)."""
    from design.build import DESIGNS
    for n, f in DESIGNS.items():
        if "onewait" in n: continue                                       # the probe that keeps the old, hanging form
        d = f()
        if getattr(d, "rt", None):
            for ph in d.rt:
                outs = [x[1] for x in ph["xfers"] if d.shims[x[1]][1] == "S2MM"]
                assert sorted(outs) == sorted(ph["waits"]), (n, ph["name"])
            continue
        _, xfers, waits = d.seq
        for sym in {x[1] for x in xfers if d.shims[x[1]][1] == "S2MM"}:
            assert sum(x[1] == sym for x in xfers) == waits.count(sym), (n, sym)
            assert all(x[6] for x in xfers if x[1] == sym), (n, sym)
    s = small(LAYERS["res3_3x3"])
    assert s.tx * s.ty % 2 == 1                                           # the duplicated last tile needs a second transfer
    d = layer_design(s)
    try: d.sequence(*d.seq[:2], d.seq[2][:1]); raised = False           # two S2MM transfers, one wait
    except ValueError: raised = True
    assert raised


# ---------------------------------------------------------------- engine core (design/graph.py, design/rt.py)
GRAPHS_SMALL = ["rt_3x3_small", "rt_3x3_s2_small", "rt_reduce_small", "rt_reduce256_small", "rt_expand_small",
                "rt_shortcut_small", "rt_chain2_small", "res3_block_small", "res3_down_small", "rt_3x3_small_x2",
                "rt_cast_small", "rt_3x3_bf16_small", "rt_expand_bf16_small", "res3_block_bf16_small", "res3_down_bf16_small",
                "mix_block_small", "bbt160_small", "bbt160", "bbt320", "bbt160h"]   # Ph2c: 4-column forms with Pass.cpl, sum pooling


@pytest.mark.parametrize("name", GRAPHS_SMALL)
def test_graph_in_simulator(name):
    from design import graph as G
    base = name[:-3] if name.endswith("_x2") else name
    g = G.load(base); t, p, sz = G.plan(g); val, prm = G.test_model(g, 1)
    a, w, want = G.host_buffers(g, t, p, sz, val, prm); y = np.zeros(sz["y"], np.int8)
    Sim(G.design(name), {"a": a, "w": w, "y": y}, 2).run()
    bad, det = G.check(g, t, a, y, val, prm)                  # int8: exact; bf16: cosine / max-abs-rel per layer (Ph1g)
    assert bad == 0, det


def test_bf16_weight_packing_and_rounding():
    w = T.bf16_round(np.random.default_rng(4).standard_normal((T.N, T.KB16)))
    assert np.array_equal(T.unpack_w_bf16(T.pack_w_bf16(w)), w)
    x = np.array([1.0, 1 + 2 ** -8, 1 + 3 * 2 ** -8, -2.5], np.float32)   # ties go to the even mantissa
    assert np.array_equal(T.bf16_round(x), np.array([1.0, 1.0, 1 + 2 ** -6, -2.5], np.float32))


def test_bf16_reference_matches_torch():
    torch = pytest.importorskip("torch"); g = np.random.default_rng(5)
    from design import graph as G
    for k, st, p in ((3, 1, 1), (3, 2, 1), (1, 1, 0), (2, 2, 0)):
        x, w = T.bf16_round(g.standard_normal((12, 10, 64))), T.bf16_round(g.standard_normal((32, 64, k, k)) / 8)
        b = (0.1 * g.standard_normal(32)).astype(np.float32)
        L = dict(k=k, s=st, pad=p, relu=True); mine = G.bf16_layer_ref(L, x, dict(w=w, bias=b))
        t = torch.nn.functional.conv2d(torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).to(torch.bfloat16),
                                       torch.from_numpy(w).to(torch.bfloat16), torch.from_numpy(b).to(torch.bfloat16), stride=st, padding=p)
        t = torch.relu(t)[0].permute(1, 2, 0).float().numpy()
        # torch rounds the bias to bf16 and may sum in another order: one bf16 ulp apart at most
        assert np.abs(mine - t).max() <= 2 ** -7 * np.abs(mine).max() and G.metrics(t, mine)["cos"] >= 0.9999


def test_planner_never_overlaps_a_layer_input_and_output():
    """Found by the simulator: x (last read by layer 2) and sc (written by layer 2) shared bytes."""
    from design import graph as G
    for n in ("res3_block", "res3_down"):
        g = G.load(n); t, _, _ = G.plan(g)
        for L in g["layers"]:
            for i in (L["in"], L.get("res")):
                if not i: continue
                a, b = t[i], t[L["out"]]
                assert a.bo != b.bo or a.off + a.bytes <= b.off or b.off + b.bytes <= a.off, (n, L["name"])


def test_memory_tile_start_queue_keeps_the_whole_bd_id():
    """npu.push_queue cut memory-tile BD ids to 4 bits (a hang); design/rt.py writes the queue register itself."""
    from design import graph as G, toolchain
    txt = G.design("rt_3x3_small").text()
    if toolchain.MEM_TASKS: assert "aiex.dma_configure_task" in txt and "aiex.npu.write32" not in txt   # >= 1.5.0
    elif toolchain.PUSH_QUEUE_DIRECT: assert "push_queue" not in txt and "aiex.npu.write32" in txt
    else: assert "push_queue(0, 1, S2MM : 1)" in txt and "aiex.npu.write32" not in txt   # >= 1.4.0 (BD parity: insts_tokens.py)


def test_maxpool_pairs_of_taps_equal_3x3_s2_maxpool():
    from design import pool
    g = np.random.default_rng(3)
    for shape in ((32, 96, T.N), (64, 16, T.N)):
        x = g.integers(-128, 128, shape, np.int8)
        for relu in (False, True):
            A, W, Y = pool.maxpool_tiles(x, relu=relu)
            assert len(A) == 6 * len(Y) and np.array_equal(pool.kernel_model(A, W), Y)
            assert np.array_equal(Y.reshape(shape[0] // 32, shape[1] // 8, 16, 4, T.N).transpose(0, 2, 1, 3, 4).reshape(
                shape[0] // 2, shape[1] // 2, T.N), pool.maxpool_ref(x, relu))


# ---------------------------------------------------------------- Ph2a: ResNet-50vd backbone (design/backbone.py)
def test_backbone_plan_fits_and_covers():
    """Every pass of the whole docling backbone fits the memory tile and the BD / lock limits, the column rectangles of
    each layer cover its output, the weight BO matches the passes, and every model conv is in the graph."""
    from design import backbone as B, graph as G
    from design.rt import assign_bds, mem_tasks
    g = G.load("bb640"); t, p, sz = G.plan(g); cov = {}
    for s in p:
        assign_bds(mem_tasks(s)[0])
        for c, (y0, x0) in enumerate(s.org):                   # Ph2c: each column writes its own plane (Pass.cpl)
            m = cov.setdefault((s.layer, s.colplane(c)), np.zeros((s.h, s.v), bool)); m[y0:y0 + s.ny * s.th, x0:x0 + s.nx * s.tv] = True
    assert all(m.all() for m in cov.values()) and sz["w"] == sum(s.w_total for s in p)
    assert set(cov) == {(d["name"], q) for d in g["layers"] for q in range(t[d["out"]].planes)}
    assert any(s.cpl for s in p) and any(s.pool == "sum" for s in p)
    L, _ = B.model(640)
    assert {l["name"] for l in L} == {d["src"] for d in g["layers"]}
    assert sum(len(G.groups(p, [f"g{i}of8"])) for i in range(8)) == len(p)


def test_backbone_pieces_match_torch():
    """im2col + reshaped stem weights = the 3x3 s2 stem conv; W/4 on a 2x2 s2 conv = AvgPool2d(2, 2) + 1x1; max pooling
    with a zero halo = torch max pooling on ReLU outputs; layer_params chunks put the weights back together."""
    torch = pytest.importorskip("torch"); F = torch.nn.functional; g = np.random.default_rng(6)
    from design import backbone as B, graph as G
    nchw = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)[None]))
    x = g.random((16, 24, 3)).astype(np.float32); w = g.standard_normal((32, 3, 3, 3)).astype(np.float32)
    ref = F.conv2d(nchw(x), torch.from_numpy(w), stride=2, padding=1)[0].permute(1, 2, 0).numpy()
    assert np.allclose(B.im2col(x)[..., :27] @ w.transpose(0, 2, 3, 1).reshape(32, 27).T, ref, atol=1e-4)
    x = g.standard_normal((8, 12, 16)).astype(np.float32); w = g.standard_normal((5, 16)).astype(np.float32)
    a = F.conv2d(F.avg_pool2d(nchw(x), 2, 2), torch.from_numpy(w)[:, :, None, None])[0].permute(1, 2, 0).numpy()
    assert np.allclose(a, G.ref.conv_f(x, np.repeat(np.repeat(w[:, :, None, None] / 4, 2, 2), 2, 3), np.zeros(5), 2, 0), atol=1e-4)
    x = np.maximum(g.standard_normal((10, 14, 8)), 0).astype(np.float32)
    assert np.array_equal(G.maxpool_zero(x, 3, 2, 1), F.max_pool2d(nchw(x), 3, 2, 1)[0].permute(1, 2, 0).numpy())
    x = g.standard_normal((8, 12, 16)).astype(np.float32)     # Ph2c: 2x2 sum pooling = 4 x AvgPool2d(2, 2)
    assert np.allclose(G.sumpool(x, 2, 2), 4 * F.avg_pool2d(nchw(x), 2, 2)[0].permute(1, 2, 0).numpy(), atol=1e-5)
    gr = G.load("bbt160"); L, _ = B.model(160, (1, 1)); fold = {}
    for l in L:
        if l["kind"] in B.POOLS: continue
        ci, k = (3, 3) if l["kind"] == "im2col" else (l["cin"], 1 if l["kind"] == "avgconv" else l["k"])
        fold[l["name"]] = (g.standard_normal((l["cout"], ci, k, k)).astype(np.float32), g.standard_normal(l["cout"]).astype(np.float32))
    P = B.layer_params(gr, fold)
    for n, (w, b) in fold.items():
        ds = [d for d in gr["layers"] if d["src"] == n]
        W = np.concatenate([P[d["name"]]["w"] for d in ds], 1); bias = sum(P[d["name"]]["bias"] for d in ds)
        if n == "stem0": w = w.transpose(0, 2, 3, 1).reshape(w.shape[0], 27, 1, 1)
        if ds[0]["k"] == 2: w = np.repeat(np.repeat(w / 4, 2, 2), 2, 3)
        if ds[0].get("wscale"): w = w * np.float32(ds[0]["wscale"])
        assert np.array_equal(W[:w.shape[0], :w.shape[1]], T.bf16_round(w)) and not W[w.shape[0]:].any() and not W[:, w.shape[1]:].any(), n
        assert np.array_equal(bias[:b.size], b) and not bias[b.size:].any(), n

# ---------------------------------------------------------------- Ph3: delta programming (variant dl, design/rt.py)
DL_GRAPHS = ["bbt160", "bbt320", "bbt160h", "res3_block_bf16_small", "mix_block_small", "bbt160hw_small", "bbt160__wc"]


@pytest.mark.parametrize("name", DL_GRAPHS)
def test_delta_programming_in_simulator(name):
    """Variant dl: the same results as the full programming; the simulator keeps the memory-tile locks across passes, so
    a lock the sequence leaves out must already hold the value the pass wants."""
    from design import graph as G
    g = G.load(name); t, p, sz = G.plan(g); val, prm = G.test_model(g, 1)
    a, w, want = G.host_buffers(g, t, p, sz, val, prm); y = np.zeros(sz["y"], np.int8)
    d = G.design(name + ("_dl" if "__" in name else "__dl")); assert d.dl_stat[0] < d.dl_stat[1] or len(p) == 1
    Sim(d, {"a": a, "w": w, "y": y}, 2).run()
    bad, det = G.check(g, t, a, y, val, prm)
    assert bad == 0, det


@pytest.mark.parametrize("name", ["bbt160", "bbt160h", "bb640__g0of8", "bb640__g3of8"])
def test_delta_programming_bd_model(name):
    """Replay the skip decisions against a model of the memory-tile BD registers: a BD that is not rewritten holds the
    wanted content and its iteration counter is at 0; a task leaves the counter at (executions mod slots)."""
    from design import graph as G
    from design.rt import assign_bds, bd_sig, bd_skip, lock_end, mem_tasks
    g = G.load(name); t, p, sz = G.plan(g); p = G.groups(p, g["var"]); mem, state, lk = {}, {}, {}
    for s in p:
        bds, _ = assign_bds(mem_tasks(s)[0]); skip = bd_skip(bds, state)
        for ts in bds.values():
            for ids, chain, rep in ts:
                for j, b in enumerate(chain):
                    sig = bd_sig(b, ids[j], ids[j + 1] if j + 1 < len(chain) else None)
                    if ids[j] not in skip: mem[ids[j]] = (sig, 0)
                    assert mem[ids[j]] == (sig, 0), (s.name, ids[j])
        for ts in bds.values():
            for ids, chain, rep in ts:
                for j, b in enumerate(chain):
                    sig, cur = mem[ids[j]]; mem[ids[j]] = (sig, (cur + rep + 1) % b.it[0] if b.it else 0)
        locks = mem_tasks(s)[1]; end = lock_end(locks, bds)
        assert all(v >= 0 for v in end.values())
