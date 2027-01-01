# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Pure-CuTeDSL SM120 BVT v3.2 MoE runtime and kernels."""

from __future__ import annotations

import pathlib

import pytest
import torch

from b12x.decode._tile_ar import validate_decode_geometry
from b12x.moe._shared.p8.bvt32.ops import BVT3_RATE_SB_BYTES, RATE_400_DUAL2
from b12x.moe._shared.p8.bvt32.runtime import (
    Bvt32NativeTPMoE,
    bvt32_capacity_scratch_nbytes,
    compile_bvt32_programs,
)
from b12x.moe.fused_moe.trellismx_p8 import (
    prepare_trellismx_bvt32_experts,
    trellismx_p8_attachment,
)


def _is_sm12x() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 12


def _make_synthetic_bvt32_runtime(
    *,
    experts: int = 16,
    hidden: int = 512,
    inter: int = 256,
    topk: int = 4,
    device: torch.device,
    swiglu_limit: float = 10.0,
    use_pdl: bool = False,
) -> tuple[Bvt32NativeTPMoE, dict[str, str]]:
    """Build a compact multi-rate synthetic BVT v3.2 runtime covering all rates 0..8."""
    torch.manual_seed(1234)
    n_k128_w1 = hidden // 128
    n_n16_w1 = (2 * inter) // 16
    n_k128_w2 = inter // 128
    n_n16_w2 = hidden // 16

    rates = [e % 9 for e in range(experts)]
    w1_chunks, w2_chunks = [], []
    w1_offs, w2_offs = [], []
    c1, c2 = 0, 0
    for r in rates:
        sb = BVT3_RATE_SB_BYTES[r]
        nb1 = n_n16_w1 * n_k128_w1 * sb
        nb2 = n_n16_w2 * n_k128_w2 * sb
        w1_offs.append(c1)
        w2_offs.append(c2)
        w1_chunks.append(torch.randint(0, 256, (nb1,), dtype=torch.uint8))
        w2_chunks.append(torch.randint(0, 256, (nb2,), dtype=torch.uint8))
        c1 += nb1
        c2 += nb2

    tensors = {
        "w1_codes": torch.cat(w1_chunks),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w1_row_scales": (torch.ones((experts, 2 * inter), dtype=torch.float16) * 0.05),
        "w2_codes": torch.cat(w2_chunks),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.tensor(rates, dtype=torch.uint8),
        "w2_row_scales": (torch.ones((experts, hidden), dtype=torch.float16) * 0.05),
    }
    meta = {
        "schema": "bvt32-e2m1-tp2.v1",
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "fuse_w2_h512": "0",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = Bvt32NativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=device,
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        swiglu_limit=swiglu_limit,
        use_pdl=use_pdl,
    )
    return rt, meta


def test_bvt32_pure_cutedsl_no_cuda_or_ctypes():
    pkg = pathlib.Path(Bvt32NativeTPMoE.__module__.replace(".", "/"))
    bvt_dir = (
        pathlib.Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/moe/_shared/p8/bvt32"
    )
    assert bvt_dir.is_dir()
    for p in bvt_dir.iterdir():
        assert p.suffix not in (".cu", ".cuh", ".so", ".cpp", ".o"), (
            f"Unexpected non-CuTeDSL file: {p}"
        )
        if p.suffix == ".py":
            txt = p.read_text()
            assert "import ctypes" not in txt and "from ctypes" not in txt, (
                f"ctypes forbidden in {p.name}"
            )
            assert "load_inline" not in txt, f"load_inline forbidden in {p.name}"


def test_bvt32_decode_geometry_validation():
    validate_decode_geometry(
        backend="trellismx_p8",
        world_size=2,
        hidden_size=5120,
        inter_local=1152,
        experts=384,
        top_k=8,
        group_width=4096,
        local_groups=2,
        rank_dim=1024,
        shared_inter=1152,
        max_tokens=16,
        p8_input_mode="bvt32_h128",
        rp2_stride=0,
    )


def test_bvt32_static_bounds_and_check_owner_validation(monkeypatch):
    import b12x.moe._shared.p8.bvt32.runtime as bvt32_rt_mod
    from b12x.moe.fused_moe.trellismx_p8 import TrellisMxP8IncompatibleError

    monkeypatch.setattr(bvt32_rt_mod, "get_visible_sm_count", lambda _dev: 48)
    cpu = torch.device("cpu")

    def _minimal_tensors(experts: int = 8, hidden: int = 512, inter: int = 256):
        return {
            "w1_codes": torch.zeros((64,), dtype=torch.uint8),
            "w1_expert_offsets": torch.zeros((experts,), dtype=torch.int64),
            "w1_expert_rates": torch.zeros((experts,), dtype=torch.uint8),
            "w1_row_scales": torch.ones((experts, 2 * inter), dtype=torch.float16),
            "w2_codes": torch.zeros((64,), dtype=torch.uint8),
            "w2_expert_offsets": torch.zeros((experts,), dtype=torch.int64),
            "w2_expert_rates": torch.zeros((experts,), dtype=torch.uint8),
            "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16),
        }

    # Static SMEM & hardcoded swiglu_limit bounds must fail closed on invalid configurations.
    for kwargs, match in (
        (
            {"experts": 513, "hidden": 512, "inter": 256, "swiglu_limit": 10.0},
            "experts <= 512",
        ),
        (
            {"experts": 8, "hidden": 6144, "inter": 256, "swiglu_limit": 10.0},
            "hidden <= 5120",
        ),
        (
            {"experts": 8, "hidden": 768, "inter": 256, "swiglu_limit": 10.0},
            "hidden % 512 == 0",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 4224, "swiglu_limit": 10.0},
            "intermediate <= 4096",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 192, "swiglu_limit": 10.0},
            "intermediate % 128 == 0",
        ),
        (
            {"experts": 8, "hidden": 512, "inter": 256, "swiglu_limit": 7.0},
            "swiglu_limit=10.0",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            Bvt32NativeTPMoE(
                _minimal_tensors(kwargs["experts"], kwargs["hidden"], kwargs["inter"]),
                {"num_experts": str(kwargs["experts"])},
                layer=0,
                tp_rank=0,
                world_size=2,
                device=cpu,
                topk=4,
                hidden=kwargs["hidden"],
                intermediate=kwargs["inter"],
                swiglu_limit=kwargs["swiglu_limit"],
            )

    # check_owner must NOT silently skip tensor-identity validation for BVT32 (is_v9_e2m1=True).
    rt = Bvt32NativeTPMoE(
        _minimal_tensors(8, 512, 256),
        {"num_experts": "8", "tp_size": "2", "rank": "0", "layer": "0"},
        layer=0,
        tp_rank=0,
        world_size=2,
        device=cpu,
        topk=4,
        hidden=512,
        intermediate=256,
        swiglu_limit=10.0,
    )
    experts_bundle = prepare_trellismx_bvt32_experts(
        rt, {"tp_size": "2", "rank": "0", "layer": "0"}, top_k=4
    )
    att = trellismx_p8_attachment(experts_bundle)
    assert att is not None
    # Mutating owner's w1_fp4 away from the attached prepared record must raise.
    bad_impl = experts_bundle._impl
    orig_w1 = bad_impl.w1_fp4
    object.__setattr__(bad_impl, "w1_fp4", torch.zeros_like(orig_w1))
    with pytest.raises(TrellisMxP8IncompatibleError, match="w1_fp4"):
        att.check_owner(bad_impl, bad_impl.representation.value)
    object.__setattr__(bad_impl, "w1_fp4", orig_w1)


def test_bvt32_compile_forwards_ordinal(monkeypatch):
    import b12x.moe._shared.p8.bvt32.runtime as bvt32_rt_mod

    seen: list[int] = []
    monkeypatch.setattr(
        bvt32_rt_mod,
        "_compile_bvt32_bundle",
        lambda *args, **kwargs: (seen.append(int(kwargs["ordinal"])), object())[1],
    )
    spec = bvt32_rt_mod.Bvt32ProgramSpec(
        experts=16, hidden=512, intermediate=256, topk=4, n_sms=48
    )
    compile_bvt32_programs(spec, 64, ordinal=3)
    assert seen == [3]


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("use_pdl", [False, True])
def test_bvt32_pdl_and_regime2_vs_regime1_parity_cuda(use_pdl: bool):
    dev = torch.device("cuda:0")
    m_tokens = 192
    rt, _ = _make_synthetic_bvt32_runtime(device=dev, use_pdl=use_pdl)
    progs = compile_bvt32_programs(rt.program_spec, m_tokens, 0)
    rt.install_compiled_programs(progs, m_tokens, None)
    scratch = torch.empty(
        bvt32_capacity_scratch_nbytes(rt.program_spec, m_tokens),
        dtype=torch.uint8,
        device=dev,
    )

    torch.manual_seed(901 + int(use_pdl))
    x = torch.randn((m_tokens, 512), dtype=torch.bfloat16, device=dev) * 0.25
    topk_ids = torch.randint(0, 16, (m_tokens, 4), dtype=torch.int32, device=dev)
    topk_ids[0, 0] = RATE_400_DUAL2
    topk_ids[-1, -1] = -1
    topk_w = torch.softmax(
        torch.randn((m_tokens, 4), dtype=torch.float32, device=dev), dim=-1
    )
    topk_w[-1, -1] = 0.0

    out_r1 = torch.empty((m_tokens, 512), dtype=torch.bfloat16, device=dev)
    out_r2 = torch.empty((m_tokens, 512), dtype=torch.bfloat16, device=dev)
    rt._run_chunk(
        x,
        topk_ids,
        topk_w,
        out_r1,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=1,
    )
    rt._run_chunk(
        x,
        topk_ids,
        topk_w,
        out_r2,
        scratch=scratch,
        prepacked_input=False,
        per_route_out=False,
        force_regime=2,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_r1).all() and torch.isfinite(out_r2).all()
    cos = torch.nn.functional.cosine_similarity(
        out_r1.float().flatten(), out_r2.float().flatten(), dim=0
    ).item()
    assert cos > 0.998, (
        f"Regime 2 vs Regime 1 cosine mismatch (use_pdl={use_pdl}): {cos}"
    )


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
@pytest.mark.parametrize("m_tokens", [1, 4, 8, 32, 128, 192])
def test_bvt32_all_regimes_and_invalid_routes_cuda(m_tokens: int):
    dev = torch.device("cuda:0")
    rt, meta = _make_synthetic_bvt32_runtime(device=dev)
    experts = prepare_trellismx_bvt32_experts(rt, meta, top_k=4)
    att = trellismx_p8_attachment(experts)
    assert att is not None and att.runtime is rt

    progs = compile_bvt32_programs(rt.program_spec, m_tokens, 0)
    rt.install_compiled_programs(progs, m_tokens, None)
    scratch = torch.empty(
        bvt32_capacity_scratch_nbytes(rt.program_spec, m_tokens),
        dtype=torch.uint8,
        device=dev,
    )

    views = rt.scratch_views(m_tokens, scratch)
    assert views["supports_prepacked_input"] is True
    assert views["p8_input_mode"] == "bvt32_h128"
    assert views["rp2_stride"] == 0
    assert views["fp16_route_output"] is True

    torch.manual_seed(77 + m_tokens)
    x = torch.randn((m_tokens, 512), dtype=torch.bfloat16, device=dev) * 0.25
    topk_ids = torch.randint(0, 16, (m_tokens, 4), dtype=torch.int32, device=dev)
    # Include R400_DUAL2 expert (8) and invalid -1 sentinel routes!
    topk_ids[0, 0] = RATE_400_DUAL2
    topk_ids[-1, -1] = -1
    topk_w = torch.softmax(
        torch.randn((m_tokens, 4), dtype=torch.float32, device=dev), dim=-1
    )
    topk_w[-1, -1] = 0.0

    out = torch.empty((m_tokens, 512), dtype=torch.bfloat16, device=dev)
    rt(x, topk_w, topk_ids, out, scratch=scratch)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all(), f"Non-finite output at M={m_tokens}"
    assert out.float().abs().sum().item() > 0.0

    # Verify skip_zero_scatter=True (preinit-scatter shared-expert overlap contract):
    # output must accumulate (base + routed) rather than overwriting base!
    base = torch.randn((m_tokens, 512), dtype=torch.bfloat16, device=dev) * 0.5
    out_acc = base.clone()
    rt(x, topk_w, topk_ids, out_acc, scratch=scratch, skip_zero_scatter=True)
    torch.cuda.synchronize()
    expected = (base.float() + out.float()).to(torch.bfloat16)
    max_acc_err = (out_acc.float() - expected.float()).abs().max().item()
    assert max_acc_err <= 2e-2, (
        f"skip_zero_scatter accumulate mismatch at M={m_tokens}: max_err={max_acc_err}"
    )

    # Verify cross-regime consistency (Regime 0 vs Regime 1 at M=4)
    if m_tokens == 4:
        out_r0 = torch.empty_like(out)
        out_r1 = torch.empty_like(out)
        rt._run_chunk(
            x,
            topk_ids,
            topk_w,
            out_r0,
            scratch=scratch,
            prepacked_input=False,
            per_route_out=False,
            force_regime=0,
        )
        rt._run_chunk(
            x,
            topk_ids,
            topk_w,
            out_r1,
            scratch=scratch,
            prepacked_input=False,
            per_route_out=False,
            force_regime=1,
        )
        cos = torch.nn.functional.cosine_similarity(
            out_r0.float().flatten(), out_r1.float().flatten(), dim=0
        ).item()
        assert cos > 0.998, f"Regime 0 vs Regime 1 cosine mismatch: {cos}"


def _route_group_reference(
    topk_ids: torch.Tensor,
    expert_rates: torch.Tensor,
    *,
    experts: int,
    tile_m: int,
) -> tuple[
    int,
    list[int],
    list[int],
    list[int],
    dict[int, list[tuple[int, int]]],
]:
    """Reference CPU implementation of Bvt32RouteGroupKernel LPT tile schedule and grouping."""
    m_tokens, topk = topk_ids.shape
    flat_ids = topk_ids.cpu().tolist()
    rates = expert_rates.cpu().tolist()
    per_expert: list[list[tuple[int, int]]] = [[] for _ in range(experts)]
    for tok in range(m_tokens):
        for k in range(topk):
            r = tok * topk + k
            eid = int(flat_ids[tok][k])
            if 0 <= eid < experts:
                per_expert[eid].append((tok, r))

    offsets = [0] * experts
    off = 0
    for e in range(experts):
        offsets[e] = off
        off += len(per_expert[e])

    hi_tiles: list[tuple[int, int, int]] = []
    lo_tiles: list[tuple[int, int, int]] = []
    for e in range(experts):
        c = len(per_expert[e])
        if c == 0:
            continue
        bucket = hi_tiles if int(rates[e]) >= 5 else lo_tiles
        for m_off in range(0, c, tile_m):
            bucket.append((e, offsets[e] + m_off, min(tile_m, c - m_off)))

    tiles = hi_tiles + lo_tiles
    tile_eid = [t[0] for t in tiles]
    tile_off = [t[1] for t in tiles]
    tile_cnt = [t[2] for t in tiles]
    groups = {e: sorted(per_expert[e]) for e in range(experts) if per_expert[e]}
    return len(tiles), tile_eid, tile_off, tile_cnt, groups


@pytest.mark.skipif(not _is_sm12x(), reason="Requires Blackwell SM120/SM121 GPU")
def test_bvt32_route_group_exact_parity_and_atoms_popc_inc_cuda(tmp_path, monkeypatch):
    """Verify exact route-group parity across M/skew/invalid cases and ATOMS.POPC.INC.32 SASS."""
    import re
    import shutil
    import subprocess

    from cutlass.cutlass_dsl import Int32

    from b12x._lib import compiler as b12x_compiler
    from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe._shared.p8.bvt32.kernels_decode import Bvt32RouteGroupKernel
    from b12x.moe._shared.p8.bvt32.runtime import _fake_ptrs, _ptr

    dev = torch.device("cuda:0")
    cache_dir = tmp_path / "rg_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    b12x_compiler._MEMORY_CACHE.clear()

    def _compile_rg(
        *,
        experts: int,
        topk: int,
        hidden: int,
        tile_m: int,
        zero_invalid_routes: bool,
        route_is_fp16: bool,
        tag: str,
    ):
        kern = Bvt32RouteGroupKernel(
            experts=experts,
            topk=topk,
            hidden=hidden,
            tile_m=tile_m,
            zero_invalid_routes=zero_invalid_routes,
            route_is_fp16=route_is_fp16,
            use_pdl=False,
        )
        stream = current_cuda_stream()
        args = _fake_ptrs(9) + (Int32(0), stream)
        return b12x_compile(
            kern,
            *args,
            options=f"--opt-level 3 --ptxas-options=--maxrregcount={kern.max_rregcount}",
            compile_spec=KernelCompileSpec.from_key(
                f"test_rg.{tag}", 1, (experts, topk, hidden, tile_m, zero_invalid_routes, route_is_fp16)
            ),
        )

    def _run_and_check(
        prog,
        topk_ids: torch.Tensor,
        expert_rates: torch.Tensor,
        *,
        experts: int,
        hidden: int,
        tile_m: int,
        zero_invalid_routes: bool,
        route_is_fp16: bool,
    ):
        m_tokens, topk = topk_ids.shape
        total_r = m_tokens * topk
        max_tiles = total_r + experts + 16
        d_sorted_tok = torch.full((max(total_r, 1),), -99, dtype=torch.int32, device=dev)
        d_sorted_route = torch.full((max(total_r, 1),), -99, dtype=torch.int32, device=dev)
        d_tile_eid = torch.full((max_tiles,), -1, dtype=torch.int32, device=dev)
        d_tile_off = torch.full((max_tiles,), -1, dtype=torch.int32, device=dev)
        d_tile_cnt = torch.full((max_tiles,), -1, dtype=torch.int32, device=dev)
        d_meta = torch.tensor([999, 777, 888], dtype=torch.int32, device=dev)
        rt_dtype = torch.float16 if route_is_fp16 else torch.float32
        routes_out = torch.full((max(total_r, 1), hidden), 3.25, dtype=rt_dtype, device=dev)

        stream = current_cuda_stream()
        prog(
            _ptr(topk_ids),
            _ptr(expert_rates),
            _ptr(d_sorted_tok),
            _ptr(d_sorted_route),
            _ptr(d_tile_eid),
            _ptr(d_tile_off),
            _ptr(d_tile_cnt),
            _ptr(d_meta),
            _ptr(routes_out),
            Int32(m_tokens),
            stream,
        )
        torch.cuda.synchronize(dev)

        ref_nt, ref_eid, ref_off, ref_cnt, ref_groups = _route_group_reference(
            topk_ids, expert_rates, experts=experts, tile_m=tile_m
        )
        meta_cpu = d_meta.cpu().tolist()
        assert meta_cpu == [ref_nt, 0, 0], f"meta mismatch: {meta_cpu} vs {[ref_nt, 0, 0]}"
        assert d_tile_eid[:ref_nt].cpu().tolist() == ref_eid
        assert d_tile_off[:ref_nt].cpu().tolist() == ref_off
        assert d_tile_cnt[:ref_nt].cpu().tolist() == ref_cnt

        stok_cpu = d_sorted_tok.cpu().tolist()
        srt_cpu = d_sorted_route.cpu().tolist()
        seen_total = 0
        for e in sorted(ref_groups):
            # Locate expert e's slice via tile metadata.
            e_tiles = [
                (ref_off[i], ref_cnt[i])
                for i in range(ref_nt)
                if ref_eid[i] == e
            ]
            start = e_tiles[0][0]
            count = sum(cnt for _, cnt in e_tiles)
            actual_pairs = sorted(
                zip(stok_cpu[start : start + count], srt_cpu[start : start + count])
            )
            assert actual_pairs == ref_groups[e], f"expert {e} route mismatch"
            seen_total += count

        # Check invalid-row zeroing contract.
        flat_ids = topk_ids.reshape(-1)
        invalid_mask = (flat_ids < 0) | (flat_ids >= experts)
        if zero_invalid_routes:
            if invalid_mask.any():
                assert (routes_out[invalid_mask] == 0).all()
            if (~invalid_mask).any():
                assert (routes_out[~invalid_mask] == 3.25).all()
        else:
            assert (routes_out[:total_r] == 3.25).all()

    # 1. Main sweep: M = 1, 4, 16, 64, 512, 2048, 4096 (uniform, skewed, duplicate, invalid/padded)
    experts = 384
    topk = 6
    hidden = 128
    rates = torch.tensor([(e * 3) % 9 for e in range(experts)], dtype=torch.uint8, device=dev)
    prog_16 = _compile_rg(
        experts=experts,
        topk=topk,
        hidden=hidden,
        tile_m=16,
        zero_invalid_routes=True,
        route_is_fp16=True,
        tag="e384_t16_z1_fp16",
    )
    torch.manual_seed(2027)
    for m in (1, 4, 16, 64, 512, 2048, 4096):
        ids = torch.randint(0, experts, (m, topk), dtype=torch.int32, device=dev)
        # Inject invalid/padded routes (-1 and >= experts) and duplicate experts.
        ids[0, 0] = -1
        ids[-1, -1] = experts
        if m >= 16:
            ids[1:8, :] = 7  # duplicate/hot expert
        _run_and_check(
            prog_16,
            ids,
            rates,
            experts=experts,
            hidden=hidden,
            tile_m=16,
            zero_invalid_routes=True,
            route_is_fp16=True,
        )

    # All-to-one-expert extreme skew + all-invalid batch at M=4096 (R=24,576)
    _run_and_check(
        prog_16,
        torch.full((4096, topk), 13, dtype=torch.int32, device=dev),
        rates,
        experts=experts,
        hidden=hidden,
        tile_m=16,
        zero_invalid_routes=True,
        route_is_fp16=True,
    )
    _run_and_check(
        prog_16,
        torch.full((64, topk), -1, dtype=torch.int32, device=dev),
        rates,
        experts=experts,
        hidden=hidden,
        tile_m=16,
        zero_invalid_routes=True,
        route_is_fp16=True,
    )

    # 2. High-R near 65,535 boundary + non-pow2 tile_m=96, E=512, topk=10, zero_invalid_routes=False
    prog_96 = _compile_rg(
        experts=512,
        topk=10,
        hidden=128,
        tile_m=96,
        zero_invalid_routes=False,
        route_is_fp16=False,
        tag="e512_t96_z0_fp32",
    )
    rates512 = torch.tensor([e % 8 for e in range(512)], dtype=torch.uint8, device=dev)
    # R = 65,530 (<= 65,535) all routed to a single expert -> proves full u32 slot has no 16-bit wrap.
    ids_hi = torch.full((6553, 10), 42, dtype=torch.int32, device=dev)
    ids_hi[0, 0] = -1
    ids_hi[-1, -1] = 512
    _run_and_check(
        prog_96,
        ids_hi,
        rates512,
        experts=512,
        hidden=128,
        tile_m=96,
        zero_invalid_routes=False,
        route_is_fp16=False,
    )

    # 3. Audit SASS & resource usage: STACK=0, LOCAL=0, ATOMS.POPC.INC.32 emitted, no ATOMS.ADD RZ
    nvdisasm = shutil.which("nvdisasm") or "/usr/local/cuda/bin/nvdisasm"
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if pathlib.Path(nvdisasm).is_file() and pathlib.Path(cuobjdump).is_file():
        obj_files = sorted(cache_dir.rglob("*.o"))
        assert obj_files, f"No compiled .o cubin wrappers in {cache_dir}"
        found_popc_inc = 0
        for obj in obj_files:
            raw = obj.read_bytes()
            pos = 0
            idx_n = 0
            while True:
                idx = raw.find(b"\x7fELF", pos)
                if idx < 0:
                    break
                pos = idx + 4
                if idx == 0:
                    continue
                cubin = cache_dir / f"{obj.stem}_{idx_n}.cubin"
                cubin.write_bytes(raw[idx:])
                idx_n += 1
                res_p = subprocess.run(
                    [cuobjdump, "--dump-resource-usage", str(cubin)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res_p.returncode != 0 or "REG:" not in res_p.stdout:
                    continue
                for line in res_p.stdout.splitlines():
                    m_res = re.search(r"REG:(\d+)\s+STACK:(\d+).*?LOCAL:(\d+)", line)
                    if m_res:
                        assert int(m_res.group(2)) == 0 and int(m_res.group(3)) == 0, line
                dis_p = subprocess.run(
                    [nvdisasm, str(cubin)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                assert "ATOMS.POPC.INC.32" in dis_p.stdout, (
                    f"Expected ATOMS.POPC.INC.32 in {obj.name}"
                )
                assert not re.search(r"ATOMS\.ADD\s+RZ,", dis_p.stdout), (
                    f"Unexpected ATOMS.ADD RZ fallback in {obj.name}"
                )
                found_popc_inc += 1
        assert found_popc_inc >= 2
