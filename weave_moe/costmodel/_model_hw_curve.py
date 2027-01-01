from __future__ import annotations

from typing import Any, Dict, Tuple
import math
from ._model_hwparams import HwParams, _comm_warps, byte_widths
from ._model_profiles import HwProfile, Variant

def _schedule_for(v: Variant, dims: Dict[str, Any], hw: HwProfile) -> Dict[str, Any]:
    """Cache the real host launch plan for this variant and shape (cold/load-time only)."""
    E, H, I, W = int(dims["E"]), int(dims["H"]), int(dims["I"]), int(dims.get("ep", 1))
    key = f"{E},{H},{I},{W}"
    if key not in v.schedule:
        from .. import _C
        cfg = _C.WeaveLaunchConfig(dict(v.env))
        values = _C.get_schedule_config_for_mega_moe(
            W, E, int(_C.get_token_alignment_for_mega_moe()), 16, int(dims["K"]),
            H, I, hw.num_sms, "fp8xfp4", cfg)
        names = ("block_m", "store_bm_l1", "store_bm_l2", "block_k", "num_stages",
                 "smem_size", "reg_pull_bytes", "dispatch_active_sms", "pull_chain",
                 "sched_scan_mode", "num_epilogue_stages")
        info = dict(zip(names, (int(x) for x in values)))
        b_w = 0.5 if str(dims.get("mma_type", "fp8xfp4")) == "fp4xfp4" else 1.0
        info["weight_inflight_bytes"] = info["num_stages"] * 128 * info["block_k"] * b_w / 2.0
        info["store_factor"] = (info["store_bm_l1"] + info["store_bm_l2"]) / 80.0
        v.schedule[key] = info
    return v.schedule[key]

def host_block_m(mean_rows: float, epr: int) -> int:
    """Port of the host's shape-adaptive BLOCK_M choice (csrc/apis/sm100_fp8_fp4_mega_moe.cpp).

    ``mean_rows`` is the host's ``num_expected_tokens = S_global*K/E`` -- the mean rows per
    local expert over *all* local experts, active or not.  Reproduced here so the
    compiled-default candidate is priced at the tile height the host will actually launch
    for this routing rather than at a fixed BM.
    """
    exp = float(mean_rows)
    covered = exp + (3.0 if exp >= 240.0 else 1.0) * math.sqrt(exp)
    bm = 16 if exp <= 10 else 32
    if exp > 24:
        nblocks = math.ceil(covered / 240)
        if nblocks == 1 and covered > 192 and epr < 14:
            nblocks = 2
        for cand in (64, 128, 192, 240):
            bm = cand
            if nblocks * cand >= covered:
                break
    return bm

def _host_store_bm(bm: int, is_l2: bool = False) -> int:
    """Port of default_store_block_m_v2 (the host's EPI_M when the env does not pin it)."""
    if bm <= 16:
        return 8
    if bm <= 64:
        return 16
    if bm == 80:
        return 8
    if bm == 96 or bm == 160:
        return 16
    if bm <= 128:
        return 32
    if bm <= 192:
        return 48
    if bm == 256:
        return 8 if is_l2 else 32
    return 8 if is_l2 else 24

def gemm_cfg_for(v: Variant, bm: int, *, stages: int = 0) -> Dict[str, Any]:
    """The compiled GEMM config identity of variant ``v`` at tile height ``bm``.

    BM / STORE_BM / BK / STAGES / EPI come from the WEAVE_GEMM1_CONFIG tuple
    (``BM[:STORE_BM[:BK[:STAGES[:EPI]]]]``) and GEMM2's own STORE_BM from
    WEAVE_GEMM2_CONFIG (EPI_M2), with the host defaults of ``default_store_block_m_v2`` /
    ``num_epilogue_stages`` filled in, so the key matches what ``tools/gemm_probe.py``
    recorded for the same kernel body (bm240asym pins 24/8 vs bm240s24 24/24).
    """
    raw = str(v.env.get("WEAVE_GEMM1_CONFIG", "") or "")
    parts = raw.split(":") if raw else []
    raw2 = str(v.env.get("WEAVE_GEMM2_CONFIG", "") or "")
    parts2 = raw2.split(":") if raw2 else []

    def fld(i: int) -> int:
        return int(parts[i]) if len(parts) > i and parts[i] else 0

    def fld2(i: int) -> int:
        return int(parts2[i]) if len(parts2) > i and parts2[i] else 0

    store = fld(1) or _host_store_bm(bm)
    store2 = fld2(1) or _host_store_bm(bm, is_l2=True)
    bk = fld(2) or 128
    st = fld(3) or stages
    epi_req = fld(4)
    epi_stages = epi_req if epi_req > 0 else (1 if bm == 256 else 2)
    return dict(BM=int(bm), BN=128, BK=int(bk), MAIN_STAGES=int(st),
                EPI_M=int(store), EPI_M2=int(store2), EPI_STAGES=int(epi_stages))

ROUTE_A_ONLY = False
_CURVE_CACHE: Dict[Tuple[Any, ...], Any] = {}

def _curve_for(dims: Dict[str, Any], hp: HwParams, hw: HwProfile):
    """Scheme B measured curve of this (hw_id, H, I, precision); Route A when absent."""
    from . import gemmcurve as gc
    key = (hp.hw_id, int(dims["H"]), int(dims["I"]),
           str(dims.get("mma_type", hp.precision)))
    if ROUTE_A_ONLY:
        return gc.route_a_curve(key[0], key[1], key[2], key[3],
                                hp.num_sms, hp.l2_capacity(hw))
    cached = _CURVE_CACHE.get(key)
    if cached is None:
        cached = gc.GemmCurve.load(*key)
        if cached is None:
            cached = gc.route_a_curve(key[0], key[1], key[2], key[3],
                                      hp.num_sms, hp.l2_capacity(hw))
        _CURVE_CACHE[key] = cached
    return cached

def _tau_us(v: Variant, bm: int, dims: Dict[str, Any], hp: HwParams,
            hw: HwProfile, curve: Any) -> Tuple[float, str]:
    """Measured (Scheme B) or first-principles (Route A) per-task-wave GEMM time."""
    from . import gemmcurve as gc
    b_w, b_a, b_o = byte_widths(dims.get("mma_type", hp.precision))
    cfg = gemm_cfg_for(v, bm)
    if (dims.get("kernel_base") == "v2" and dims.get("mma_type", hp.precision) == "fp8xfp4"
            and hp.raw_doc.get("route_a_swap_ab") is True and hp.hw_id.startswith("sm100_")):
        # The SM100 FP8 x FP4 v2 mainloop swaps the operands. Its UMMA M
        # extent is fixed at 256 and UMMA N follows BLOCK_M in steps of 16.
        # Only the analytical fallback needs this hint. It is outside the
        # measured configuration key. Older profiles are calibrated against
        # the previous analytical model and retain its exact replay.
        cfg = dict(cfg, UMMA_N_GRANULARITY=16)
    entry = curve.tau(cfg, p_peak_tflops=hp.p_peak, b_mem_gbps=hp.b_mem,
                      b_epi_gbps=hp.b_epi, b_w=b_w, b_a=b_a, b_o=b_o)
    return entry.tau_us * hp._eff_for(hp.tc_dw_eff, _comm_warps(v, dims, hp)), entry.source
