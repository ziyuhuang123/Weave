#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One lower-bound model for all three platforms (SM103 / H20 / MI308X).

Every constant below is a theoretical peak (vendor datasheet, or SM/CU count x max
clock x per-clock rate), never a measured "achievable" number.  The same per-rank
accounting is applied to every platform:

  T_compute[r] = p[r] * 6 * H * I / F_peak
  T_memory[r]  = t[r] * 3 * H * I * w_bytes / B_hbm             (weights only)
  T_link[r]    = max over the fabrics of max(rx, tx) / B_fabric (remote bytes only)
  T_bound      = max over ranks r of max(T_compute, T_memory, T_link)

p[r] = routed (token, expert) pairs whose expert lives on rank r, t[r] = touched local
experts.  Interconnect bytes count only traffic that leaves the GPU (tokens owned by
rank r and routed to an expert on rank r never cross a link).  ``dedup=True`` (the
lower bound) counts one dispatch row and one combine row per (token, destination
rank), the minimum any implementation must move.  ``dedup=False`` counts every
(token, expert) pair; it is the traffic of a kernel that neither merges a token's
copies to one rank nor pre-reduces its combine rows, and is NOT a lower bound for
kernels that do (MI308X Weave beats it on Qwen3.5-397B S=16K).

Fabrics:
  * NVSwitch platforms (SM103, H20): one per-GPU, per-direction port, B_nvl.
  * MI308X intra-node: fully connected xGMI, one link per GPU pair, per-direction B_xgmi
    per link; the bound is the busiest link.
  * MI308X inter-node: the node's NICs pooled, per direction; the bound is the busier
    node direction.
"""
from __future__ import annotations

import math
from typing import Dict

# ----------------------------------------------------------------------------- peaks
# per-clock tensor rates are dense (no sparsity)
HW_PEAK: Dict[str, dict] = {
    "SM103": dict(
        label="SM103 (148-SM)",
        sms=148, sm_clock_ghz=2.032,                   # nvidia-smi Max Clocks SM
        tensor_flop_per_clk_per_sm=32768,              # dense NVFP4 (kind::mxf4nvf4)
        compute_dtype="NVFP4 x NVFP4 (cheapest precision measured in this row)",
        hbm_gbps=8000.0, hbm_note="HBM3e, NVIDIA datasheet 8 TB/s",
        nvlink_gbps_per_dir=900.0, nvlink_note="NVLink5, 18 links, 1.8 TB/s bidirectional",
        disp_bytes=lambda H: H // 2 + H // 16,         # NVFP4 token + E4M3 scale per 16
        comb_bytes=lambda H: 2 * H,                    # BF16 expert output
        w_bytes_per_elem=0.5 + 1.0 / 32,               # FP4 weights + UE8M0 scale per 32
    ),
    "H20": dict(
        label="H20 (SM90)",
        tflops=296.0, compute_dtype="FP8 dense, NVIDIA datasheet",
        hbm_gbps=4000.0, hbm_note="HBM3, NVIDIA datasheet 4.0 TB/s",
        nvlink_gbps_per_dir=450.0, nvlink_note="NVLink4, 18 links, 900 GB/s bidirectional",
        disp_bytes=lambda H: H + 4 * math.ceil(H / 128),   # FP8 token + fp32 per-128 scale
        comb_bytes=lambda H: 2 * H,
        w_bytes_per_elem=1.0 + 4.0 / (128 * 128),      # FP8 weights + fp32 per 128x128 block
    ),
    "MI308X": dict(
        label="MI308X (CDNA3)",
        cus=80, sm_clock_ghz=1.85,                     # pp_dpm_sclk max level
        tensor_flop_per_clk_per_sm=4096,               # dense FP8 per CU per clock (CDNA3)
        compute_dtype="FP8 dense",
        hbm_gbps=5300.0, hbm_note="HBM3, 8 stacks at mclk 1300 MHz (5.2 Gbps/pin)",
        xgmi_gbps_per_link_dir=64.0, xgmi_note="rocm-smi --shownodesbw: 64000 MB/s per GPU pair",
        nics_per_node=4, nic_gbps_per_dir=50.0, nic_note="4x 400GbE per 8-GPU node (to be confirmed)",
        disp_bytes=lambda H: H + 4 * math.ceil(H / 128),
        comb_bytes=lambda H: 2 * H,
        w_bytes_per_elem=1.0 + 4.0 / (128 * 128),
    ),
}


def peak_flops(hw: str) -> float:
    s = HW_PEAK[hw]
    if "tflops" in s:
        return s["tflops"] * 1e12
    units = s.get("sms", s.get("cus"))
    return units * s["sm_clock_ghz"] * 1e9 * s["tensor_flop_per_clk_per_sm"]


def cell_bound(idx_all, hw: str, E: int, K: int, H: int, I: int, S: int,
               world: int, gpus_per_node: int, dedup: bool = False) -> dict:
    """Per-rank bound of one (hw, model, S) cell; returns the critical-rank record."""
    import numpy as np

    spec = HW_PEAK[hw]
    epr = E // world
    idx = np.asarray(idx_all[:S], dtype=np.int64)
    assert idx.shape == (S, K) and S % world == 0 and E % world == 0, (hw, S, idx.shape)
    tpr = S // world
    owner = np.arange(S) // tpr                         # token -> owning rank
    dst = idx // epr                                    # (token, k) -> expert rank
    counts = np.bincount(idx.ravel(), minlength=E).reshape(world, epr)
    p = counts.sum(axis=1)
    t = (counts > 0).sum(axis=1)
    # mult[s, q] = number of token s's experts on rank q
    mult = np.zeros((S, world), dtype=np.int64)
    np.add.at(mult, (np.repeat(np.arange(S), K), dst.ravel()), 1)
    rows = (mult > 0).astype(np.int64) if dedup else mult
    rows[np.arange(S), owner] = 0                       # local rows never cross a link
    # flow[a, b] = rows sent from token owner a to expert rank b (dispatch a->b, combine b->a)
    flow = np.zeros((world, world), dtype=np.int64)
    for a in range(world):
        flow[a] = rows[owner == a].sum(axis=0)
    db, cb = spec["disp_bytes"](H), spec["comb_bytes"](H)
    # bytes on the a->b direction = dispatch a->b + combine of b's tokens computed on a
    dir_bytes = flow * db + flow.T * cb                 # dir_bytes[a, b]: a sends to b

    F = peak_flops(hw)
    B_hbm = spec["hbm_gbps"] * 1e9
    w_expert = 3.0 * H * I * spec["w_bytes_per_elem"]
    node = np.arange(world) // gpus_per_node
    ranks = []
    for r in range(world):
        tc = float(p[r]) * 6.0 * H * I / F * 1e6
        tm = float(t[r]) * w_expert / B_hbm * 1e6
        if "nvlink_gbps_per_dir" in spec:
            tx, rx = dir_bytes[r].sum(), dir_bytes[:, r].sum()
            tl = max(tx, rx) / (spec["nvlink_gbps_per_dir"] * 1e9) * 1e6
            link = dict(nvlink_tx_bytes=int(tx), nvlink_rx_bytes=int(rx), T_nvlink_us=tl)
        else:
            same = (node == node[r]) & (np.arange(world) != r)
            per_link = np.maximum(dir_bytes[r, same], dir_bytes[same, r])
            t_xgmi = (per_link.max() if per_link.size else 0) / (spec["xgmi_gbps_per_link_dir"] * 1e9) * 1e6
            other = node != node[r]
            mine = node == node[r]
            n_tx = dir_bytes[np.ix_(mine, other)].sum()
            n_rx = dir_bytes[np.ix_(other, mine)].sum()
            nic = spec["nics_per_node"] * spec["nic_gbps_per_dir"] * 1e9
            t_rdma = max(n_tx, n_rx) / nic * 1e6 if other.any() else 0.0
            tl = max(t_xgmi, t_rdma)
            link = dict(xgmi_busiest_link_bytes=int(per_link.max() if per_link.size else 0),
                        node_tx_bytes=int(n_tx), node_rx_bytes=int(n_rx),
                        T_xgmi_us=t_xgmi, T_rdma_us=t_rdma)
        ranks.append(dict(rank=r, recv_pairs=int(p[r]), touched_experts=int(t[r]),
                          T_compute_us=tc, T_memory_us=tm, T_interconnect_us=tl,
                          T_rank_us=max(tc, tm, tl), **link))
    rc = max(range(world), key=lambda r: ranks[r]["T_rank_us"])
    c = ranks[rc]
    trio = {"compute": c["T_compute_us"], "memory": c["T_memory_us"], "interconnect": c["T_interconnect_us"]}
    out = dict(critical_rank=rc, crit_recv_pairs=c["recv_pairs"], max_recv_pairs=int(p.max()),
               crit_touched_experts=c["touched_experts"], T_bound_us=c["T_rank_us"],
               bound_resource=max(trio, key=trio.get))
    out.update({k: v for k, v in c.items() if k not in ("rank", "recv_pairs", "touched_experts", "T_rank_us")})
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in out.items()}


def describe(hw: str) -> dict:
    """JSON-friendly constants actually used (for the ledger)."""
    s = HW_PEAK[hw]
    d = {k: v for k, v in s.items() if not callable(v)}
    d["compute_tflops"] = round(peak_flops(hw) / 1e12, 1)
    d["disp_bytes_per_row(H)"] = {"SM103": "H/2 + H/16", "H20": "H + 4*ceil(H/128)", "MI308X": "H + 4*ceil(H/128)"}[hw]
    d["comb_bytes_per_row(H)"] = "2*H"
    return d
