# ==============================================================================
# 硬件实测微基准入口（weave_moe/costmodel/hwprobe.py）
# - 在目标 NVIDIA / AMD 卡上实测 HBM 显存带宽、跨卡通信带宽和固定开销
# - 输出纯数据 JSON 档案（profiles/hw__*.json），作为 Cost Model 物理底线
# ==============================================================================
"""L0 hardware probe for the Weave cost model.

Builds the CUDA or handwritten HIP microbenchmark and reduces its raw JSON lines into a
``costmodel.HwProfile`` (schema ``weave_costmodel_hw/v1``)::

    python -m weave_moe.mega.hwprobe --ep 4 [--backend auto|cuda|hip] [--out hw.json]
        [--raw raw.jsonl] [--from-raw raw.jsonl] [--all-pairs]

``--from-raw`` is fully offline: hardware identity comes from the raw ``info`` record (or the
optional ``--hw-id`` / ``--family`` overrides), without querying the local GPU.  HIP ``--all-pairs``
runs every ordered peer pair for p2p_read, p2p_write, lat and flag.  Pair-level measurements remain
in the JSONL; HwProfile keeps its existing aggregate curves.

Every profile field is a direct measurement:
  b_hbm_gbps   max hbm_read over SM/CU counts
  b_copy_gbps  copy fan=1, read+write bytes
  l_peer_us    dependent peer load, L2-resident chain, second pass (median over pairs)
  l_flag_us    median one-way flag latency (ping-pong RTT / 2)
  b_w_gbps     single-peer pull at 32 SMs/CUs x 1 warp/wave, per bytes in flight
  b_in_gbps    all-to-all pull, mean over GPUs/pairs, best over bytes-in-flight
  b_out_gbps   all-to-all posted store, same reduction

Hardware-model constants (paper B_mem / B_epi / T0), measured directly so the hw-model fit
holds them fixed instead of re-determining them per platform (0.0 = test not run):
  b_stream_gbps   grouped per-CTA contiguous-region read = effective weight-pass B_mem
  b_write_gbps    local HBM write peak = B_epi upper bound (exposed fraction may be fitted)
  t_launch_us     empty-kernel back-to-back launch overhead
  t_gridsync_us   intra-GPU grid-wide barrier round
  t_xsync_us      cross-GPU all-to-all flag barrier round (EP>1)
  T0_measured = t_launch_us + t_gridsync_us + t_xsync_us (fixed startup latency)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

from . import model as cm
from ..mega.config import get_startup_env

_HERE = Path(__file__).resolve().parent
MB_SRC = _HERE / "hwprobe" / "mb.cu"
MB_HIP_SRC = _HERE / "hwprobe" / "mb.hip"
TESTS = ("hbm", "stream", "hbm_write", "launch", "gridsync", "copy",
         "lat", "flag", "p2p_read", "p2p_write", "a2a_read", "a2a_write", "xsync")
BACKENDS = ("auto", "cuda", "hip")


def _find_compiler(env_var: str, default_name: str, extra_candidates: Sequence[Path]) -> Optional[str]:
    val = os.environ.get(env_var, "").strip()
    if val:
        return val
    found = shutil.which(default_name)
    if found:
        return found
    for cand in extra_candidates:
        if cand.is_file():
            return str(cand)
    return None


def _resolve_compiler(env_var: str, default_name: str, extra_candidates: Sequence[Path]) -> str:
    return _find_compiler(env_var, default_name, extra_candidates) or default_name


def select_backend(backend: str = "auto") -> str:
    """Select HIP for ROCm PyTorch, otherwise use an available CUDA/HIP compiler."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown hwprobe backend: {backend}")
    if backend != "auto":
        return backend
    try:
        import torch
        if getattr(getattr(torch, "version", None), "hip", None):
            return "hip"
    except ImportError:
        pass
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    rocm_home = os.environ.get("ROCM_PATH") or "/opt/rocm"
    nvcc = _find_compiler("NVCC", "nvcc", [Path(cuda_home) / "bin" / "nvcc"])
    hipcc = _find_compiler("HIPCC", "hipcc", [Path(rocm_home) / "bin" / "hipcc"])
    if hipcc and not nvcc:
        return "hip"
    return "cuda"


def build(work: Path, backend: str = "auto") -> Path:
    backend = select_backend(backend)
    exe = work / "weave_mb"
    if backend == "hip":
        rocm_home = os.environ.get("ROCM_PATH") or "/opt/rocm"
        hipcc = _resolve_compiler("HIPCC", "hipcc", [Path(rocm_home) / "bin" / "hipcc", Path("/opt/rocm/bin/hipcc")])
        cmd = [hipcc, "-O3", "-std=c++17", "--offload-arch=gfx942",
               "-o", str(exe), str(MB_HIP_SRC)]
    else:
        import torch
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
        nvcc = _resolve_compiler("NVCC", "nvcc", [Path(cuda_home) / "bin" / "nvcc", Path("/usr/local/cuda/bin/nvcc")])
        cmd = [nvcc, "-O3", "-std=c++17", f"-arch={arch}", "-o", str(exe), str(MB_SRC)]
    subprocess.run(cmd, check=True)
    return exe


def run(exe: Path, tests: Sequence[str] = TESTS, timeout: int = 600,
        all_pairs: bool = False) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for t in tests:
        cmd = [str(exe), t]
        if all_pairs:
            cmd.append("--all-pairs")
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if out.returncode != 0:
            raise RuntimeError(f"mb {t} failed: {out.stderr[-2000:]}")
        rows += [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
    return rows


def _is_measurement(row: Dict[str, Any]) -> bool:
    return "skipped" not in row


def _public_device_name(info: Dict[str, Any]) -> str:
    from ..mega.fingerprint import normalize_device_name, normalize_gcn_arch
    cc_str = str(info.get("cc", "") or "").strip()
    gcn = normalize_gcn_arch(str(info.get("gcn_arch", "") or cc_str))
    cc_major, cc_minor = 0, 0
    if not gcn and "." in cc_str:
        parts = cc_str.split(".", 1)
        if parts[0].isdigit() and parts[1].isdigit():
            cc_major, cc_minor = int(parts[0]), int(parts[1])
    nsm = int(info.get("nsm", 0) or 0)
    return normalize_device_name(str(info.get("name", "")), cc_major, cc_minor, nsm, gcn)


def _sanitize_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        if r.get("test") == "info" and "name" in r:
            r = dict(r, name=_public_device_name(r))
        out.append(r)
    return out


def reduce(rows: List[Dict[str, Any]], hw_id: str, family: str) -> cm.HwProfile:
    info = next(r for r in rows if r["test"] == "info")
    nsm = int(info["nsm"])
    hbm = max(r["GBps"] for r in rows
              if r["test"] == "hbm_read" and r["nsm"] <= nsm and _is_measurement(r))
    copy = max(r["GBps_rd_plus_wr"] for r in rows
               if r["test"] == "copy" and r["fan"] == 1 and _is_measurement(r))
    lat = [r["ns_per_hop_second_pass"] for r in rows
           if r["test"] == "lat" and r.get("target") == "peer"
           and r.get("chain") == "l2_warm" and _is_measurement(r)]
    l_peer = statistics.median(lat) / 1e3 if lat else 0.0
    flags = [r["one_way_ns"] for r in rows if r["test"] == "flag" and _is_measurement(r)]
    l_flag = statistics.median(flags) / 1e3 if flags else 0.0

    bw_acc = defaultdict(list)
    for r in rows:
        if (r["test"] == "p2p_read" and r.get("nsm") == 32 and r.get("wps") == 1
                and r.get("footprint_MB", 1e9) < 100 and _is_measurement(r)):
            bw_acc[str(r["inflight_B_per_warp"])].append(r["GBps"] / 32.0)
    bw = {k: round(statistics.mean(v), 4) for k, v in bw_acc.items()}

    def curve(test):
        acc = defaultdict(list)
        for r in rows:
            if r["test"] == test and r.get("nsm", nsm + 1) <= nsm and _is_measurement(r):
                acc[(r["wps"], r["nsm"], r["U"])].append(r["GBps"])
        best = defaultdict(dict)
        for (w, n, u), values in acc.items():
            mean = statistics.mean(values)
            best[w][n] = max(best[w].get(n, 0.0), mean)
        return {str(w): [[n, round(g, 2)] for n, g in sorted(d.items())]
                for w, d in sorted(best.items())}

    # Directly measured hardware-model constants (optional tests; absent -> 0.0 = not measured).
    def _maxbw(test):
        vals = [r["GBps"] for r in rows
                if r["test"] == test and r.get("nsm", nsm + 1) <= nsm and _is_measurement(r)]
        return round(max(vals), 2) if vals else 0.0
    b_stream = _maxbw("stream")
    b_write = _maxbw("hbm_write")
    launches = [r["back_to_back_us"] for r in rows if r["test"] == "launch" and _is_measurement(r)]
    t_launch = round(statistics.median(launches), 4) if launches else 0.0
    gsync = [r["us_per_round"] for r in rows if r["test"] == "gridsync" and _is_measurement(r)]
    t_gridsync = round(statistics.median(gsync), 4) if gsync else 0.0
    xsync = [r["us_per_round"] for r in rows if r["test"] == "xsync" and _is_measurement(r)]
    t_xsync = round(statistics.median(xsync), 4) if xsync else 0.0

    is_hip = (info.get("unit") == "cu" or bool(info.get("gcn_arch"))
              or str(info.get("cc", "")).lower().startswith("gfx"))
    source = dict(device=_public_device_name(info), cc=info.get("cc", info.get("gcn_arch", "")),
                  ndev=info["ndev"],
                  tool=info.get("tool", "hwprobe/mb.hip" if is_hip else "hwprobe/mb.cu"))
    if is_hip:
        source.update(unit="cu", wave_size=int(info.get("wave_size", 64)))
        for key in ("gcn_arch", "pci_bdf", "wall_clock_khz"):
            if key in info:
                source[key] = info[key]
        devices = [r for r in rows if r["test"] == "device" and "pci_bdf" in r]
        if devices:
            source["pci_bdf_by_dev"] = {str(r["dev"]): r["pci_bdf"] for r in devices}

    return cm.HwProfile(hw_id=hw_id, family=family, num_sms=nsm,
                        b_hbm_gbps=round(hbm, 2), b_copy_gbps=round(copy, 2),
                        l_peer_us=round(l_peer, 4), l_flag_us=round(l_flag, 4),
                        b_w_gbps=bw, b_in_gbps=curve("a2a_read"),
                        b_out_gbps=curve("a2a_write"), source=source,
                        b_stream_gbps=b_stream, b_write_gbps=b_write,
                        t_launch_us=t_launch, t_gridsync_us=t_gridsync, t_xsync_us=t_xsync)


def _slug(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_") or "gpu"


def fingerprint_from_raw(rows: List[Dict[str, Any]], ep: int,
                         hw_id: Optional[str] = None,
                         family: Optional[str] = None) -> SimpleNamespace:
    """Construct only the fingerprint fields needed by reduce/main, without torch or GPU calls."""
    info = next(r for r in rows if r["test"] == "info")
    name = _public_device_name(info)
    nsm = int(info["nsm"])
    cc = str(info.get("cc", ""))
    gcn = str(info.get("gcn_arch") or (cc if cc.lower().startswith("gfx") else "")).split(":")[0].lower()
    if not hw_id:
        hw_id = info.get("hw_id")
    if not hw_id:
        if gcn:
            hw_id = f"{_slug(gcn)}_{_slug(name)}_{nsm}cu_ep{ep}"
        else:
            parts = cc.split(".")
            if len(parts) != 2 or not all(p.isdigit() for p in parts):
                raise ValueError(f"cannot derive NVIDIA compute capability from {cc!r}; use --hw-id")
            hw_id = f"sm{parts[0]}{parts[1]}_{_slug(name)}_{nsm}sm_ep{ep}"
    if not family:
        family = info.get("family")
    if not family:
        if gcn.startswith("gfx94"):
            family = "cdna3"
        elif cc.split(".")[0] == "10":
            family = "blackwell"
        elif cc.split(".")[0] == "9":
            family = "hopper"
        else:
            raise ValueError("cannot infer hardware family from raw info; use --family")
    return SimpleNamespace(hw_id=str(hw_id), family=str(family))


def read_raw(path: os.PathLike) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.startswith("{")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ep", type=int, required=True, help="EP size the profile is for (hardware fingerprint)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--raw", default=None, help="also save the raw JSON lines here")
    ap.add_argument("--from-raw", default=None, help="skip measuring; reduce an existing raw JSONL offline")
    ap.add_argument("--backend", choices=BACKENDS,
                    default=os.environ.get("HWPROBE_BACKEND", "auto"),
                    help="compiler/device backend (default: auto, or HWPROBE_BACKEND)")
    ap.add_argument("--all-pairs", action="store_true",
                    help="HIP: measure all ordered dev,peer pairs for p2p_read/write, lat and flag")
    ap.add_argument("--hw-id", default=None, help="offline hardware id override")
    ap.add_argument("--family", default=None, help="offline hardware family override")
    args = ap.parse_args(argv)

    if args.from_raw:
        rows = _sanitize_rows(read_raw(args.from_raw))
        fp = fingerprint_from_raw(rows, args.ep, args.hw_id, args.family)
    else:
        backend = select_backend(args.backend)
        if args.all_pairs and backend != "hip":
            raise ValueError("--all-pairs requires the HIP backend")
        from ..mega.fingerprint import query_fingerprint
        fp = query_fingerprint(args.ep)
        import torch
        tests = TESTS if torch.cuda.device_count() >= 2 else (
            "hbm", "stream", "hbm_write", "launch", "gridsync", "copy")
        with tempfile.TemporaryDirectory() as d:
            rows = _sanitize_rows(run(build(Path(d), backend), tests, all_pairs=args.all_pairs))
    if args.raw:
        Path(args.raw).write_text("\n".join(json.dumps(r, allow_nan=False) for r in rows) + "\n", encoding="utf-8")
    prof = reduce(rows, fp.hw_id, fp.family)
    out = Path(args.out) if args.out else cm.hw_profile_path(
        fp.hw_id, override_dir=get_startup_env().costmodel_dir)
    cm.save_json(prof.to_dict(), out)
    print(json.dumps(dict(path=str(out), hardware_env=prof.hardware_env(ep=args.ep),
                          b_hbm=prof.b_hbm_gbps,
                          b_in_w4=(prof.b_in(prof.num_sms, 4) if prof.b_in_gbps.get("4") else None),
                          l_flag_us=prof.l_flag_us), allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
