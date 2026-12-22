#!/usr/bin/env python3
# ==============================================================================
# 打包产物隔离门禁：逐条核对 wheel 和 sdist 里的文件清单
# - 确认 4 大核心目录和 39 份硬件实测 JSON 完整打入，单文件 <= 5 MiB
# - 禁止夹带测试/论文数据/基准脚本，禁止 AMD 文件混入 NVIDIA include/nv 目录
# ==============================================================================
"""L1 Gate 4 helper: verify the built wheel and sdist match the clean blueprint.

Checks:
  * wheel has the vendor-first include/csrc trees, all clean cost-model profiles,
    headers/hwprobe sources, and no legacy duplicate cost-model / v2_inference files;
  * wheel contains no tests/data/results/ablation/baselines/docs/examples payloads;
  * sdist prunes tests/, data/, results/, ablation/, baselines/, docs/, examples/,
    scripts/, and keeps only tools/ci/generate_pyi.py from tools/;
  * no AMD artifacts live under include/nv/deep_gemm and no files exceed 5 MiB.
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import zipfile
from pathlib import Path

FORBIDDEN_TOP = {"tests", "data", "results", "ablation", "baselines", "docs", "examples",
                 "scripts"}
REQUIRED_SDIST_TOOLS = "tools/ci/generate_pyi.py"
MAX_BYTES = 5 * 1024 * 1024

REQUIRED_WHEEL = (
    "weave_moe/include/nv/deep_gemm/common/compile.cuh",
    "weave_moe/include/nv/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh",
    "weave_moe/include/nv/deep_gemm/impls/sm90_fp8_mega_moe.cuh",
    "weave_moe/include/nv/deep_gemm/impls/weave_routing_features.cuh",
    "weave_moe/include/amd/gfx942/ep8/megamoe_amd_ep8.hip",
    "weave_moe/include/amd/gfx942/megamoe_amd.hip",
    "weave_moe/include/amd/common/direct_gather_and_greedy_tiles.hpp",
    "weave_moe/csrc/common/routing_cost_core.hpp",
    "weave_moe/csrc/nv/python_api.cpp",
    "weave_moe/csrc/nv/weave_moe.map",
    "weave_moe/csrc/nv/apis/routing_features.hpp",
    "weave_moe/csrc/nv/apis/sm100_fp8_fp4_mega_moe.cpp",
    "weave_moe/csrc/amd/ipc_driver.cpp",
    "weave_moe/csrc/amd/host_launcher.cpp",
    "weave_moe/costmodel/model.py",
    "weave_moe/costmodel/tiles.py",
    "weave_moe/costmodel/hwprobe.py",
    "weave_moe/costmodel/hwprobe/mb.cu",
    "weave_moe/costmodel/hwprobe/mb.hip",
    "weave_moe/costmodel/profiles/hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json",
    "weave_moe/costmodel/profiles/hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8.json",
    "weave_moe/costmodel/profiles/hwmodel__gfx942_amd_instinct_mi308x_80cu_ep8__fp8xfp8.json",
    "weave_moe/backends/amd/amd_co.py",
    "weave_moe/backends/nv/__init__.py",
    "weave_moe/ops.py",
    "weave_moe/_C.pyi",
    "weave_moe/THIRD_PARTY_LICENSES",
)

# Production headers whose names contain "trace": a `*race*` MANIFEST glob used to
# delete all four from the sdist while shipped code still #include'd them.
REQUIRED_TRACE_HEADERS = (
    "weave_moe/include/amd/common/third_party_overlay/v1194_runat_trace.hpp",
    "weave_moe/include/amd/common/third_party_overlay/v1195_wave_trace.hpp",
    "weave_moe/include/amd/common/third_party_overlay/v1196_guard_trace.hpp",
    "weave_moe/include/amd/common/third_party_overlay/v1198_site_trace.hpp",
)
FORBIDDEN_RESEARCH_SCRIPTS = ("bench_ep8.py", "bench_race_ep8.py", "soak_race_ep8.py",
                              "make_real_routes.py", "run_turbo512_vs_rccl.py")
PROFILE_DIR_PREFIX = "weave_moe/costmodel/profiles/"
AUTHORITATIVE_PROFILES = frozenset({
    "weave_moe/costmodel/profiles/gemm__gfx942_amd_instinct_mi308x_80cu_ep8__2048_512_fp8xfp8.json",
    "weave_moe/costmodel/profiles/gemm__gfx942_amd_instinct_mi308x_80cu_ep8__3072_1024_fp8xfp8.json",
    "weave_moe/costmodel/profiles/gemm__gfx942_amd_instinct_mi308x_80cu_ep8__4096_1024_fp8xfp8.json",
    "weave_moe/costmodel/profiles/gemm__gfx942_amd_instinct_mi308x_80cu_ep8__4096_2048_fp8xfp8.json",
    "weave_moe/costmodel/profiles/gemm__gfx942_amd_instinct_mi308x_80cu_ep8__6144_3072_fp8xfp8.json",
    "weave_moe/costmodel/profiles/gemm__gfx942_amd_instinct_mi308x_80cu_ep8__8192_2048_fp8xfp8.json",
    "weave_moe/costmodel/profiles/gemm__sm103_nvidia_b300_148sm_ep2__2048_512_fp8xfp4.json",
    "weave_moe/costmodel/profiles/gemm__sm103_nvidia_b300_148sm_ep2__3072_1024_fp8xfp4.json",
    "weave_moe/costmodel/profiles/gemm__sm103_nvidia_b300_148sm_ep2__4096_1024_fp8xfp4.json",
    "weave_moe/costmodel/profiles/gemm__sm103_nvidia_b300_148sm_ep2__4096_2048_fp8xfp4.json",
    "weave_moe/costmodel/profiles/gemm__sm103_nvidia_b300_148sm_ep2__6144_3072_fp8xfp4.json",
    "weave_moe/costmodel/profiles/gemm__sm103_nvidia_b300_148sm_ep2__7168_3072_fp8xfp4.json",
    "weave_moe/costmodel/profiles/gemm__sm103_nvidia_b300_148sm_ep2__8192_2048_fp8xfp4.json",
    "weave_moe/costmodel/profiles/gemm__sm90_nvidia_h20_78sm_ep8__2048_512_fp8xfp8.json",
    "weave_moe/costmodel/profiles/gemm__sm90_nvidia_h20_78sm_ep8__3072_1024_fp8xfp8.json",
    "weave_moe/costmodel/profiles/gemm__sm90_nvidia_h20_78sm_ep8__4096_1024_fp8xfp8.json",
    "weave_moe/costmodel/profiles/gemm__sm90_nvidia_h20_78sm_ep8__4096_2048_fp8xfp8.json",
    "weave_moe/costmodel/profiles/gemm__sm90_nvidia_h20_78sm_ep8__6144_3072_fp8xfp8.json",
    "weave_moe/costmodel/profiles/gemm__sm90_nvidia_h20_78sm_ep8__8192_2048_fp8xfp8.json",
    "weave_moe/costmodel/profiles/hw__gfx942_amd_instinct_mi308x_80cu_ep2.json",
    "weave_moe/costmodel/profiles/hw__gfx942_amd_instinct_mi308x_80cu_ep4.json",
    "weave_moe/costmodel/profiles/hw__gfx942_amd_instinct_mi308x_80cu_ep8.json",
    "weave_moe/costmodel/profiles/hw__sm100_nvidia_b200_152sm_ep4.json",
    "weave_moe/costmodel/profiles/hw__sm103_nvidia_b300_148sm_ep2.json",
    "weave_moe/costmodel/profiles/hw__sm103_nvidia_b300_148sm_ep4.json",
    "weave_moe/costmodel/profiles/hw__sm90_nvidia_h20_78sm_ep2.json",
    "weave_moe/costmodel/profiles/hw__sm90_nvidia_h20_78sm_ep4.json",
    "weave_moe/costmodel/profiles/hw__sm90_nvidia_h20_78sm_ep8.json",
    "weave_moe/costmodel/profiles/hwmodel__gfx942_amd_instinct_mi308x_80cu_ep8__fp8xfp8.json",
    "weave_moe/costmodel/profiles/hwmodel__sm100_nvidia_b200_152sm_ep4__fp8xfp4.json",
    "weave_moe/costmodel/profiles/hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json",
    "weave_moe/costmodel/profiles/hwmodel__sm103_nvidia_b300_148sm_ep4__bf16.json",
    "weave_moe/costmodel/profiles/hwmodel__sm103_nvidia_b300_148sm_ep4__fp4xfp4.json",
    "weave_moe/costmodel/profiles/hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4.json",
    "weave_moe/costmodel/profiles/hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json",
    "weave_moe/costmodel/profiles/hwmodel__sm90_nvidia_h20_78sm_ep2__fp8xfp8__v1.json",
    "weave_moe/costmodel/profiles/hwmodel__sm90_nvidia_h20_78sm_ep4__fp8xfp8__v1.json",
    "weave_moe/costmodel/profiles/hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8.json",
    "weave_moe/costmodel/profiles/hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1.json",
})
REQUIRED_CORE_MODULES = (
    "weave_moe/__init__.py",
    "weave_moe/ops.py",
    "weave_moe/cli.py",
    "weave_moe/costmodel/model.py",
    "weave_moe/costmodel/tiles.py",
    "weave_moe/costmodel/hwprobe.py",
    "weave_moe/costmodel/gemmcurve.py",
    "weave_moe/costmodel/calibrate.py",
    "weave_moe/costmodel/selector.py",
    "weave_moe/costmodel/explain.py",
    "weave_moe/mega/agreement.py",
)


def _forbidden_script(name: str) -> bool:
    base = Path(name).name
    if base in FORBIDDEN_RESEARCH_SCRIPTS:
        return True
    return base.endswith(".py") and (base.startswith("bench_") or base.startswith("soak_"))


def fail(msg: str) -> None:
    print(f"verify_dist: FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dist_pos", nargs="?", default=None, help="directory with one wheel and one sdist")
    ap.add_argument("--dist", default="dist", help="directory with one wheel and one sdist")
    args = ap.parse_args(argv)
    dist = Path(args.dist_pos or args.dist)
    wheels = sorted(dist.glob("weave_moe-*.whl"))
    sdists = sorted(dist.glob("weave_moe-*.tar.gz"))
    if len(wheels) != 1:
        fail(f"expected exactly one wheel in {dist}, found {wheels}")
    if len(sdists) != 1:
        fail(f"expected exactly one sdist in {dist}, found {sdists}")

    with zipfile.ZipFile(wheels[0]) as zf:
        whl = zf.namelist()
        for info in zf.infolist():
            if info.file_size > MAX_BYTES:
                fail(f"wheel file exceeds 5 MiB: {info.filename} ({info.file_size} bytes)")
    if len(whl) != len(set(whl)):
        dups = sorted({n for n in whl if whl.count(n) > 1})
        fail(f"wheel contains duplicate archive entries: {dups[:5]}")
    whl_set = set(whl)
    # Locate the unique weave_moe-*.dist-info dynamically: hardcoding 0.1.0.dist-info
    # broke the gate the moment the package version changed.
    dist_info_dirs = sorted({n.split("/", 1)[0] for n in whl
                             if n.split("/", 1)[0].startswith("weave_moe-")
                             and n.split("/", 1)[0].endswith(".dist-info")})
    if len(dist_info_dirs) != 1:
        fail(f"expected exactly one weave_moe-*.dist-info in wheel, found {dist_info_dirs}")
    dist_info = dist_info_dirs[0]
    for rel in REQUIRED_WHEEL:
        if rel not in whl_set:
            fail(f"wheel missing required file: {rel}")
    for rel in REQUIRED_CORE_MODULES:
        if rel not in whl_set:
            fail(f"wheel missing required core module: {rel}")
    for rel in REQUIRED_TRACE_HEADERS:
        if rel not in whl_set:
            fail(f"wheel missing required AMD production header: {rel}")
    for name in whl:
        if _forbidden_script(name):
            fail(f"wheel contains AMD research script: {name}")
    for name in whl:
        top = name.split("/", 1)[0]
        if top in FORBIDDEN_TOP:
            fail(f"wheel contains forbidden payload: {name}")
        if not (name.startswith("weave_moe/") or name.startswith(f"{dist_info}/")):
            fail(f"wheel contains unexpected top-level entry: {name}")
        if "v2_inference" in name or "/deep_gemm/" in name and "amd" in name.lower():
            fail(f"wheel contains legacy/AMD-separated artifact: {name}")
        if name.endswith(("sb_amd.py", "routing_sb_amd.hpp", "routing_cost_core.hpp")):
            if not name.endswith("csrc/common/routing_cost_core.hpp"):
                fail(f"wheel contains duplicate cost-model artifact: {name}")
        if "/costmodel/profiles/" in name:
            base = Path(name).name
            if not base.startswith(("hw__", "gemm__", "hwmodel__")):
                fail(f"wheel contains non-clean profile: {name}")
    profiles = [n for n in whl if n.startswith(PROFILE_DIR_PREFIX) and n.endswith(".json")]
    if len(profiles) != len(set(profiles)):
        fail("wheel contains duplicate shipped-profile entries")
    if set(profiles) != AUTHORITATIVE_PROFILES:
        missing = sorted(AUTHORITATIVE_PROFILES - set(profiles))
        extra = sorted(set(profiles) - AUTHORITATIVE_PROFILES)
        fail(f"wheel shipped-profile set differs from authoritative 39: "
             f"missing={missing[:5]} extra={extra[:5]}")
    nv_amd = [n for n in whl if "include/nv/" in n and "amd" in n.lower()]
    if nv_amd:
        fail(f"AMD artifacts under include/nv: {nv_amd[:3]}")
    if f"{dist_info}/entry_points.txt" not in whl_set:
        fail("wheel missing console entry points")

    with tarfile.open(sdists[0]) as tf:
        sd_raw = tf.getnames()
        members = tf.getmembers()
        for m in members:
            if m.isfile() and m.size > MAX_BYTES:
                fail(f"sdist file exceeds 5 MiB: {m.name} ({m.size} bytes)")
    if len(sd_raw) != len(set(sd_raw)):
        dups = sorted({n for n in sd_raw if sd_raw.count(n) > 1})
        fail(f"sdist contains duplicate archive entries: {dups[:5]}")
    sd_rel = [n.split("/", 1)[1] for n in sd_raw if "/" in n]
    sd_files = sorted(m.name.split("/", 1)[1] for m in members
                      if m.isfile() and "/" in m.name)
    if len(sd_files) != len(set(sd_files)):
        dups = sorted({n for n in sd_files if sd_files.count(n) > 1})
        fail(f"sdist contains duplicate file entries: {dups[:5]}")
    for name in sd_rel:
        top = name.split("/", 1)[0]
        if top in FORBIDDEN_TOP:
            fail(f"sdist contains forbidden payload: {name}")
    for name in sd_files:
        top = name.split("/", 1)[0]
        if top == "tools" and name != REQUIRED_SDIST_TOOLS:
            fail(f"sdist contains non-blueprint tools file: {name}")
        if _forbidden_script(name):
            fail(f"sdist contains AMD research script: {name}")
    sd_profiles = [n for n in sd_files
                   if n.startswith(PROFILE_DIR_PREFIX) and n.endswith(".json")]
    if len(sd_profiles) != len(set(sd_profiles)):
        fail("sdist contains duplicate shipped-profile entries")
    if set(sd_profiles) != AUTHORITATIVE_PROFILES:
        missing = sorted(AUTHORITATIVE_PROFILES - set(sd_profiles))
        extra = sorted(set(sd_profiles) - AUTHORITATIVE_PROFILES)
        fail(f"sdist shipped-profile set differs from authoritative 39: "
             f"missing={missing[:5]} extra={extra[:5]}")
    if set(sd_profiles) != set(profiles):
        fail("sdist and wheel shipped-profile sets differ")
    sd_files_set = set(sd_files)
    for rel in REQUIRED_CORE_MODULES:
        if rel not in sd_files_set:
            fail(f"sdist missing required core module: {rel}")
    for rel in REQUIRED_TRACE_HEADERS:
        if rel not in sd_files_set:
            fail(f"sdist missing required AMD production header: {rel}")
    if REQUIRED_SDIST_TOOLS not in sd_files_set:
        fail(f"sdist missing build helper: {REQUIRED_SDIST_TOOLS}")
    for rel in ("setup.py", "pyproject.toml", "MANIFEST.in", "LICENSE", "NOTICE",
                "csrc/common/routing_cost_core.hpp", "weave_moe/ops.py",
                "weave_moe/costmodel/profiles/hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4.json"):
        if rel not in sd_files_set:
            fail(f"sdist missing required file: {rel}")

    print(f"verify_dist: PASS ({wheels[0].name}: {len(whl)} entries; "
          f"{sdists[0].name}: {len(sd_rel)} entries; {len(profiles)} clean profiles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
