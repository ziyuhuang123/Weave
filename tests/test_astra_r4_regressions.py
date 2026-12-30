"""Astra Round 4 regressions: one test per defect closed in the ws1_v3 surgical pass.

Every test here fails on the pre-fix tree.  CPU-only: no GPU, no compiled ``_C`` and no
SGLang install is required, so the gate runs on any checkout.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "weave_moe" / "costmodel" / "profiles"

# Frozen oracles: the 11198750 differential used to require an external source mount.
# These SHA-256 snapshots keep the exact same field-for-field / byte-for-byte / 108-vector
# invariants in-tree so the regression gate runs on any clean checkout.
# Updated after Astra R27-1..5, R27-20, R28-2 (Candidate A B300 v2 non-CI 6-model refit),
# R29-1 (MI308X kBatch head_rows physics fix + 0/126-win bn2 prune, non-CI 3-model refit),
# and R30 (vendor-neutral GemmCurve L2-clean i_hot + measured knots + shared-t0 WLS,
# B300 v2 non-CI 6-model refit + bm240+dw8+rp1536 verification candidate; all 32 untouched
# shipped profiles remain byte-identical via NON_RECALIBRATED_PROFILES_SHA256_DIGEST).
# Canonical JSON SHA-256 digests (sort_keys=True, compact separators, allow_nan=False):
# whitespace/line-ending invariant so compact <=500L public profiles and pretty-printed
# private profiles share the exact same frozen cryptographic integrity gate.
HWPARAMS_FIELDS_DIGEST = "b9eed73859582f7e4fabe245935e7588f1a7521a06a79fecaa7b861bde060d38"
PROFILES_SHA256_DIGEST = "5c949211b29f8699803081a84ce85774f5e252dab2145eacc53b700080792dc9"
NON_RECALIBRATED_PROFILES_SHA256_DIGEST = "eb85b5c42530cf8e644dfb4f84937967a4bd7b30d54bdc9165aa78bc70b99a94"
ROUTING_REPLAY_DIGEST = {
    "sm103_nvidia_b300_148sm_ep4": "68cc4ea0be9c2e242d26cef8159dd2deb432bc45c2ffe31de5bdd10950f63cd4",
    "sm100_nvidia_b200_152sm_ep4": "c3b02ec78e1ad6d82d197eabfb67862220821a0305a249fe5af573ca3c4ef7cd",
}


# --------------------------------------------------------------------------- helpers
def _plan(hwid: str, ep: int, kb: str, mma: str = "fp8xfp4"):
    from weave_moe.costmodel import explain as ex, model as cm
    from weave_moe.mega import planload as pl
    from weave_moe.mega.config import get_startup_env

    class _Buf:
        num_experts, num_topk = 256, 8
        hidden, intermediate_hidden = 2048, 512
        num_shared_experts, num_max_tokens_per_rank = 0, 128
        group = types.SimpleNamespace(size=staticmethod(lambda e=ep: e))

    hw = ex._fingerprint_from_l0(json.loads(cm.resolve_hw_profile_path(hwid).read_text()), ep)
    loaded, _ = pl.hwmodel_plan(get_startup_env(), hw, _Buf(), mma, kb, threading.Lock(), {})
    return loaded


def _routing_vecs(ep: int, n: int = 108, experts: int = 256):
    """108 deterministic skewed routing vectors (the audit's B300/B200 replay set)."""
    return [[((i * 7 + j * 13) % 11) for j in range(experts)] + [0] * (2 * ep)
            for i in range(n)]


# --------------------------------------------------------------- A1: legacy c_cont drift
def test_hwparams_from_dict_keeps_baseline_c_cont():
    """The implicit overlap_inv_p -> c_cont mapping is gone; the default stays 0.25."""
    from weave_moe.costmodel.model import HwParams

    doc = json.loads((PROFILES / "hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4.json").read_text())
    assert "c_cont" not in doc and "overlap_inv_p" in doc, "fixture must exercise the mapping"
    assert HwParams.from_dict(doc).c_cont == 0.25
    # The deleted mapping really was load-bearing: it would have produced 0.335 here.
    assert min(0.5, max(0.0, float(doc["overlap_inv_p"]))) != 0.25
    # An explicit c_cont still wins.
    assert HwParams.from_dict(dict(doc, c_cont=0.4)).c_cont == 0.4


def test_every_shipped_hwparams_doc_matches_frozen_field_snapshot():
    from weave_moe.costmodel.model import HwParams

    docs = sorted(PROFILES.glob("hwmodel__*.json"))
    assert docs, "no shipped hwmodel documents found"
    digest = hashlib.sha256()
    for p in docs:
        d = json.loads(p.read_text())
        ours = HwParams.from_dict(d)
        digest.update(p.name.encode())
        for f in HwParams.__dataclass_fields__:
            if f == "raw_doc":
                continue
            digest.update(f.encode())
            digest.update(b"=")
            digest.update(repr(getattr(ours, f)).encode())
            digest.update(b"\n")
    assert digest.hexdigest() == HWPARAMS_FIELDS_DIGEST, "HwParams.from_dict fields drifted"


@pytest.mark.parametrize("hwid,doc,ep,kb", [
    ("sm103_nvidia_b300_148sm_ep4", "hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4.json", 4, "v1"),
    ("sm100_nvidia_b200_152sm_ep4", "hwmodel__sm100_nvidia_b200_152sm_ep4__fp8xfp4.json", 4, "v2"),
])
def test_108_routing_vectors_zero_drift_and_zero_swaps(hwid, doc, ep, kb):
    """B300 v1 and B200: replay 108 routing vectors against the frozen 11198750 digest."""
    from weave_moe.costmodel import model as cm

    loaded = _plan(hwid, ep, kb)
    assert loaded is not None and getattr(loaded, "hwmodel", None) is not None
    h = loaded.hwmodel
    hwl0, vs, dims = h["hw"], h["variants"], h["dims"]
    d = json.loads((PROFILES / doc).read_text())
    rhp = cm.HwParams.from_dict(d)
    rt = cm.pack_hw_table(rhp, hwl0, vs, dims)

    digest = hashlib.sha256()
    for vec in _routing_vecs(ep):
        a = cm.select_hw_table_vec(rt, vec, 256, ep)
        digest.update(rt.names[a[0]].encode())
        digest.update(struct.pack("<d", float(a[1])))
    assert digest.hexdigest() == ROUTING_REPLAY_DIGEST[hwid], (
        f"{hwid}: 108-vector selection drifted from the frozen 11198750 replay")


def _canonical_json_bytes(path: Path) -> bytes:
    """Return canonical UTF-8 JSON bytes (invariant to pretty-print indentation/CRLF)."""
    return json.dumps(
        json.loads(path.read_text(encoding="utf-8")),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def test_39_shipped_profiles_are_byte_identical_to_baseline():
    ours = sorted(p.name for p in PROFILES.glob("*.json"))
    assert len(ours) == 39
    digest = hashlib.sha256()
    digest.update(str(len(ours)).encode())
    for name in ours:
        digest.update(name.encode())
        digest.update(_canonical_json_bytes(PROFILES / name))
    assert digest.hexdigest() == PROFILES_SHA256_DIGEST, "profile contents drifted"


def test_36_non_recalibrated_profiles_stay_byte_identical():
    """Scoped H20/MI308X/B300 recalibrations and B300 L0 b_w knots leave all 32 other profiles untouched."""
    recalibrated = {
        "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8.json",
        "hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8__v1.json",
        "hwmodel__gfx942_amd_instinct_mi308x_80cu_ep8__fp8xfp8.json",
        "hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json",
        "hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json",
        "hw__sm103_nvidia_b300_148sm_ep4.json",
        "hw__sm103_nvidia_b300_148sm_ep2.json",
    }
    others = sorted(p.name for p in PROFILES.glob("*.json") if p.name not in recalibrated)
    assert len(others) == 32
    digest = hashlib.sha256()
    digest.update(str(len(others)).encode())
    for name in others:
        digest.update(name.encode())
        digest.update(_canonical_json_bytes(PROFILES / name))
    assert digest.hexdigest() == NON_RECALIBRATED_PROFILES_SHA256_DIGEST, (
        "non-recalibrated shipped profile contents drifted")


# ------------------------------------------------------------- A2: packaging / *race* glob
TRACE_HEADERS = ("v1194_runat_trace.hpp", "v1195_wave_trace.hpp",
                 "v1196_guard_trace.hpp", "v1198_site_trace.hpp")
RESEARCH_SCRIPTS = ("bench_ep8.py", "bench_race_ep8.py", "soak_race_ep8.py",
                    "make_real_routes.py", "run_turbo512_vs_rccl.py")


def test_manifest_excludes_exact_script_names_not_a_race_glob():
    text = (ROOT / "MANIFEST.in").read_text()
    line = next(l for l in text.splitlines()
                if l.startswith("global-exclude") and "bench_ep8.py" in l)
    assert "*race*" not in line and "bench_*.py" not in line
    assert set(line.split()[1:]) == set(RESEARCH_SCRIPTS)
    directives = [l for l in text.splitlines() if l and not l.lstrip().startswith("#")]
    assert not any("*race*" in l for l in directives), "a *race* glob also matches *trace*"


def test_all_four_trace_headers_survive_the_manifest_rules():
    overlay = ROOT / "weave_moe/include/amd/common/third_party_overlay"
    for name in TRACE_HEADERS:
        assert (overlay / name).is_file(), f"{name} missing from the tree"
    # The old `*race*` glob matched every one of these names.
    assert all("race" in n for n in TRACE_HEADERS)


def test_setup_filters_research_scripts_when_copying_amd_includes():
    import setup as _s  # noqa: PLC0415

    assert set(_s.RESEARCH_SCRIPTS) == set(RESEARCH_SCRIPTS)
    src = (ROOT / "setup.py").read_text()
    assert "extra_ignore=RESEARCH_SCRIPTS" in src


def test_verify_dist_asserts_headers_present_and_scripts_absent():
    src = (ROOT / "tools/ci/verify_dist.py").read_text()
    for name in TRACE_HEADERS + RESEARCH_SCRIPTS:
        assert name in src, f"verify_dist does not mention {name}"
    assert "REQUIRED_TRACE_HEADERS" in src and "FORBIDDEN_RESEARCH_SCRIPTS" in src


# ------------------------------------------------------------------ A3: SM90 math + path
def test_fmul2_rn_is_guarded_for_sm90():
    src = (ROOT / "weave_moe/include/nv/deep_gemm/common/math.cuh").read_text()
    assert "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)" in src
    assert "__fmul_rn(x.x" in src and "__fmul_rn(x.y" in src
    assert "#else" in src and "#endif" in src


def test_sm100_instantiate_probe_uses_the_real_impls_path():
    src = (ROOT / "tests/fixtures/compile_sm100_fp8_fp4_v2_instantiate.cu").read_text()
    includes = [l for l in src.splitlines() if l.strip().startswith("#include")]
    assert not any("v2_inference" in l for l in includes)
    assert "#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh>" in src
    assert (ROOT / "weave_moe/include/nv/deep_gemm/impls"
            / "sm100_fp8_fp4_mega_moe_inference.cuh").is_file()


@pytest.mark.skipif(os.environ.get("WEAVE_RUN_NVCC_TESTS") != "1",
                    reason="opt in with WEAVE_RUN_NVCC_TESTS=1 on a CUDA build host")
@pytest.mark.parametrize("arch,sms", [("sm_100a", 152), ("sm_103a", 148)])
@pytest.mark.parametrize("intermediate,bk", [(640, 128), (768, 256), (640, 256)])
def test_blackwell_cubin(tmp_path, arch, sms, intermediate, bk):
    """Compile the packaged V2 device template without a GPU or the host extension."""
    import subprocess

    cutlass = Path(os.environ.get("CUTLASS_PATH", ROOT / "third-party/cutlass"))
    cubin = tmp_path / "v2.cubin"
    cmd = [
        os.environ.get("NVCC", "nvcc"), "-std=c++20", "-O3", "-cubin", f"-arch={arch}",
        "--expt-relaxed-constexpr", "--expt-extended-lambda",
        "-I", str(ROOT / "weave_moe/include/nv"), "-I", str(cutlass / "include"),
        "-DT_HIDDEN=4096", "-DT_NUM_RANKS=4", f"-DT_NUM_SMS={sms}",
        f"-DT_INTER={intermediate}", f"-DT_BK={bk}", f"-DT_STAGES={1024 // bk}",
    ]
    if sys.platform == "win32":
        cmd.append("-Xcompiler=/Zc:preprocessor,/utf-8")
    cmd.extend([str(ROOT / "tests/fixtures/compile_sm100_fp8_fp4_v2_instantiate.cu"),
                "-o", str(cubin)])
    result = subprocess.run(cmd, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace", timeout=300)
    if intermediate % bk:
        assert result.returncode != 0 and "Invalid shape" in result.stdout, result.stdout
        return
    assert result.returncode == 0, result.stdout
    data = cubin.read_bytes()
    assert data.startswith(b"\x7fELF")
    # A valid but empty device binary would not exercise the template body.
    assert b".text._ZN9deep_gemm37sm100_fp8_fp4_mega_moe_inference_implI" in data


# ------------------------------------------------------------- A4: build config conflict
@pytest.mark.parametrize("skip", ["WEAVE_SKIP_CUDA_BUILD", "DG_SKIP_CUDA_BUILD"])
def test_explicit_cuda_target_with_skip_raises(skip, monkeypatch):
    import importlib

    monkeypatch.setenv("WEAVE_TARGET", "cuda")
    monkeypatch.setenv("WEAVE_SKIP_CUDA_BUILD", "0")
    monkeypatch.setenv("DG_SKIP_CUDA_BUILD", "0")
    monkeypatch.setenv(skip, "1")
    sys.modules.pop("setup", None)
    _s = importlib.import_module("setup")
    try:
        with pytest.raises(RuntimeError, match="conflicting build config"):
            _s._should_build_cuda_ext()
    finally:
        sys.modules.pop("setup", None)


def test_skip_without_explicit_cuda_target_still_returns_false(monkeypatch):
    import importlib

    monkeypatch.setenv("WEAVE_TARGET", "")
    monkeypatch.setenv("WEAVE_SKIP_CUDA_BUILD", "1")
    sys.modules.pop("setup", None)
    _s = importlib.import_module("setup")
    try:
        assert _s._should_build_cuda_ext() is False
    finally:
        sys.modules.pop("setup", None)


# ------------------------------------------------------- A5: H20 clamp / global tokens / env
def test_h20_compile_only_clamp_defaults_to_positive_infinity():
    src = (ROOT / "weave_moe/backends/nv/__init__.py").read_text()
    assert 'clamp = float("inf") if activation_clamp is None else float(activation_clamp)' in src
    host = (ROOT / "csrc/nv/apis/sm90_mega.hpp").read_text()
    assert "value_or(std::numeric_limits<float>::infinity())" in host


def test_sm90_compile_only_forwards_num_global_tokens():
    host = (ROOT / "csrc/nv/apis/sm90_mega.hpp").read_text()
    assert "args.num_global_tokens = num_global_tokens;" in host


def test_compile_only_guard_is_thread_scoped():
    src = (ROOT / "csrc/nv/jit/compile_only.hpp").read_text()
    assert "thread_local bool t_compile_only" in src
    assert "if (t_compile_only)" in src
    api = (ROOT / "csrc/nv/python_api.cpp").read_text()
    assert 'm.def("set_thread_compile_only"' in api


def test_precompile_never_mutates_the_process_global_compile_only_env():
    src = (ROOT / "weave_moe/backends/nv/__init__.py").read_text()
    assert 'os.environ["WEAVE_JIT_COMPILE_ONLY"]' not in src
    assert "_PRECOMPILE_TLS" in src


# ----------------------------------------------------------- A6: explicit config agreement
def test_explicit_config_participates_in_cross_rank_agreement():
    from weave_moe.mega import agreement

    seen = []

    class _Group:
        def size(self):
            return 2

        def rank(self):
            return 0

    buf = types.SimpleNamespace(group=_Group())
    cache = {}
    fake = types.ModuleType("torch.distributed")
    fake.all_gather_object = lambda out, val, group=None: (
        seen.append(val), out.__setitem__(slice(None), [val] * len(out)))
    torch_mod = types.ModuleType("torch")
    torch_mod.distributed = fake
    import unittest.mock as mock

    with mock.patch.dict(sys.modules, {"torch": torch_mod, "torch.distributed": fake}):
        agreement.agree_config(buf, "fp8xfp4", "explicit", {"WEAVE_GEMM1_CONFIG": "64:16"},
                               cache, kernel_base="v2")
    assert len(seen) == 1, "an explicit config must issue the identity exchange"
    assert seen[0].startswith("explicit|")
    assert "explicit:fp8xfp4" in cache
    # A changed pinned config re-agrees instead of reusing the old verdict.
    with mock.patch.dict(sys.modules, {"torch": torch_mod, "torch.distributed": fake}):
        agreement.agree_config(buf, "fp8xfp4", "explicit", {"WEAVE_GEMM1_CONFIG": "96:16"},
                               cache, kernel_base="v2")
    assert len(seen) == 2


def test_explicit_and_profile_agreement_slots_do_not_collide():
    from weave_moe.mega import agreement

    cache = {}
    buf = types.SimpleNamespace(group=types.SimpleNamespace(size=lambda: 1, rank=lambda: 0))
    agreement.agree(buf, "fp8xfp4", "hwmodel", "digest-a", cache)
    agreement.agree_config(buf, "fp8xfp4", "explicit", {"x": 1}, cache)
    assert set(cache) == {"fp8xfp4", "explicit:fp8xfp4"}
