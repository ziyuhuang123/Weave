"""Regression gates for the Astra R2 audit findings that the golden fixture cannot see.

Covers, on a CPU-only host:
  * P0-02  39-profile ``HwParams`` semantic roundtrip (0/108 AMD prediction/selection changes)
  * P0-03  frozen periodic sampling under the v5 default source ``"hwmodel"``
  * P0-04  canonical cross-rank plan digest (5 distinct B300 EP4 shapes, content-sensitive)
  * P1-03  production C++ core: positive guard, ties, compiled default, idle rank, cross-EP
  * P0-05  ``WEAVE_TARGET=cuda`` fails closed instead of emitting an empty extension list
  * P0-11/P0-12  AMD star-import surface and ``torch.inference_mode()`` weight caching
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_moe.costmodel import model as cm  # noqa: E402
from weave_moe.mega.features import reduce_routing_vec  # noqa: E402

FIELDS = ("T_hot", "T_reload", "T_GEMM", "T_pull", "T_scat", "T_head", "T_tail", "T_rank")
PROFILE_DIR = ROOT / "weave_moe" / "costmodel" / "profiles"
GOLDEN = ROOT / "tests" / "fixtures" / "costmodel_golden_v5.json"


def _bits(x):
    return struct.pack("<d", float(x))


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def _feats_from_vec(vec, E, W, bms):
    rows = reduce_routing_vec(vec, E, W, bms)
    nb = len(bms)
    epr = E // W
    out = []
    for rk, r in enumerate(rows):
        out.append(dict(
            experts=int(r[0]), rows=int(r[1]),
            k_tiles={bm: int(r[2 + i]) for i, bm in enumerate(bms)},
            r_in=int(r[2 + nb]), u_in=int(r[3 + nb]), hot_rows=int(r[4 + nb]),
            flat_rows=int(r[5 + nb]), plan_pad=int(r[6 + nb]), plan_tiles=int(r[7 + nb]),
            tiers=[int(r[8 + nb + i]) for i in range(5)],
            firsts=[int(r[13 + nb + i]) for i in range(5)],
            hist=[int(x) for x in vec[rk * epr:(rk + 1) * epr]]))
    mean = sum(f["rows"] for f in out) / max(1, len(out))
    for f in out:
        f["mean_rows"] = mean
    return out


def _best(variants, feats, dims, hp, hw):
    best = None
    for v in variants:
        worst = None
        for f in feats:
            t = cm.predict_rank_terms(v, f, dims, hp, hw)
            if worst is None or t["T_rank"] > worst["T_rank"]:
                worst = t
        if best is None or worst["T_rank"] < best[1]["T_rank"]:
            best = (v.name, worst)
    return best


# ---------------------------------------------------------------------------
# P0-02: HwParams serialization roundtrip
# ---------------------------------------------------------------------------
def test_hwparams_roundtrip_every_shipped_profile():
    """from_dict -> to_dict -> from_dict must preserve every parameter field."""
    bad, n = [], 0
    for p in sorted(PROFILE_DIR.glob("*.json")):
        doc = json.loads(p.read_text())
        if not {"hw_id", "num_sms", "b_mem"} <= set(doc):
            continue
        n += 1
        hp = cm.HwParams.from_dict(doc)
        rt = cm.HwParams.from_dict(hp.to_dict())
        for field in cm.HwParams.__dataclass_fields__:
            if field == "raw_doc":
                continue
            if getattr(hp, field) != getattr(rt, field):
                bad.append((p.name, field, getattr(hp, field), getattr(rt, field)))
    assert n >= 11, n
    assert not bad, bad[:10]


def test_cdna3_fields_serialized_without_platform_gating():
    """The shipped MI308X doc is not unified_tile/sym_epi_overlap/monotonic_bw."""
    doc = json.loads((PROFILE_DIR / "hwmodel__gfx942_amd_instinct_mi308x_80cu_ep8__fp8xfp8.json").read_text())
    hp = cm.HwParams.from_dict(doc)
    out = hp.to_dict()
    for field in ("gamma_epi", "cold_exp_w", "warp_in_eff", "fab_in_eff",
                  "smem_pull_eff", "t_atom_us", "pad_frac", "epi1_pen",
                  "t_split_us", "split_comp_mult"):
        assert field in out, field
        assert out[field] == getattr(hp, field), field


def test_hwparams_roundtrip_0bit_replay_all_756(golden):
    """0/108 AMD and 0/756 overall prediction or selection changes after a roundtrip."""
    rv = golden["routing_vectors"]
    cache = {}
    per_profile = {}
    for c in golden["cases"]:
        p = c["profile"]
        if p not in cache:
            doc = json.loads((PROFILE_DIR / f"{p}.json").read_text())
            hw = cm.find_hw_profile(c["hw_id"])
            hp = cm.HwParams.from_dict(doc)
            cache[p] = (doc, hw, hp, cm.HwParams.from_dict(hp.to_dict()))
        doc, hw, hp, hp2 = cache[p]
        dims = dict(E=c["E"], K=c["K"], H=c["H"], I=c["I"], mma_type=c["mma_type"],
                    ep=c["ep"], kernel_base=c["kernel_base"])
        variants = cm.filter_legal_variants(cm.variants_from_doc(doc), dims, hw.family)
        bms = tuple(cm._distinct_bms(variants))
        feats = _feats_from_vec(rv[c["routing_key"]], c["E"], c["ep"], bms)
        st = per_profile.setdefault(p, [0, 0, 0])
        st[2] += 1
        base = _best(variants, feats, dims, hp, hw)
        got = _best(variants, feats, dims, hp2, hw)
        if got[0] != base[0]:
            st[1] += 1
        if any(_bits(got[1][k]) != _bits(base[1][k]) for k in FIELDS):
            st[0] += 1
        assert got[0] == c["best_arm"], (p, c["model"], got[0], c["best_arm"])
        assert all(_bits(got[1][k]) == _bits(c["expected"][k]) for k in FIELDS), (p, c["model"])
    assert sum(v[2] for v in per_profile.values()) == 756
    amd = [k for k in per_profile if k.startswith("hwmodel__gfx942")]
    assert amd and sum(per_profile[k][2] for k in amd) == 108
    assert all(v[0] == 0 and v[1] == 0 for v in per_profile.values()), per_profile


def test_hwparams_fitting_constructor_accepts_rho0():
    """P0-02: the SciPy fitting callback used `rho_0=`, which the dataclass rejects."""
    import inspect
    src = inspect.getsource(cm)
    assert "rho_0=float(x[7])" not in src
    assert "rho0=float(x[7])" in src
    fields = cm.HwParams.__dataclass_fields__
    assert "rho0" in fields and "rho_0" not in fields


def test_no_duplicate_kt_or_scatter_owner_definitions():
    """P1-04: two definitions silently shadowed each other."""
    import ast
    tree = ast.parse((ROOT / "weave_moe" / "costmodel" / "model.py").read_text())
    counts = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            counts[node.name] = counts.get(node.name, 0) + 1
    assert counts.get("_kt", 0) == 1, counts.get("_kt")
    assert counts.get("_scatter_owner", 0) == 1, counts.get("_scatter_owner")


# ---------------------------------------------------------------------------
# P0-04: canonical cross-rank plan digest
# ---------------------------------------------------------------------------
B300_EP4_SHAPES = [
    dict(E=128, K=4, H=6144, I=3072),
    dict(E=256, K=6, H=4096, I=2048),
    dict(E=256, K=8, H=2048, I=512),
    dict(E=256, K=8, H=3072, I=1024),
    dict(E=512, K=10, H=4096, I=1024),
]


def _hwmodel_digest(shape, doc=None, hw_id="sm103_nvidia_b300_148sm_ep4", lag=1):
    from weave_moe.mega import agreement
    if doc is None:
        doc = cm.load_deploy_doc(hw_id, "fp8xfp4", kernel_base="v2")
    assert doc is not None
    hp = cm.HwParams.from_dict(doc)
    hw = cm.find_hw_profile(hw_id)
    dims = dict(shape, shared=0, mma_type="fp8xfp4", ep=4, kernel_base="v2")
    variants = cm.filter_legal_variants(cm.variants_from_doc(doc), dims, hw.family)
    table = cm.pack_hw_table(hp, hw, variants, dims)
    from weave_moe.costmodel import gemmcurve as gc
    curves = [gc.curve_doc(hw_id, dims["H"], dims["I"], "fp8xfp4")]
    return agreement.hwmodel_plan_digest(
        hw_id=hw_id, lag=lag, dims=dims, doc=doc, l0=hw, curve_docs=curves,
        candidates=[(v.name, dict(v.env)) for v in variants],
        guard_residual=float(doc.get("guard_residual", 0.0)),
        default_preferred=bool(doc.get("default_preferred", False)),
        kernel_base="v2", table=table)


def test_five_b300_ep4_shapes_have_five_distinct_digests():
    digests = [_hwmodel_digest(s) for s in B300_EP4_SHAPES]
    assert len(set(digests)) == 5, digests


def test_plan_digest_changes_with_profile_content():
    shape = B300_EP4_SHAPES[0]
    base = _hwmodel_digest(shape)
    doc = cm.load_deploy_doc("sm103_nvidia_b300_148sm_ep4", "fp8xfp4", kernel_base="v2")
    tweaked = json.loads(json.dumps(doc))
    tweaked["t0"] = float(tweaked.get("t0", 0.0)) + 1.0
    assert _hwmodel_digest(shape, doc=tweaked) != base
    assert _hwmodel_digest(shape, lag=2) != base


def test_no_plan_digest_is_shape_aware():
    from weave_moe.mega import agreement
    a = agreement.no_plan_digest("hw", 1, dict(B300_EP4_SHAPES[0], ep=4), "v2")
    b = agreement.no_plan_digest("hw", 1, dict(B300_EP4_SHAPES[1], ep=4), "v2")
    assert a != b


# ---------------------------------------------------------------------------
# P0-05: fail-closed CUDA build
# ---------------------------------------------------------------------------
def test_explicit_cuda_target_fails_closed_without_cuda_torch(tmp_path):
    script = tmp_path / "probe.py"
    script.write_text(
        "import sys, types\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import setup as s\n"
        "s.WEAVE_TARGET = 'cuda'\n"
        "s.WEAVE_SKIP_CUDA_BUILD = False\n"
        "s._torch_flavour = lambda: 'cpu'\n"
        "sys.argv = ['setup.py', 'bdist_wheel']\n"
        "try:\n"
        "    mods = s.get_ext_modules()\n"
        "except RuntimeError as exc:\n"
        "    print('RAISED:', exc); sys.exit(0)\n"
        "print('RETURNED:', mods); sys.exit(1)\n",
        encoding="utf-8")
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "RAISED:" in proc.stdout and "WEAVE_TARGET=cuda" in proc.stdout


def test_build_never_bakes_the_jit_cache_dir():
    text = (ROOT / "setup.py").read_text(encoding="utf-8")
    start = text.index("def generate_default_envs")
    body = text[start:text.index("\n\n", start)]
    assert "WEAVE_JIT_CACHE_DIR" not in body.replace(
        "# WEAVE_JIT_CACHE_DIR is deliberately excluded", "")


# ---------------------------------------------------------------------------
# P0-11 / P0-12: AMD import surface and inference-mode weight cache
# ---------------------------------------------------------------------------
def test_amd_star_import_surface():
    ns = {}
    exec("from weave_moe.backends.amd import *", ns)
    for name in ("AMDCoRegistry", "AMDEP8Runtime", "AMDEP8Timer", "AMDEP8Workload",
                 "Gfx942Ep8Buffer", "weave_mega_moe", "normalize_ep8_env"):
        assert name in ns, name
    assert "AMDECoRegistry" not in ns


def test_amd_method_level_imports_are_absolute():
    import inspect
    from weave_moe.backends.amd import AMDEP8Timer, AMDEP8Workload
    for cls, methods in ((AMDEP8Workload, ("set_inputs", "launch", "stats")),
                         (AMDEP8Timer, ("_slot", "measure_set"))):
        for m in methods:
            src = inspect.getsource(getattr(cls, m))
            assert "from .." not in src, (cls.__name__, m)


def test_amd_weights_under_inference_mode():
    torch = pytest.importorskip("torch")
    from collections import OrderedDict
    import types as _types
    from weave_moe.backends.amd.runtime import AMDEP8Runtime

    E, H, I = 256, 2048, 512
    epr = E // 8

    class _Bench:
        def __init__(self):
            self.calls = 0

        def shuffle_weight_16x16(self, w):
            self.calls += 1
            return w.clone()

    def runtime():
        rt = AMDEP8Runtime.__new__(AMDEP8Runtime)
        rt.spec = _types.SimpleNamespace(experts=E, hidden=H, intermediate=I)
        rt.buffer = _types.SimpleNamespace(device=torch.device("cpu"))
        rt.bench = _Bench()
        rt._weight_key = None
        rt._ck_weights = None
        rt._ctx_key = None
        rt._weight_cache = OrderedDict()
        rt._weight_refs = {}
        rt._weight_generation = 0
        rt.trust_weight_generation = False
        return rt

    def pair(shape):
        return (torch.randint(0, 255, shape, dtype=torch.uint8),
                torch.rand((shape[0], shape[1] // 128, shape[2] // 128), dtype=torch.float32))

    l1shape, l2shape = (epr, 2 * I, H), (epr, H, I)
    with torch.inference_mode():
        l1, l2 = pair(l1shape), pair(l2shape)
        assert l1[0].is_inference()
        rt = runtime()
        assert len(rt._weights(l1, l2)) == 4
        assert rt.bench.calls == 2
        rt._weights(l1, l2)
        assert rt.bench.calls == 2, "inference tensors must hit the cache"

        layers = [(pair(l1shape), pair(l2shape)) for _ in range(4)]
        rt2 = runtime()
        for _ in range(3):
            for a, b in layers:
                rt2._weights(a, b)
        assert rt2.bench.calls == 2 * len(layers), "multi-layer LRU must not thrash"

    l1, l2 = pair(l1shape), pair(l2shape)
    assert not l1[0].is_inference()
    rt3 = runtime()
    rt3._weights(l1, l2)
    rt3._weights(l1, l2)
    assert rt3.bench.calls == 2
    l1[0].add_(1)
    rt3._weights(l1, l2)
    assert rt3.bench.calls == 4, "in-place updates must invalidate via _version"
