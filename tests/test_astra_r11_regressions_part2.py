"""Astra Round 11 regressions (part 2): P0-2 selector pins, P0-3 rows ABI, P1-5b comment truthfulness."""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import threading
import types
from pathlib import Path
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _lockstep_debug_mode(monkeypatch):
    """Opt this module into per-step cross-rank lockstep checking (debug mode).

    These regressions exercise the per-step lockstep protocol (every eager call
    exchanges mode/plan/S across ranks).  Since R15 that protocol is opt-in via
    ``WEAVE_LOCKSTEP_VERIFY=1``; the production default issues zero per-step
    collectives (see test_entry_overhead_contracts.py / test_amd_ep8_host_caching.py).
    Selectors read the flag at construction, and every test here builds its own.
    """
    monkeypatch.setenv("WEAVE_LOCKSTEP_VERIFY", "1")


class ThreadDist:
    def __init__(self, world: int):
        self.world = int(world)
        self._bar = threading.Barrier(world)
        self._lock = threading.Lock()
        self._slots: list = [None] * world
        self.counts = [0] * world

    def all_gather_object(self, out, obj, group=None):
        rank = int(group.rank())
        with self._lock:
            self.counts[rank] += 1
            self._slots[rank] = obj
        self._bar.wait()
        for i in range(self.world):
            out[i] = self._slots[i]
        self._bar.wait()


def _group(world, rank):
    return types.SimpleNamespace(size=lambda: world, rank=lambda: rank)


def _run_threads(world, fn):
    results = [None] * world
    errors = [None] * world

    def worker(rank):
        try:
            results[rank] = fn(rank)
        except Exception as exc:  # noqa: BLE001
            errors[rank] = exc

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "a rank hung in a collective (desync)"
    return results, errors


def _broken(errors):
    return sum(1 for e in errors if isinstance(e, threading.BrokenBarrierError))


def _bits(x: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', float(x)))[0]:016x}"


# --------------------------------------------------------------------------- P0-2
class _SelBuf:
    def __init__(self, world, rank):
        self.group = _group(world, rank)


def _sel_env():
    from weave_moe.mega import config as cfgmod
    return cfgmod.StartupEnv(costmodel_enabled=False, costmodel_lag=0)


def test_p0_2_site_swap_divergence_is_blocked_by_eager_lockstep():
    from weave_moe.costmodel.selector import RuntimeSelector
    from weave_moe.mega import config as cfgmod

    world = 2
    dist = ThreadDist(world)
    bar = threading.Barrier(world)
    cfg_a = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
    cfg_b = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "128:32:128"})

    def call(rank):
        s = RuntimeSelector(startup_env=_sel_env())
        buf = _SelBuf(world, rank)
        deltas, outcomes = [], []

        def step(site, cfg):
            before = dist.counts[rank]
            try:
                sel = s.select(buf, 16, "fp8xfp4", site=site, config=cfg,
                               num_global_tokens=64, is_capturing=False)
                outcomes.append(("ok", sel.source))
            except RuntimeError as exc:
                outcomes.append(("raised", str(exc)))
            deltas.append(dist.counts[rank] - before)
            bar.wait(timeout=15)

        step(10, cfg_a) if rank == 0 else step(11, cfg_a)
        step(11, cfg_b) if rank == 0 else step(10, cfg_b)
        before = dist.counts[rank]
        try:
            sel = s.select(buf, 16, "fp8xfp4", site=10, num_global_tokens=64,
                           is_capturing=True)
            cap = ("ok", sel.source)
        except RuntimeError as exc:
            cap = ("raised", str(exc))
        deltas.append(dist.counts[rank] - before)
        bar.wait(timeout=15)
        return outcomes, deltas, cap

    with mock.patch("torch.distributed.all_gather_object", dist.all_gather_object):
        results, errors = _run_threads(world, call)
    assert errors == [None, None], errors
    assert _broken(errors) == 0
    for r in results:
        assert [o[0] for o in r[0]] == ["raised", "raised"], r
        assert r[1] == [1, 1, 0], r
        assert r[2][0] == "raised", r
    assert len({r[2][1] for r in results}) == 1, "capture outcomes diverged"


def test_p0_2_manual_pin_requires_verification_and_matches_across_ranks():
    from weave_moe.costmodel.selector import RuntimeSelector
    from weave_moe.mega import config as cfgmod

    cfg_a = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "64:16:128"})
    cfg_b = cfgmod.WeaveConfig.from_env({"WEAVE_GEMM1_CONFIG": "128:32:128"})
    # Single-rank: manual pin is refused at capture until verify_pins().
    s = RuntimeSelector(startup_env=_sel_env())
    buf = _SelBuf(1, 0)
    s.pin(buf, cfg_a, site=3, bucket=16, precision="fp8xfp4", num_global_tokens=64)
    with pytest.raises(RuntimeError, match="unverified"):
        s.select(buf, 16, "fp8xfp4", site=3, num_global_tokens=64, is_capturing=True)
    s.verify_pins(buf)
    assert s.select(buf, 16, "fp8xfp4", site=3, num_global_tokens=64,
                    is_capturing=True).source == "graph_pinned"

    # Two-rank mismatch: verify_pins raises identically on both ranks.
    world = 2
    dist = ThreadDist(world)
    bar = threading.Barrier(world)

    def mismatch(rank):
        sel = RuntimeSelector(startup_env=_sel_env())
        b = _SelBuf(world, rank)
        sel.pin(b, cfg_a if rank == 0 else cfg_b, site=3, bucket=16,
                precision="fp8xfp4", num_global_tokens=64)
        before = dist.counts[rank]
        try:
            sel.verify_pins(dist, b.group)
            return "ok", dist.counts[rank] - before
        except RuntimeError as exc:
            return str(exc), dist.counts[rank] - before

    results, errors = _run_threads(world, mismatch)
    assert errors == [None, None], errors
    assert all(isinstance(r[0], str) and r[0] != "ok" and "differ across ranks" in r[0]
               for r in results), results
    assert [r[1] for r in results] == [1, 1], results

    # Two-rank identical pin: verify succeeds, capture returns graph_pinned on both
    # with zero capture collectives.
    dist2 = ThreadDist(world)
    bar2 = threading.Barrier(world)

    def agree(rank):
        sel = RuntimeSelector(startup_env=_sel_env())
        b = _SelBuf(world, rank)
        sel.pin(b, cfg_a, site=3, bucket=16, precision="fp8xfp4", num_global_tokens=64)
        sel.verify_pins(dist2, b.group)
        bar2.wait(timeout=15)
        before = dist2.counts[rank]
        got = sel.select(b, 16, "fp8xfp4", site=3, num_global_tokens=64, is_capturing=True)
        return got.source, dist2.counts[rank] - before

    results2, errors2 = _run_threads(world, agree)
    assert errors2 == [None, None], errors2
    assert results2 == [("graph_pinned", 0), ("graph_pinned", 0)], results2


def test_p0_2_s_less_auto_pin_is_refused_at_capture():
    from weave_moe.costmodel.selector import RuntimeSelector

    s = RuntimeSelector(startup_env=_sel_env())
    buf = _SelBuf(1, 0)
    s.select(buf, 16, "fp8xfp4", site=5, num_global_tokens=None, is_capturing=False)
    with pytest.raises(RuntimeError, match="S"):
        s.select(buf, 16, "fp8xfp4", site=5, num_global_tokens=None, is_capturing=True)
    with pytest.raises(RuntimeError, match="S"):
        s.select(buf, 16, "fp8xfp4", site=5, num_global_tokens=64, is_capturing=True)


# --------------------------------------------------------------------------- P0-3
def _load_hw_table(hwid, ep, tmp_path, mma="fp8xfp8"):
    from weave_moe.costmodel import explain as ex, model as cm
    from weave_moe.mega import config as cfgmod, planload as pl

    env = cfgmod.StartupEnv(costmodel_enabled=True, costmodel_dir=str(tmp_path))
    hw = ex._fingerprint_from_l0(json.loads(cm.resolve_hw_profile_path(hwid).read_text()), ep)
    buf = types.SimpleNamespace(
        num_experts=256, num_topk=8, hidden=2048, intermediate_hidden=512,
        num_shared_experts=0, num_max_tokens_per_rank=128, group=_group(ep, 0))
    loaded, _ = pl.hwmodel_plan(env, hw, buf, mma, "v1", threading.Lock(), {})
    assert loaded is not None
    return loaded.hwmodel["table"], loaded.hwmodel["variants"]


def _cpp_hex_list(values):
    if not values:
        return "{}"
    return "{" + ",".join(float(v).hex() for v in values) + "}"


def _cpp_int_list(values):
    return "{" + ",".join(str(int(v)) for v in values) + "}"


def _cpp_source(table, rows, hists, ep, tiered):
    n_bm = len(table.bms)
    stride = len(rows[0])
    world = len(rows)
    flat_rows = [int(v) for r in rows for v in r]
    params = list(table.params_buf)
    meta = list(table.meta_buf)
    adtab = list(table.adtab_buf)
    common = f"""
  const int n_bm = {n_bm}, world = {world}, stride = {stride}, num_variants = {table.num_variants};
  const int default_idx = {table.default_idx};
  std::int32_t bms[] = {_cpp_int_list(table.bms)};
  std::vector<double> params = {_cpp_hex_list(params)};
  std::vector<int32_t> meta = {_cpp_int_list(meta)};
  std::vector<double> adtab = {_cpp_hex_list(adtab)};
  std::vector<int64_t> rows_full = {_cpp_int_list(flat_rows)};
  std::vector<int64_t> hists = {_cpp_int_list(list(hists))};
  std::vector<int64_t> rows_17(world * (stride - 1));
  for (int j = 0; j < world; ++j)
    for (int c = 0; c < stride - 1; ++c)
      rows_17[j * (stride - 1) + c] = rows_full[j * stride + c];
  const int stride17 = stride - 1;
  std::vector<int64_t> rows_14(world * 14);
  for (int j = 0; j < world; ++j)
    for (int c = 0; c < 14; ++c)
      rows_14[j * 14 + c] = rows_full[j * stride + c];
"""
    if tiered:
        body = f"""
  auto sel = select_sb_amd_core(rows_full.data(), world, stride, n_bm,
      params.data(), meta.data(), adtab.data(), num_variants, default_idx, -1, 0.0);
  auto terms = weave_select_sb_terms(rows_full.data(), world, stride, n_bm,
      params.data(), meta.data(), adtab.data(), num_variants, default_idx, -1, 0.0);
  if (std::get<0>(sel) != terms.index || bits(std::get<1>(sel)) != bits(terms.terms.T_rank))
    return 2;
  int rej17 = 0, rej14 = 0, rejworld = 0;
  try {{ select_sb_amd_core(rows_17.data(), world, stride17, n_bm, params.data(), meta.data(),
      adtab.data(), num_variants, default_idx, -1, 0.0); }} catch (const std::runtime_error&) {{ rej17 = 1; }}
  try {{ select_sb_amd_core(rows_14.data(), world, 14, n_bm, params.data(), meta.data(),
      adtab.data(), num_variants, default_idx, -1, 0.0); }} catch (const std::runtime_error&) {{ rej14 = 1; }}
  try {{ select_sb_amd_core(rows_full.data(), world - 1, stride, n_bm, params.data(), meta.data(),
      adtab.data(), num_variants, default_idx, -1, 0.0); }} catch (const std::runtime_error&) {{ rejworld = 1; }}
  std::printf("idx=%d us=%s rej17=%d rej14=%d rejworld=%d\\n", std::get<0>(sel),
      bits(std::get<1>(sel)).c_str(), rej17, rej14, rejworld);
  return (rej17 && rej14 && rejworld) ? 0 : 3;
"""
    else:
        body = f"""
  auto sel = select_hwmodel_core(rows_full.data(), world, stride, n_bm,
      params.data(), meta.data(), adtab.data(), bms, num_variants, default_idx, -1, 0.0,
      hists.data(), {ep});
  auto terms = weave_select_hw_terms(rows_full.data(), world, stride, n_bm,
      params.data(), meta.data(), adtab.data(), bms, num_variants, default_idx, -1, 0.0,
      hists.data(), {ep});
  if (std::get<0>(sel) != terms.index || bits(std::get<1>(sel)) != bits(terms.terms.T_rank))
    return 2;
  int rej17 = 0, rej14 = 0, rejworld = 0;
  try {{ select_hwmodel_core(rows_17.data(), world, stride17, n_bm, params.data(), meta.data(),
      adtab.data(), bms, num_variants, default_idx, -1, 0.0, hists.data(), {ep}); }} catch (const std::runtime_error&) {{ rej17 = 1; }}
  try {{ select_hwmodel_core(rows_14.data(), world, 14, n_bm, params.data(), meta.data(),
      adtab.data(), bms, num_variants, default_idx, -1, 0.0, hists.data(), {ep}); }} catch (const std::runtime_error&) {{ rej14 = 1; }}
  try {{ select_hwmodel_core(rows_full.data(), world - 1, stride, n_bm, params.data(), meta.data(),
      adtab.data(), bms, num_variants, default_idx, -1, 0.0, hists.data(), {ep}); }} catch (const std::runtime_error&) {{ rejworld = 1; }}
  std::printf("idx=%d us=%s rej17=%d rej14=%d rejworld=%d\\n", std::get<0>(sel),
      bits(std::get<1>(sel)).c_str(), rej17, rej14, rejworld);
  return (rej17 && rej14 && rejworld) ? 0 : 3;
"""
    return f"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "csrc/common/routing_cost_core.hpp"
static std::string bits(double x) {{
  uint64_t u = 0; std::memcpy(&u, &x, sizeof u);
  char b[32]; std::snprintf(b, sizeof b, "%016llx", (unsigned long long)u);
  return b;
}}
int main() {{
{common}
{body}
}}
"""


def test_p0_3_strict_cpp_rows_abi_rejects_short_rows_and_wrong_world(tmp_path):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no host C++ compiler")
    from weave_moe.costmodel import model as cm
    from weave_moe.mega import features as ft

    cases = [("sm103_nvidia_b300_148sm_ep2", 2, "fp8xfp4"),
             ("gfx942_amd_instinct_mi308x_80cu_ep8", 8, "fp8xfp8")]
    for hwid, ep, mma in cases:
        table, variants = _load_hw_table(hwid, ep, tmp_path, mma)
        bms = tuple(cm._distinct_bms(variants))
        vec = [((3 * 7 + j * 13) % 11) for j in range(256)] + [0] * (2 * ep)
        rows = ft.reduce_routing_vec(vec, 256, ep, bms)
        assert all(len(r) == 18 + len(bms) for r in rows)
        epr = 256 // ep
        tiered = getattr(table, "layout", "") == "tiered5"
        if tiered:
            idx, us, _ = cm._select_amd_rows_py(table, rows, -1, 0.0)
        else:
            idx, us, _ = cm._select_hw_rows_py(table, rows, -1, 0.0,
                                               hists=vec[:256], epr=epr)
        src = tmp_path / f"rows_{ep}_{mma}.cpp"
        src.write_text(_cpp_source(table, rows, vec[:256], epr, tiered), encoding="utf-8")
        exe = tmp_path / f"rows_{ep}_{mma}"
        proc = subprocess.run([cxx, "-O2", "-std=c++17", "-ffp-contract=off",
                               "-I", str(ROOT), str(src), "-o", str(exe)],
                              capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, proc.stderr
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
        assert run.returncode == 0, run.stdout + run.stderr
        fields = dict(tok.split("=", 1) for tok in run.stdout.strip().split())
        assert int(fields["idx"]) == idx
        assert fields["us"] == _bits(us), (hwid, fields["us"], _bits(us))
        assert fields["rej17"] == "1" and fields["rej14"] == "1" and fields["rejworld"] == "1"


def test_p0_3_python_tiered5_short_rows_never_fall_back(tmp_path):
    from weave_moe.costmodel import model as cm
    from weave_moe.mega import features as ft

    table, variants = _load_hw_table("gfx942_amd_instinct_mi308x_80cu_ep8", 8, tmp_path)
    assert getattr(table, "layout", "") == "tiered5"
    bms = tuple(cm._distinct_bms(variants))
    vec = [((3 * 7 + j * 13) % 11) for j in range(256)] + [0] * 16
    rows = ft.reduce_routing_vec(vec, 256, 8, bms)
    short = [list(r[:17 + len(bms)]) for r in rows]
    with pytest.raises(ValueError, match="width"):
        cm._select_amd_rows_py(table, short, -1, 0.0)


# --------------------------------------------------------------------------- P1-5b
def test_p1_5b_flagged_comments_are_truthful():
    model = (ROOT / "weave_moe" / "costmodel" / "model.py").read_text(encoding="utf-8")
    head = model.split('"""', 2)[1]
    assert "weave_moe/costmodel/" in head
    assert "weave_moe/mega/features.py" in head
    assert "lazy `import torch`" in head or "lazy ``import torch``" in head
    assert "weave_moe/mega/hwprobe.py" not in head
    assert "weave_moe/mega/costmodel_calibrate.py" not in head
    assert "four-step" in head

    agreement = (ROOT / "weave_moe" / "mega" / "agreement.py").read_text(encoding="utf-8")
    assert "site" in agreement and "verify_pins" in agreement
    assert "positive S" in agreement
    assert "site_identity" in agreement
    assert "tokens_uniform=True" in agreement

    runtime = (ROOT / "weave_moe" / "backends" / "amd" / "runtime.py").read_text(encoding="utf-8")
    assert "normal completed path issues exactly three collectives" in runtime
    assert "first-round status exchange" in runtime

    sglang = (ROOT / "integrations" / "sglang" / "weave_moe_backend.py").read_text(encoding="utf-8")
    assert "optional top-level ``try/except``" in sglang
    assert "sglang.srt.layers.moe.moe_runner.base" in sglang
    assert "degrades gracefully" in sglang
    assert "deferred into runtime helpers" in sglang

    core = (ROOT / "csrc" / "common" / "routing_cost_core.hpp").read_text(encoding="utf-8")
    assert "strict 18+n_bm Rows ABI" in core
    assert "select_hwmodel_compact_core" in core

    nv = (ROOT / "weave_moe" / "backends" / "nv" / "__init__.py").read_text(encoding="utf-8")
    assert "weave_moe/costmodel/selector.py" in nv
    assert "weave_moe/mega/selector.py" not in nv
    assert "fails closed instead of falling back to compiled" in nv
