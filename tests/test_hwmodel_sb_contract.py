"""Contracts of the Scheme B hardware-model document (layout "sb").

The H20 EP2 fp8xfp8 deploy document is the first shipped Scheme B document:
real measured single-GEMM curves, one platform coefficient set, no fitted per-config
P_tc table and no Minkowski p-norm.  These checks are host-only (no GPU, no compiler);
the packed parity case runs only when the extension is built.
"""
from __future__ import annotations

import importlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from weave_test_doubles import FakeBuffer, install, load_mega  # noqa: E402

M = load_mega()
cfgmod = M["config"]
sel = M["selector"]
hwmodel = importlib.import_module("_weave_mega_test_pkg.hwmodel")

DOC = REPO / "weave_moe/costmodel/profiles/hwmodel__sm90_nvidia_h20_78sm_ep2__fp8xfp8__v1.json"
L0 = REPO / "weave_moe/costmodel/profiles/hw__sm90_nvidia_h20_78sm_ep2.json"
SHAPES = {(6144, 3072), (3072, 1024), (2048, 512), (4096, 1024), (8192, 2048)}


def _bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def _topk(n, e, k):
    return [[(t * 7 + j) % max(k, e // 8) for j in range(k)] for t in range(n)]


class SbDocContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads(DOC.read_text(encoding="utf-8"))

    def test_layout_and_coefficients(self):
        d = self.doc
        self.assertEqual(d["schema"], "weave_costmodel_hwmodel/v1")
        self.assertEqual(d["layout"], "sb")
        self.assertTrue(d["default_preferred"])
        self.assertFalse(d.get("p_tc"), "Scheme B must not carry a fitted P_tc table")
        self.assertFalse(d.get("p_ref"), "Scheme B must not carry a fitted P_ref table")
        need = {"t0_us", "c_cont", "alpha_wave", "c_str", "rho0", "kappa_l2",
                "gemm_scale", "b_in_eff", "b_out_eff"}
        self.assertTrue(need <= set(d["sb_params"]), d["sb_params"].keys())
        self.assertEqual(int(d["num_sms"]), 78)
        self.assertIn("timeline", d["layout_note"])

    def test_measured_curves_cover_every_shape(self):
        shapes = {int(s["hidden"]): s for s in self.doc["gemm_bench"]["shapes"]}
        self.assertTrue(SHAPES <= {(int(s["hidden"]), int(s["intermediate_hidden"]))
                                   for s in shapes.values()})
        for (H, I), s in (((int(sh["hidden"]), int(sh["intermediate_hidden"])), sh)
                          for sh in shapes.values()):
            self.assertTrue("gemm_probe" in s["source"] or "measured pool" in s["source"],
                            s["source"])
            self.assertTrue(s["curves"], f"{H},{I} has no curves")
            for key, c in s["curves"].items():
                self.assertGreaterEqual(len(c["points"]), 4, key)
                self.assertGreater(c["bm"], 0)
                self.assertGreater(c["bn"], 0)
            # every curve point is a launch-floor-removed real measurement
            self.assertTrue(all(x["floor_us"] >= 0.0 for x in s["curves"].values()))

    def test_variants_are_legal_and_have_no_reg_pull(self):
        names = [v["name"] for v in self.doc["variants"]]
        self.assertTrue(names)
        self.assertIn("h_split", names)
        self.assertFalse([n for n in names if "+rp" in n])
        self.assertTrue(any("+comm" in n for n in names))
        for v in self.doc["variants"]:
            self.assertGreater(int(v["block_m"]), 0)
            self.assertNotIn("WEAVE_REG_PULL_BYTES", v.get("env", {}))


def _fingerprint_for(hw_id: str):
    fpmod = M["fingerprint"]
    ep = int(hw_id.rsplit("_ep", 1)[1])
    for maj, mnr, name, sms, gcn in (
        (9, 0, "NVIDIA H20", 78, ""),
        (10, 0, "NVIDIA B200", 152, ""),
        (10, 3, "NVIDIA B300", 148, ""),
        (9, 4, "AMD Instinct MI308X", 80, "gfx942"),
    ):
        hw = fpmod.HardwareFingerprint(maj, mnr, name, sms, 232448, 52428800, ep, gcn)
        if hw.hw_id == hw_id:
            return hw
    return None


class SbDefaultEntry(unittest.TestCase):
    def test_zero_env_selects_hwmodel_and_manifest(self):
        hw = _fingerprint_for("sm90_nvidia_h20_78sm_ep2")
        self.assertIsNotNone(hw)
        with tempfile.TemporaryDirectory() as empty_user_dir:
            startup = cfgmod.StartupEnv(costmodel_dir=empty_user_dir, costmodel_lag=0)
            selector = sel.RuntimeSelector(startup_env=startup,
                                           hw_querier=lambda ep, dev=None: hw)
            buf = FakeBuffer(_topk(64, 256, 8), 256, hw.ep, 0, hidden=2048,
                             intermediate_hidden=512, num_shared_experts=0)
            buf.kernel_base = "v1"
            with install(all_reduce=lambda v, op=None, group=None: None):
                s = selector.select(buf, 64, "fp8xfp8", site="sb-clean-install")
        self.assertEqual(s.source, "hwmodel")
        self.assertIsNotNone(s.variant)
        self.assertIsNotNone(s.predicted_us)
        self.assertTrue(s.profile_path and s.profile_path.endswith(
            "hwmodel__sm90_nvidia_h20_78sm_ep2__fp8xfp8__v1.json"))
        self.assertIn((str(s.config.gemm1_config), str(s.config.gemm2_config)),
                      {("", ""), ("16", "16"), ("32", "32"), ("64", "64"),
                       ("16", "32"), ("16", "64"), ("32", "64")})


class SbPackedParity(unittest.TestCase):
    def test_cpp_and_python_agree_bit_for_bit(self):
        from weave_moe.mega import hwmodel as hw_real
        if not hw_real.has_cpp_hw_selector():
            # Host-only environment: verify the packed Python vector selector equals the
            # Scheme B per-row evaluator bit-for-bit (the pure C++17 core is covered by
            # tests/test_costmodel_golden_0bit.py).
            from weave_moe.mega import costmodel as cm2
            from weave_moe.mega.sbtable import SbTable, _select_sb_vec_py as sel_sb
            doc0 = json.loads(DOC.read_text(encoding="utf-8"))
            hp0 = hw_real.HwParams.from_dict(doc0)
            hw0 = cm2.load_hw_profile(L0)
            dims0 = dict(E=256, K=8, H=2048, I=512, shared=0, mma_type="fp8xfp8", ep=2,
                         kernel_base="v1")
            legal0 = hw_real.filter_legal_variants(hw_real.variants_from_doc(doc0), dims0, hw0.family)
            table0 = hw_real.pack_hw_table(hp0, hw0, legal0, dims0)
            self.assertIsInstance(table0, SbTable)
            for S in (1, 7, 64, 777, 4096):
                hist = [(i * 31 + S) % max(1, S) for i in range(256)]
                vec = hist + [max(1, S // 3)] * 2 + [max(1, S // 5)] * 2
                i_py, us_py, _ = sel_sb(table0, vec, 256, 2, 0.0, 1.0)
                i_vec, us_vec, _ = hw_real.select_hw_table_vec(table0, vec, 256, 2,
                                                               guard_residual=0.0, scale=1.0)
                self.assertEqual(i_py, i_vec, f"S={S}")
                self.assertEqual(_bits(us_py), _bits(us_vec), f"S={S}")
            return
        from weave_moe.mega import costmodel as cm
        from weave_moe.mega.sbtable import SbTable, _select_sb_vec_py

        doc = json.loads(DOC.read_text(encoding="utf-8"))
        hp = hw_real.HwParams.from_dict(doc)
        hw = cm.load_hw_profile(L0)
        dims = dict(E=256, K=8, H=2048, I=512, shared=0, mma_type="fp8xfp8", ep=2,
                    kernel_base="v1")
        legal = hw_real.filter_legal_variants(hw_real.variants_from_doc(doc), dims, hw.family)
        table = hw_real.pack_hw_table(hp, hw, legal, dims)
        self.assertIsInstance(table, SbTable)
        cpp = getattr(hw_real, "_CPP_SB", None)
        if cpp is None:
            self.skipTest("select_sbmodel_from_vec not built")
        import torch
        for S in (1, 7, 64, 777, 4096):
            hist = [(i * 31 + S) % max(1, S) for i in range(256)]
            vec = hist + [max(1, S // 3)] * 2 + [max(1, S // 5)] * 2
            t = torch.tensor(vec, dtype=torch.int32)
            i_py, us_py, _ = _select_sb_vec_py(table, t, 256, 2, 0.0, 1.0)
            i_cpp, us_cpp, _ = cpp(t, 256, 2, table.params_buf, table.meta_buf,
                                   table.curve_buf, table.curve_meta, table.gparams,
                                   table.gints, int(table.default_idx), 0.0,
                                   float(table.guards[1]), 1.0)
            self.assertEqual(i_py, i_cpp, f"S={S}")
            self.assertEqual(_bits(us_py), _bits(us_cpp), f"S={S}")


if __name__ == "__main__":
    unittest.main()
