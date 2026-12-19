"""Runtime-explainability contract (GOAL_SELX item 2).

Covers ``weave_moe/mega/{hwmodel,explain,selector}.py`` and the ``weave-moe explain`` CLI:

* the per-term decomposition is bit-identical to the shipped ``predict_rank_us``;
* the explanation's recomputed prediction and ranking agree with the runtime C++
  ``_C.select_hwmodel_from_vec`` to 1e-6 us (bit-exact on the compiled path), for the winner
  and for every candidate individually;
* the object is pure Python / JSON-serializable and carries every required section;
* the hot path never builds one: selection issues no extra collective, no D2H and no
  explanation work, and ``explain_last_selection`` describes the step that actually ran.

Runs on a CPU-only host (Python fallback); when ``_C`` is compiled it additionally forces the
C++ entry point, which is the gate the goal asks for.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from weave_moe.mega import costmodel as cm, hwmodel as hm, explain as ex  # noqa: E402
from weave_moe.mega import gemmcurve as gc  # noqa: E402
from weave_moe.mega import measured as ms  # noqa: E402

HW_ID = "sm103_nvidia_b300_148sm_ep2"
SHAPES = [(512, 10, 8192, 2048), (896, 16, 7168, 3072)]
LEVELS = [2, 4, 8, 64, 512, 2048, 32768, 65536, 131072]
BOTTLENECKS = {"memory_bound", "compute_bound", "comm_pull_bound",
               "comm_scatter_bound", "launch_bound"}
TERM_KEYS = ("T_mma_mem", "T_mma_tc", "T_epi", "T_comp", "T_pull", "T_scat",
             "T_hoff", "T0", "predicted_us")


def _l0():
    hw = cm.find_hw_profile(HW_ID)
    assert hw is not None, f"bundled L0 profile for {HW_ID} missing"
    return hw


def _plan(E, K, H, I):
    doc = hm.load_deploy_doc(HW_ID, "fp8xfp4", kernel_base="v2")
    assert doc is not None
    hp = hm.HwParams.from_dict(doc)
    hw = _l0()
    dims = dict(E=E, K=K, H=H, I=I, shared=0, mma_type="fp8xfp4", ep=2, kernel_base="v2")
    variants = hm.filter_legal_variants(hm.variants_from_doc(doc), dims, hw.family)
    return hp, hw, dims, variants


def _buffer_cap(S):
    from weave_moe import _C
    cap = max((S + 1) // 2, 16)
    alignment = int(_C.get_token_alignment_for_mega_moe())
    return (cap + alignment - 1) // alignment * alignment


def _vec(rng, E, W, S, K):
    """A random but realizable global routing vector at S tokens (hot-expert skew varies)."""
    hot = rng.choice([1, 4, 32, E // W])
    hist = [0] * E
    epr = E // W
    for _ in range(S * K):
        if rng.random() < 0.6:
            hist[rng.randrange(hot) + rng.randrange(W) * epr] += 1
        else:
            hist[rng.randrange(E)] += 1
    rows = sum(hist)
    r_in = [int(rows * (W - 1) / W * rng.uniform(0.8, 1.0)) // W] * W
    u_in = [max(1, int(r * rng.uniform(0.3, 1.0))) for r in r_in]
    return hist + r_in + u_in


class TermsParity(unittest.TestCase):
    def test_terms_predicted_us_is_bit_identical(self):
        rng = random.Random(20261208)
        n = 0
        for E, K, H, I in SHAPES:
            hp, hw, dims, variants = _plan(E, K, H, I)
            bms = hm._distinct_bms(variants)
            for S in LEVELS:
                feats = cm.balanced_expected_features(2, E, K, S, bms)
                vec = _vec(rng, E, 2, S, K)
                feats2 = ex._features(vec, E, 2, bms)
                for v in variants:
                    for f in feats + feats2:
                        t = hm.predict_rank_terms(v, f, dims, hp, hw)
                        self.assertEqual(t["predicted_us"], hm.predict_rank_us(v, f, dims, hp, hw))
                        self.assertIn(t["bottleneck"], BOTTLENECKS)
                        for k in TERM_KEYS:
                            self.assertIn(k, t)
                        n += 1
        self.assertGreater(n, 1000)

    def test_terms_recompose_to_the_formula(self):
        """GOAL_SCHB: T_head + max(comp,comm) + c_cont*min(comp,comm) + T_tail, no p-norm."""
        for E, K, H, I in SHAPES:
            hp, hw, dims, variants = _plan(E, K, H, I)
            bms = hm._distinct_bms(variants)
            feats = cm.balanced_expected_features(2, E, K, 4096, bms)
            for v in variants[:6]:
                t = hm.predict_rank_terms(v, feats[0], dims, hp, hw)
                comp, comm = t["T_comp"], t["T_comm"]
                mid = max(comp, comm) + hp.c_cont * min(comp, comm)
                self.assertEqual(t["T_mid"], mid)
                self.assertEqual(t["predicted_us"], t["T_head"] + mid + t["T_tail"])
                self.assertGreaterEqual(t["predicted_us"], t["T_head"])
                self.assertGreaterEqual(t["Q_wave"], 1.0)


class CppEquivalenceGate(unittest.TestCase):
    """The explanation must agree with the runtime compiled selector, not approximate it."""

    def _check(self, E, K, H, I, S, vec, scale=1.0):
        hp, hw, dims, variants = _plan(E, K, H, I)
        bms = hm._distinct_bms(variants)
        feats = ex._features(vec, E, 2, bms)
        table = hm.pack_hw_table(hp, hw, variants, dims)
        guard = float(hm.load_deploy_doc(HW_ID, "fp8xfp4", kernel_base="v2").get("guard_residual", 0.0))
        idx, us, _ = hm.select_hw_table_vec(table, vec, E, 2, guard_residual=guard, scale=scale)
        exp = ex.build_explanation(E=E, K=K, H=H, I=I, ep=2, mma_type="fp8xfp4",
                                   kernel_base="v2", hw=ex._fingerprint_from_l0(
                                       json.loads(Path(cm.resolve_hw_profile_path(HW_ID)).read_text()), 2),
                                   vec=vec, S=S, routing_form="flat_vector", scale=scale)
        p = exp.parity
        self.assertTrue(p["cpp_available"], "compiled selector must be present for this gate")
        self.assertTrue(p["pass"], json.dumps({k: p[k] for k in
                                               ("index_match", "max_abs_diff_us", "winner_abs_diff_us")}))
        self.assertEqual(p["cpp_index"], idx)
        self.assertLessEqual(abs(p["cpp_predicted_us"] - us), 1e-6)
        self.assertLessEqual(p["max_abs_diff_us"], 1e-6)
        # every candidate individually, through the same C++ entry
        self.assertEqual(len(p["per_candidate"]), len(variants))
        for c in p["per_candidate"]:
            self.assertLessEqual(c["abs_diff_us"], 1e-6, c["name"])
        cpp_ranking = [c["name"] for c in sorted(p["per_candidate"],
                                                 key=lambda c: c["cpp_us"])]
        self.assertEqual(p["cpp_ranking"], cpp_ranking)
        self.assertEqual(p["python_ranking"], cpp_ranking)
        self.assertTrue(p["rank_match"])
        return exp

    def test_both_shapes_all_levels(self):
        rng = random.Random(7)
        for E, K, H, I in SHAPES:
            for S in LEVELS:
                with self.subTest(shape=(E, K, H, I), S=S):
                    self._check(E, K, H, I, S, _vec(rng, E, 2, S, K))

    def test_random_vectors_and_scales(self):
        rng = random.Random(99)
        for E, K, H, I in SHAPES:
            for _ in range(6):
                S = rng.choice(LEVELS)
                vec = _vec(rng, E, 2, S, K)
                with self.subTest(shape=E, S=S):
                    self._check(E, K, H, I, S, vec, scale=rng.choice([1.0, 0.5, 2.0]))

    def test_dynamic_default_guard_matches_cpp(self):
        """With no empty-env candidate the guard must fall back to the host's BLOCK_M."""
        hp, hw, dims, all_variants = _plan(512, 10, 8192, 2048)
        variants = [v for v in all_variants if v.env]
        table = hm.pack_hw_table(hp, hw, variants, dims)
        self.assertLess(table.default_idx, 0)
        vec = _vec(random.Random(41), 512, 2, 512, 10)
        feats = ex._features(vec, 512, 2, hm._distinct_bms(variants))
        p = ex._cpp_parity(table, vec, 512, 2, variants, feats, dims, hp, hw,
                           default_block_m=240, guard_residual=0.5, scale=1.0)
        self.assertTrue(p["pass"], p)
        self.assertEqual(variants[p["cpp_index"]].block_m, 240)
        self.assertEqual(p["python_index"], p["cpp_index"])
        self.assertLessEqual(p["winner_abs_diff_us"], 1e-6)

    def test_direct_cpp_call_matches_explanation_formula(self):
        """Call _C.select_hwmodel_from_vec directly (no Python wrapper) and compare."""
        from weave_moe import _C
        if not hasattr(_C, "select_hwmodel_from_vec"):
            self.skipTest("no compiled selector")
        import torch
        rng = random.Random(5)
        for E, K, H, I in SHAPES:
            hp, hw, dims, variants = _plan(E, K, H, I)
            table = hm.pack_hw_table(hp, hw, variants, dims)
            for S in (2, 512, 32768, 131072):
                vec = _vec(rng, E, 2, S, K)
                t = torch.tensor(vec, dtype=torch.int32)
                idx, us, _ = _C.select_hwmodel_from_vec(
                    t, E, 2, list(table.bms), table.params_buf, table.meta_buf,
                    table.adtab_buf, table.num_variants, table.default_idx, -1, 0.0)
                feats = ex._features(vec, E, 2, hm._distinct_bms(variants))
                preds = [hm.predict_features(v, feats, dims, hp, hw) for v in variants]
                self.assertEqual(idx, min(range(len(variants)), key=lambda i: preds[i]))
                self.assertLessEqual(abs(us - preds[idx]), 1e-6)


class ContentContract(unittest.TestCase):
    def setUp(self):
        self.exp = ex.explain_selection(model={"E": 512, "K": 10, "H": 8192, "I": 2048},
                                        ep=2, hw_id=HW_ID, tokens=32768, top_k=5)

    def test_json_serializable(self):
        d = json.loads(self.exp.to_json())
        self.assertEqual(set(d), {"hardware", "model", "routing", "selected",
                                  "candidates", "decision", "parity"})
        json.dumps(self.exp.to_dict())

    def test_hardware_section(self):
        h = self.exp.hardware
        for k in ("hw_id", "num_sms", "b_hbm_gbps", "p_peak_tflops", "b_in_gbps", "b_out_gbps"):
            self.assertIn(k, h)
        self.assertEqual(h["hw_id"], HW_ID)
        self.assertEqual(h["num_sms"], 148)

    def test_model_section(self):
        m = self.exp.model
        self.assertEqual((m["E"], m["K"], m["H"], m["I"], m["ep"]), (512, 10, 8192, 2048, 2))
        self.assertEqual(m["mma_type"], "fp8xfp4")

    def test_routing_section(self):
        r = self.exp.routing
        for k in ("S", "active_experts_per_rank", "M_recv", "D_in", "M_out", "K_e"):
            self.assertIn(k, r)
        self.assertEqual(r["S"], 32768)
        self.assertEqual(len(r["M_recv"] if isinstance(r["M_recv"], list) else [r["M_recv"]]), 1)
        self.assertEqual(len(r["D_in"]), 2)

    def test_selected_and_candidates_carry_every_term(self):
        for c in [self.exp.selected] + list(self.exp.candidates):
            for k in TERM_KEYS:
                self.assertIn(k, c["terms"])
            self.assertIn(c["bottleneck"], BOTTLENECKS)
            self.assertIn("env", c)
        self.assertLessEqual(len(self.exp.candidates), 5)

    def test_decision_section(self):
        d = self.exp.decision
        for k in ("source", "layer", "profile_path", "runner_up", "compiled_default",
                  "advantage_vs_runner_up_us", "advantage_vs_runner_up_pct",
                  "advantage_vs_default_us", "advantage_vs_default_pct", "rejected",
                  "model_parameters"):
            self.assertIn(k, d)
        self.assertIn("c_cont", d["model_parameters"])
        self.assertIn("timeline", d["model_parameters"])
        self.assertTrue(d["rejected"])
        for r in d["rejected"]:
            self.assertTrue(r["reason"])
        self.assertIn(d["layer"], {"measured", "measured_nosample", "measured_default",
                                   "hwmodel", "costmodel", "compiled_default"})

    def test_rejected_are_exactly_the_illegal_candidates(self):
        hp, hw, dims, variants = _plan(512, 10, 8192, 2048)
        doc = hm.load_deploy_doc(HW_ID, "fp8xfp4", kernel_base="v2")
        allv = hm.variants_from_doc(doc)
        legal = {v.name for v in variants}
        rej = {r["name"] for r in self.exp.decision["rejected"]}
        self.assertEqual(rej, {v.name for v in allv} - legal)

    def test_summary_is_readable_and_mentions_the_numbers(self):
        s = self.exp.summary()
        self.assertIn(HW_ID, s)
        self.assertIn("T_mma_mem", s)
        self.assertIn("parity", s)
        self.assertIn(self.exp.selected["name"], s)

    def test_no_sample_mode_uses_the_decode_layer(self):
        e = ex.explain_selection(model={"E": 896, "K": 16, "H": 7168, "I": 3072}, ep=2,
                                 hw_id=HW_ID, tokens=4, sampled=False)
        self.assertIn(e.decision["layer"], {"hwmodel", "measured_nosample", "measured_default"})
        self.assertTrue(e.parity["pass"])

    def test_topk_routing_input(self):
        rng = random.Random(3)
        E, K = 512, 10
        topk = [[rng.randrange(E) for _ in range(K)] for _ in range(64)]
        e = ex.explain_selection(model={"E": E, "K": K, "H": 8192, "I": 2048}, ep=2,
                                 hw_id=HW_ID, routing=topk)
        self.assertEqual(e.routing["S"], 64)
        self.assertEqual(e.routing["form"], "topk")
        self.assertEqual(sum(e.routing["vec"][:E]), 64 * K)
        self.assertTrue(e.parity["pass"])


class HotPathUntouched(unittest.TestCase):
    def test_selection_never_builds_an_explanation(self):
        """The launch path must not call into explain (no allocation, no extra work)."""
        from weave_moe.mega import selector as sel
        import weave_test_doubles as d
        calls = []
        orig = ex.build_explanation
        ex.build_explanation = lambda *a, **k: calls.append(1)
        try:
            from weave_moe.mega.fingerprint import HardwareFingerprint
            hw = HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 2)
            s = sel.RuntimeSelector(hw_querier=lambda ep, device=None: hw)
            buf = d.FakeBuffer([[(t * 2 + j) % 8 for j in range(2)] for t in range(8)], 8, 2, 0)
            with d.install(all_reduce=lambda v, op=None, group=None: None,
                           all_gather_object=d.all_gather_object_factory()):
                for _ in range(4):
                    s.select(buf, 8, "fp8xfp4", num_global_tokens=16)
        finally:
            ex.build_explanation = orig
        self.assertEqual(calls, [])

    def test_explain_issues_no_collective(self):
        """Patch the real torch.distributed entry points: explain must call neither."""
        import torch.distributed as dist
        from unittest import mock
        calls = []
        with mock.patch.object(dist, "all_reduce", lambda *a, **k: calls.append("all_reduce")), \
             mock.patch.object(dist, "all_gather_object", lambda *a, **k: calls.append("all_gather")), \
             mock.patch.object(dist, "barrier", lambda *a, **k: calls.append("barrier")):
            e = ex.explain_selection(model={"E": 512, "K": 10, "H": 8192, "I": 2048},
                                     ep=2, hw_id=HW_ID, tokens=512)
        self.assertEqual(calls, [])
        self.assertTrue(e.parity["pass"])

    def test_last_selection_unwraps_base_buffer_and_uses_last_token_count(self):
        from unittest import mock
        import weave_test_doubles as d
        from weave_moe.mega import periodic as pe, selector as se

        inner = d.FakeBuffer([[0] * 10], 512, 2, 0, hidden=8192, intermediate_hidden=2048)
        inner.kernel_base = "v2"
        inner.mma_type = "fp8xfp4"
        inner.num_max_tokens_per_rank = 1024
        vec = _vec(random.Random(17), 512, 2, 512, 10)
        hw = ex._fingerprint_from_l0(
            json.loads(Path(cm.resolve_hw_profile_path(HW_ID)).read_text()), 2)
        runtime = se.RuntimeSelector(hw_querier=lambda ep, device=None: hw)
        b = runtime._periodic._buf(inner)
        b.sites[None] = pe._Site(vec=vec, vec_tokens=512, vec_bin=pe._token_bin(512),
                                last_tokens=1024)

        class Wrapper:
            pass

        outer = Wrapper()
        outer._inner = inner
        with mock.patch.object(se, "_SELECTOR", runtime), \
             mock.patch("weave_moe.mega.fingerprint.query_fingerprint", return_value=hw):
            first = ex.explain_selection(inner, num_global_tokens=1024,
                                         routing=vec, scale=2.0)
            outer.last_selection = se.Selection(
                config=None, source="measured",
                profile_path=first.decision["profile_path"],
                variant=first.selected["name"],
                predicted_us=first.selected["predicted_us"])
            got = ex.explain_last_selection(outer)
        self.assertTrue(got.decision["matches_runtime"])
        self.assertEqual(got.selected["name"], outer.last_selection.variant)
        self.assertEqual(got.selected["predicted_us"],
                         outer.last_selection.predicted_us)
        self.assertEqual(got.decision["runtime_selection"]["profile_path"],
                         first.decision["profile_path"])
        self.assertEqual(got.routing["S"], 1024)
        self.assertEqual(got.routing["scale"], 2.0)

    def test_selector_module_budget_still_holds(self):
        n = len((REPO / "weave_moe/mega/selector.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(n, 300, f"selector.py has {n} lines (budget 300)")

    def test_explain_is_not_imported_by_the_periodic_hot_path(self):
        src = (REPO / "weave_moe/mega/periodic.py").read_text(encoding="utf-8")
        self.assertNotIn("import explain", src)
        self.assertNotIn("build_explanation", src)


class CliContract(unittest.TestCase):
    def test_explain_cli_json_and_summary(self):
        exe = sys.executable
        for extra, want in ((["--json"], "parity"), ([], "parity")):
            r = subprocess.run([exe, "-m", "weave_moe.cli", "explain",
                                "--model", "e896_k16_h7168_i3072", "--tokens", "8",
                                "--ep", "2", "--hw-id", HW_ID, "--candidates", "3"] + extra,
                               cwd=str(REPO), capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertIn(want, r.stdout)
            if "--json" in extra:
                d = json.loads(r.stdout)
                self.assertTrue(d["parity"]["pass"])

    def test_explain_cli_routing_file(self):
        import tempfile
        rng = random.Random(11)
        topk = [[rng.randrange(512) for _ in range(10)] for _ in range(128)]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "route.json"
            p.write_text(json.dumps({"topk": topk}))
            r = subprocess.run([sys.executable, "-m", "weave_moe.cli", "explain",
                                "--num-experts", "512", "--top-k", "10",
                                "--hidden-size", "8192", "--intermediate-size", "2048",
                                "--ep", "2", "--hw-id", HW_ID, "--routing", str(p), "--json"],
                               cwd=str(REPO), capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            d = json.loads(r.stdout)
            self.assertEqual(d["routing"]["S"], 128)
            self.assertEqual(d["routing"]["form"], "topk")


class PaperTermsAndGuardParity(unittest.TestCase):
    def test_t_mma_mem_is_paper_v_mem_over_b_mem(self):
        for E, K, H, I in SHAPES:
            hp, hw, dims, variants = _plan(E, K, H, I)
            bms = hm._distinct_bms(variants)
            for S in (8, 2048, 65536):
                for f in cm.balanced_expected_features(2, E, K, S, bms):
                    for v in variants[:8]:
                        t = hm.predict_rank_terms(v, f, dims, hp, hw)
                        self.assertAlmostEqual(t["T_mma_mem"], t["T_wpass"] + t["T_act"],
                                               delta=1e-9 * max(1.0, t["T_mma_mem"]))
                        # GOAL_SCHB: T_mma_tc is the wave-quantized measured tile time
                        # (J/C)*tau*f_wave, not flops over a fitted per-BM P_tc.
                        self.assertAlmostEqual(
                            t["T_mma_tc"],
                            t["rank_tiles"] * (gc.task_counts(H, I)[0] + gc.task_counts(H, I)[1])
                            / hp.clusters() * t["tau_us"] * t["f_wave"],
                            delta=1e-9 * max(1.0, t["T_mma_tc"]))
                        self.assertGreaterEqual(t["T_mma_mem"], t["T_act"])
                        self.assertGreaterEqual(t["T_mma_mem"], t["T_wpass"])

    def _explained(self, E, K, H, I, S, vec, scale=1.0):
        hp, hw, dims, variants = _plan(E, K, H, I)
        table = hm.pack_hw_table(hp, hw, variants, dims)
        guard = float(hm.load_deploy_doc(HW_ID, "fp8xfp4", kernel_base="v2")["guard_residual"])
        from weave_moe.mega import periodic as pe
        cap = _buffer_cap(S)
        def_bm = pe._cpp_default_block_m("fp8xfp4", "v2", E, K, 2, float(S), cap)
        idx, us, _ = hm.select_hw_table_vec(table, vec, E, 2, default_block_m=def_bm,
                                            guard_residual=guard, scale=scale)
        exp = ex.build_explanation(
            E=E, K=K, H=H, I=I, ep=2, mma_type="fp8xfp4", kernel_base="v2",
            hw=ex._fingerprint_from_l0(
                json.loads(Path(cm.resolve_hw_profile_path(HW_ID)).read_text()), 2),
            vec=vec, S=S, routing_form="flat_vector", scale=scale, cap=cap)
        return exp, idx, variants, def_bm, cap

    def test_parity_full_ranking_uses_paper_buffer_capacity(self):
        rng = random.Random(2026)
        for E, K, H, I in SHAPES:
            for S in (2, 8, 512, 131072):
                exp, idx, variants, def_bm, cap = self._explained(
                    E, K, H, I, S, _vec(rng, E, 2, S, K))
                p = exp.parity
                self.assertTrue(p["pass"], json.dumps({k: v for k, v in p.items()
                                                       if k != "per_candidate"}))
                self.assertEqual(p["cpp_index"], idx)
                self.assertEqual(len(p["cpp_ranking"]), len(variants))
                self.assertEqual(p["cpp_ranking"], p["python_ranking"])
                self.assertEqual(p["cpp_ranking"][0], variants[p["unguarded_index"]].name)
                if not p["guard_applied"]:
                    self.assertEqual(p["cpp_ranking"][0], variants[idx].name)
                self.assertIn(p["guard_reference"]["kind"], ("empty_env_variant", "host_block_m"))
                if p["guard_reference"]["kind"] == "host_block_m":
                    self.assertEqual(p["guard_reference"]["default_block_m"], def_bm)
                self.assertEqual(exp.decision["buffer_capacity"], cap)

    def test_parity_when_the_guard_overrides_the_formula_pick(self):
        rng = random.Random(77)
        found = 0
        for E, K, H, I in SHAPES:
            for S in (2, 4, 8, 64, 512):
                for _ in range(12):
                    vec = _vec(rng, E, 2, S, K)
                    exp, idx, variants, def_bm, cap = self._explained(E, K, H, I, S, vec)
                    p = exp.parity
                    self.assertTrue(p["pass"])
                    if p["guard_applied"]:
                        found += 1
                        self.assertNotEqual(p["unguarded_index"], p["cpp_index"])
                        self.assertEqual(variants[idx].name, p["guard_reference"]["name"])
                        self.assertEqual(int(variants[idx].block_m), def_bm)
                        self.assertGreater(exp.decision["guard_residual"], 0)
                        if exp.decision["layer"] == "hwmodel":
                            self.assertEqual(exp.selected["name"], p["guard_reference"]["name"])
        self.assertGreater(found, 0, "no guard-override case found")

    def test_paper_model_presets_resolve(self):
        from weave_moe.mega.fingerprint import resolve_model_preset
        self.assertEqual(resolve_model_preset("kimik3"), (896, 16, 7168, 3072))
        self.assertEqual(resolve_model_preset("Kimi-K3"), (896, 16, 7168, 3072))
        self.assertEqual(resolve_model_preset("qwen38"), (512, 10, 8192, 2048))
        self.assertEqual(resolve_model_preset("qwen38max"), (512, 10, 8192, 2048))

    def test_schedule_explanation_contains_host_plan_and_store_term(self):
        """GOAL_SCHB: the explanation reports the measured Scheme B config and tile time."""
        from unittest import mock
        from weave_moe.mega.config import StartupEnv
        doc = hm.load_deploy_doc(HW_ID, "fp8xfp4", kernel_base="v2")
        with mock.patch.object(hm, "load_deploy_doc", return_value=doc), \
                mock.patch.object(ex.ms, "table_for", return_value=None):
            exp = ex.build_explanation(
                E=512, K=10, H=8192, I=2048, ep=2, mma_type="fp8xfp4", kernel_base="v2",
                hw=ex._fingerprint_from_l0(
                    json.loads(Path(cm.resolve_hw_profile_path(HW_ID)).read_text()), 2),
                vec=_vec(random.Random(8), 512, 2, 512, 10), S=512,
                routing_form="flat_vector", cap=_buffer_cap(512),
                env=StartupEnv(costmodel_force_hwmodel=True))
        self.assertTrue(exp.parity["pass"])
        self.assertIn("gemm_cfg", exp.selected)
        for k in ("BM", "BN", "BK", "MAIN_STAGES", "EPI_M", "EPI_STAGES"):
            self.assertIn(k, exp.selected["gemm_cfg"])
        self.assertIn(exp.selected["tau_source"],
                      ("scheme_b_measured", "route_a_first_principles"))
        self.assertGreater(exp.selected["tau_us"], 0.0)
        self.assertIn("T_store", exp.selected["terms"])

    def test_explain_cli_paper_model_names(self):
        r = subprocess.run([sys.executable, "-m", "weave_moe.cli", "explain",
                            "--model", "kimik3", "--tokens", "131072", "--ep", "2",
                            "--hw-id", HW_ID, "--candidates", "3", "--json"],
                           cwd=str(REPO), capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        d = json.loads(r.stdout)
        self.assertEqual((d["model"]["E"], d["model"]["K"], d["model"]["H"], d["model"]["I"]),
                         (896, 16, 7168, 3072))
        self.assertEqual(d["routing"]["S"], 131072)
        self.assertEqual(d["decision"]["buffer_capacity"], _buffer_cap(131072))
        self.assertTrue(d["parity"]["pass"])
        for c in [d["selected"]] + d["candidates"]:
            self.assertAlmostEqual(c["terms"]["T_mma_mem"],
                                   c["terms"]["T_wpass"] + c["terms"]["T_act"], places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
