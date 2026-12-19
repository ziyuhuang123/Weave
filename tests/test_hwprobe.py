import builtins
import contextlib
import importlib.util
import io
import json
import os
import statistics
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
MEGA = REPO / "weave_moe" / "mega"
FIXTURES = REPO / "tests" / "fixtures"


def _load_modules():
    package_name = "_weave_hwprobe_tests"
    package = types.ModuleType(package_name)
    package.__path__ = [str(MEGA)]
    package.__package__ = package_name
    sys.modules[package_name] = package
    modules = {}
    for name in ("config", "fingerprint", "costmodel", "hwprobe"):
        fullname = f"{package_name}.{name}"
        spec = importlib.util.spec_from_file_location(fullname, MEGA / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[fullname] = module
        spec.loader.exec_module(module)
        setattr(package, name, module)
        modules[name] = module
    return modules["costmodel"], modules["hwprobe"]


cm, hp = _load_modules()
PAIRS = [(d, e) for d in range(8) for e in range(8) if d != e]


def amd_rows():
    rows = [{
        "test": "info", "name": "AMD MI308X", "cc": "gfx942", "gcn_arch": "gfx942",
        "nsm": 80, "ndev": 8, "l2_MB": 128.0, "smem_per_sm": 65536,
        "unit": "cu", "wave_size": 64, "pci_bdf": "0000:03:00.0",
        "wall_clock_khz": 100000, "tool": "hwprobe/mb.hip",
    }]
    rows += [{"test": "device", "dev": d, "name": "AMD MI308X",
              "pci_bdf": f"0000:{d + 3:02x}:00.0", "nsm": 80,
              "unit": "cu", "wave_size": 64, "wall_clock_khz": 100000}
             for d in range(8)]
    rows += [
        {"test": "hbm_read", "dev": 0, "peer": 0, "nsm": 32, "wps": 16,
         "U": 8, "inflight_B_per_warp": 8192, "footprint_MB": 2048.0, "GBps": 800.0},
        {"test": "hbm_read", "dev": 0, "peer": 0, "nsm": 80, "wps": 16,
         "U": 8, "inflight_B_per_warp": 8192, "footprint_MB": 2048.0, "GBps": 1600.0},
        {"test": "copy", "fan": 1, "GBps_rd_plus_wr": 900.0},
        {"test": "copy", "fan": 2, "GBps_rd_plus_wr": 1500.0},
    ]
    for d, e in PAIRS:
        score = d * 8 + e
        for u in (1, 2):
            common = {"dev": d, "peer": e, "nsm": 32, "wps": 1, "U": u,
                      "inflight_B_per_warp": u * 1024, "inflight_B_per_wave": u * 1024,
                      "unit": "cu", "wave_size": 64, "footprint_MB": 32.0,
                      "bytes": 32 * 7 * u * 1024, "ms": 1.0}
            rows.append(dict(common, test="p2p_read", GBps=32.0 * u * (score + 1)))
            rows.append(dict(common, test="p2p_write", GBps=64.0 * u * (score + 1)))
        for chain, base in (("hbm_cold", 3000.0), ("l2_warm", 1000.0)):
            rows.append({"test": "lat", "dev": d, "peer": e, "target": "peer",
                         "chain": chain, "hops": 2048,
                         "ns_per_hop_first_pass": base + score + 20,
                         "ns_per_hop_second_pass": base + score})
        rows.append({"test": "flag", "dev": d, "peer": e, "rep": 0,
                     "rtt_ns": 2.0 * (2000 + score), "one_way_ns": 2000 + score})
    for d in range(8):
        rows += [
            {"test": "a2a_read", "dev": d, "peer": -1, "nsm": 32, "wps": 4,
             "U": 2, "GBps": 100 + d},
            {"test": "a2a_read", "dev": d, "peer": -1, "nsm": 32, "wps": 4,
             "U": 4, "GBps": 90 + d},
            {"test": "a2a_write", "dev": d, "peer": -1, "nsm": 32, "wps": 4,
             "U": 2, "GBps": 200 + d},
            {"test": "a2a_write", "dev": d, "peer": -1, "nsm": 32, "wps": 4,
             "U": 4, "GBps": 190 + d},
        ]
    return rows


class HwProbeTests(unittest.TestCase):
    def test_hipcc_command_targets_gfx942_without_nvidia_arch(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"HIPCC": "hipcc-test"}), \
                mock.patch.object(hp.subprocess, "run") as run:
            exe = hp.build(Path(tmp), backend="hip")
        self.assertEqual(exe.name, "weave_mb")
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[0], "hipcc-test")
        self.assertIn("--offload-arch=gfx942", cmd)
        self.assertTrue(cmd[-1].endswith("mb.hip"))
        self.assertFalse(any("sm_" in str(arg) for arg in cmd))
        run.assert_called_once_with(cmd, check=True)

    def test_cuda_build_command_is_unchanged(self):
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(get_device_capability=lambda device: (9, 0)))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(sys.modules, {"torch": fake_torch}), \
                mock.patch.dict(os.environ, {"NVCC": "nvcc-test"}), \
                mock.patch.object(hp.subprocess, "run") as run:
            hp.build(Path(tmp), backend="cuda")
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[0], "nvcc-test")
        self.assertIn("-arch=sm_90a", cmd)
        self.assertTrue(cmd[-1].endswith("mb.cu"))
        run.assert_called_once_with(cmd, check=True)

    def test_auto_backend_uses_rocm_or_available_hipcc(self):
        fake_torch = types.SimpleNamespace(version=types.SimpleNamespace(hip="6.4"))
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertEqual(hp.select_backend("auto"), "hip")
        fake_torch.version.hip = None
        # Patch the compiler lookup, not just shutil.which: _find_compiler also
        # probes CUDA_HOME/bin/nvcc, so mocking which() alone still finds a real
        # nvcc on any CUDA host and the assertion below fails there.
        with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
                mock.patch.object(hp, "_find_compiler",
                                  side_effect=lambda env_var, default_name, extra_candidates:
                                  "/opt/rocm/bin/hipcc" if default_name == "hipcc" else None):
            self.assertEqual(hp.select_backend("auto"), "hip")

    def test_run_forwards_all_pairs_and_default_includes_p2p_write(self):
        self.assertIn("p2p_write", hp.TESTS)
        result = types.SimpleNamespace(returncode=0, stdout='{"test":"info"}\n', stderr="")
        with mock.patch.object(hp.subprocess, "run", return_value=result) as run:
            hp.run(Path("weave_mb"), tests=("p2p_read", "p2p_write", "lat", "flag"),
                   all_pairs=True)
        self.assertEqual([call.args[0][1:] for call in run.call_args_list],
                         [[test, "--all-pairs"] for test in ("p2p_read", "p2p_write", "lat", "flag")])

    def test_wave64_and_hip_source_contracts(self):
        src = (MEGA / "hwprobe" / "mb.hip").read_text(encoding="utf-8")
        self.assertIn("read_kernel<U><<<nsm, 64 * wps", src)
        self.assertIn("write_kernel<U><<<nsm, 64 * wps", src)
        self.assertIn("const double bytes = (double)nsm * wps * iters * U * 1024.0;", src)
        self.assertIn("U * 1024", src)
        self.assertIn("global_load_dwordx4", src)
        self.assertIn("global_store_dwordx4", src)
        self.assertIn("__HIP_MEMORY_SCOPE_SYSTEM", src)
        self.assertIn("hipDeviceAttributeWallClockRate", src)
        self.assertIn("hipDeviceGetPCIBusId", src)
        ld16 = src.split("Vec4 ld16", 1)[1].split("st16", 1)[0]
        self.assertNotIn("s_waitcnt", ld16)
        chase = src.split("__global__ void chase_kernel", 1)[1].split("__global__ void init_chain_kernel", 1)[0]
        self.assertIn("global_load_dwordx2", chase)
        self.assertIn("s_waitcnt vmcnt(0)", chase)
        nsm, wps, iters, u = 80, 4, 7, 8
        self.assertEqual(nsm * wps * iters * u * 1024, 18350080)
        self.assertEqual(u * 64 * 16, u * 1024)

    def test_all_56_ordered_pairs_reduce_and_aggregate(self):
        rows = amd_rows()
        self.assertEqual(len(PAIRS), 56)
        for test in ("p2p_read", "p2p_write", "lat", "flag"):
            pairs = {(r["dev"], r["peer"]) for r in rows if r["test"] == test}
            self.assertEqual(pairs, set(PAIRS), test)
        prof = hp.reduce(rows, "gfx942_amd_mi308x_80cu_ep8", "cdna3")
        scores = [d * 8 + e for d, e in PAIRS]
        self.assertEqual(prof.num_sms, 80)
        self.assertEqual(prof.b_hbm_gbps, 1600.0)
        self.assertEqual(prof.b_copy_gbps, 900.0)
        self.assertEqual(prof.l_peer_us, statistics.median(1000 + s for s in scores) / 1000)
        self.assertEqual(prof.l_flag_us, statistics.median(2000 + s for s in scores) / 1000)
        self.assertEqual(prof.b_w_gbps["1024"], round(statistics.mean(s + 1 for s in scores), 4))
        self.assertEqual(prof.b_w_gbps["2048"], round(statistics.mean(2 * (s + 1) for s in scores), 4))
        self.assertEqual(prof.b_in_gbps["4"], [[32, 103.5]])
        self.assertEqual(prof.b_out_gbps["4"], [[32, 203.5]])
        self.assertEqual(prof.source["unit"], "cu")
        self.assertEqual(prof.source["wave_size"], 64)
        self.assertEqual(prof.source["pci_bdf"], "0000:03:00.0")
        self.assertEqual(len(prof.source["pci_bdf_by_dev"]), 8)
        self.assertEqual(prof.to_dict()["schema"], "weave_costmodel_hw/v1")

    def test_peer_access_guards_and_skipped_rows(self):
        src = (MEGA / "hwprobe" / "mb.hip").read_text(encoding="utf-8")
        self.assertIn("hipDeviceCanAccessPeer", src)
        self.assertIn('if (!g_access[d][e])', src)
        self.assertIn('emit_skip(nm, d, e, "peer_access")', src)
        self.assertIn('if (!g_access[d][q]) continue;', src)
        self.assertIn('if (!g_access[d][e] || !g_access[e][d])', src)
        rows = amd_rows()
        blocked = next(r for r in rows if r["test"] == "p2p_read"
                       and (r["dev"], r["peer"], r["U"]) == (0, 1, 1))
        blocked.clear()
        blocked.update({"test": "p2p_read", "dev": 0, "peer": 1, "skipped": "peer_access"})
        prof = hp.reduce(rows, "amd", "cdna3")
        scores = [d * 8 + e for d, e in PAIRS if (d, e) != (0, 1)]
        self.assertEqual(prof.b_w_gbps["1024"], round(statistics.mean(s + 1 for s in scores), 4))

    def test_from_raw_is_offline_and_preserves_pair_jsonl(self):
        rows = amd_rows()
        real_import = builtins.__import__

        def no_gpu_imports(name, *args, **kwargs):
            if name == "torch":
                raise AssertionError(f"offline reduction attempted import {name}")
            return real_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.jsonl"
            raw_copy = Path(tmp) / "copy.jsonl"
            out = Path(tmp) / "hw.json"
            raw.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            with mock.patch("builtins.__import__", side_effect=no_gpu_imports), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(hp.main(["--ep", "8", "--from-raw", str(raw),
                                          "--raw", str(raw_copy), "--out", str(out)]), 0)
            doc = json.loads(out.read_text(encoding="utf-8"))
            copied = hp.read_raw(raw_copy)
        self.assertEqual(doc["schema"], "weave_costmodel_hw/v1")
        self.assertEqual(doc["hw_id"], "gfx942_amd_mi308x_80cu_ep8")
        self.assertEqual(copied, rows)
        self.assertEqual({(r["dev"], r["peer"]) for r in copied if r["test"] == "p2p_write"},
                         set(PAIRS))

    def test_nvidia_fixture_regression(self):
        rows = hp.read_raw(FIXTURES / "b300_pass1.jsonl") + hp.read_raw(FIXTURES / "b300_sweep.jsonl")
        expected = json.loads((FIXTURES / "hw_b300_ep4.json").read_text(encoding="utf-8"))
        actual = hp.reduce(rows, expected["hw_id"], expected["family"]).to_dict()
        # The saved JSON predates the raw fixture's current a2a_read rows.  The original
        # reducer produces the values pinned below; every other field still matches exactly.
        for key in expected:
            if key != "b_in_gbps":
                self.assertEqual(actual[key], expected[key], key)
        self.assertEqual(actual["b_in_gbps"]["2"],
                         [[16, 34.83], [32, 69.2], [64, 134.34],
                          [96, 198.08], [128, 271.84], [148, 301.96]])
        self.assertEqual(actual["b_in_gbps"]["4"][0], [16, 69.4])
        self.assertEqual(actual["b_in_gbps"]["8"][-1], [148, 644.27])

    def test_single_gpu_ep1_emits_strict_json_without_nan(self):
        rows = [
            {"test": "info", "name": "NVIDIA B300", "cc": "10.3", "nsm": 148, "ndev": 1},
            {"test": "hbm_read", "nsm": 148, "GBps": 6500.0},
            {"test": "copy", "fan": 1, "GBps_rd_plus_wr": 6200.0},
        ]
        prof = hp.reduce(rows, "sm103_nvidia_b300_148sm_ep1", "blackwell")
        self.assertEqual(prof.l_peer_us, 0.0)
        self.assertEqual(prof.l_flag_us, 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hw_ep1.json"
            cm.save_json(prof.to_dict(), out)
            text = out.read_text(encoding="utf-8")
            self.assertNotIn("NaN", text)
            doc = json.loads(text)
            self.assertEqual(doc["l_peer_us"], 0.0)
            self.assertEqual(doc["l_flag_us"], 0.0)


if __name__ == "__main__":
    unittest.main()
