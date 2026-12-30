"""Host-only (no-GPU) contracts on the ``hw_id`` of every shipped cost-model profile.

The clean V5 package ships exactly three per-card profile families under
``weave_moe/costmodel/profiles``: ``hw__*.json`` (L0 hardware), ``gemm__*.json``
(single-GEMM measured curves) and ``hwmodel__*.json`` (per-card deploy documents).
Every embedded hw_id must be canonical (equal to ``HardwareFingerprint.hw_id``) and
agree with its filename; the documented directory override must also select cleanly.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

from weave_test_doubles import FakeBuffer, install, load_mega  # noqa: E402

M = load_mega()
cm = M["costmodel"]
cfgmod = M["config"]
fp = M["fingerprint"]
sel = M["selector"]

PLATFORM_FACTS = (
    (9, 0, "NVIDIA H20", 78, ""),
    (10, 0, "NVIDIA B200", 152, ""),
    (10, 3, "NVIDIA B300", 148, ""),
    (9, 4, "AMD Instinct MI308X", 80, "gfx942"),
)
_EP_RE = re.compile(r"_ep(\d+)$")
PROFILE_DIR = REPO / "weave_moe" / "costmodel" / "profiles"

H20 = fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 232448, 52428800, 8)
H20_DOC = PROFILE_DIR / "hwmodel__sm90_nvidia_h20_78sm_ep2__fp8xfp8__v1.json"
H20_L0 = PROFILE_DIR / "hw__sm90_nvidia_h20_78sm_ep2.json"


def canonical_for(hw_id: str) -> str | None:
    m = _EP_RE.search(hw_id)
    if not m:
        return None
    ep = int(m.group(1))
    for maj, mnr, name, sms, gcn in PLATFORM_FACTS:
        want = fp.HardwareFingerprint(maj, mnr, name, sms, 0, 0, ep, gcn).hw_id
        if want == hw_id:
            return want
    return None


def hw_id_fields(doc):
    """Every hw_id-bearing field of a clean cost-model document."""
    schema = str(doc.get("schema", ""))
    if schema in (cm.HW_SCHEMA, cm.HW_MODEL_SCHEMA, "weave_gemm_probe/v1"):
        yield "hw_id", doc.get("hw_id", "")
        return
    if isinstance(doc.get("hw"), dict) and "hw_id" in doc["hw"]:
        yield "hw.hw_id", doc["hw"]["hw_id"]
    if "op_profile_hw_id" in doc:
        yield "op_profile_hw_id", doc["op_profile_hw_id"]


def shipped_costmodel_docs():
    for p in sorted(PROFILE_DIR.glob("*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        fields = list(hw_id_fields(doc))
        if fields:
            yield p, doc, fields


def _skewed_topk(num_tokens: int, num_experts: int, num_topk: int):
    return [[(t * 7 + j) % max(num_topk, num_experts // 8) for j in range(num_topk)]
            for t in range(num_tokens)]


class ShippedProfileHwIdTests(unittest.TestCase):
    def test_offline_commands_resolve_the_same_deployment(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from weave_moe import cli
        from weave_moe.costmodel import explain
        from weave_moe.mega import config

        def preview(*argv):
            stream = StringIO()
            with redirect_stdout(stream):
                self.assertEqual(cli.main(list(argv)), 0)
            return json.loads(stream.getvalue())

        cases = [
            ("sm90_nvidia_h20_78sm_ep8", "auto", "fp8xfp8", "v1"),
            ("sm90_nvidia_h20_78sm_ep4", "fp8", "fp8xfp8", "v1"),
            ("sm100_nvidia_b200_152sm_ep4", "auto", "fp8xfp4", "v2"),
            ("sm103_nvidia_b300_148sm_ep4", "auto", "fp8xfp4", "v2"),
            ("sm103_nvidia_b300_148sm_ep4", "fp4xfp4", "fp4xfp4", "v1"),
            ("sm103_nvidia_b300_148sm_ep4", "bf16", "bf16", "v1"),
            ("gfx942_amd_instinct_mi308x_80cu_ep8", "auto", "fp8xfp8", "v1"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            env = config.StartupEnv(costmodel_dir=tmp, costmodel_lag=1)
            for hw_id, request, mma, base in cases:
                args = ["--hw-id", hw_id, "--model", "qwen3.5-397b", "--precision", request,
                        "--tokens", "1024", "--routing", "uniform"]
                with (
                    self.subTest(hw_id=hw_id, precision=request),
                    patch.object(config, "get_startup_env", return_value=env),
                    patch.object(explain, "get_startup_env", return_value=env),
                ):
                    selected = preview("select", *args)
                    explained = preview("explain", *args, "--json")
                    ep = int(hw_id.rsplit("_ep", 1)[1])
                    self.assertEqual(selected["shape"]["ep"], ep)
                    self.assertEqual(explained["hardware"]["ep"], ep)
                    self.assertEqual(selected["shape"]["mma_type"], mma)
                    self.assertEqual(selected["kernel_base"], base)
                    self.assertEqual(explained["decision"]["kernel_base"], base)
                    expected = cm.deploy_doc_path(hw_id, mma, kernel_base=base)
                    self.assertEqual(Path(selected["profile"]), expected)
                    self.assertEqual(Path(explained["decision"]["profile_path"]), expected)

    def test_offline_auto_precision_preserves_explicit_mma(self):
        from unittest.mock import patch

        from weave_moe.costmodel import explain
        from weave_moe.mega import config

        with tempfile.TemporaryDirectory() as tmp:
            env = config.StartupEnv(costmodel_dir=tmp, costmodel_lag=1)
            with patch.object(explain, "get_startup_env", return_value=env):
                ex = explain.explain_selection(
                    model="qwen3.5-397b", tokens=1024, ep=4, hw_id="sm103_nvidia_b300_148sm_ep4",
                    precision="auto", mma_type="bf16")
            decision = json.loads(ex.to_json())["decision"]
            self.assertEqual(decision["kernel_base"], "v1")
            self.assertIn("__bf16", decision["profile_path"])

    def test_hw_id_supplies_fallback_ep_for_explicit_profile(self):
        from argparse import Namespace

        from weave_moe._cli_explain import _resolve_hw_ep

        args = Namespace(profile="explicit.json", hw_id=H20.hw_id, ep=None)
        _resolve_hw_ep(args)
        self.assertEqual(args.ep, 8)
        args.ep = 4
        with self.assertRaisesRegex(SystemExit, "--ep.*--hw-id"):
            _resolve_hw_ep(args)

    def test_offline_commands_reject_conflicting_ep(self):
        from weave_moe import cli

        for command in ("select", "explain"):
            with self.subTest(command=command), self.assertRaisesRegex(SystemExit, "--ep.*--hw-id"):
                cli.main([command, "--hw-id", H20.hw_id, "--ep", "4", "--model", "qwen3.5-397b"])

    def test_every_shipped_profile_hw_id_is_canonical(self):
        checked = 0
        for p, _doc, fields in shipped_costmodel_docs():
            for where, hid in fields:
                checked += 1
                self.assertIsNotNone(
                    canonical_for(hid),
                    f"{p.relative_to(REPO).as_posix()} {where}={hid!r} is not an id "
                    f"fingerprint.HardwareFingerprint produces for any supported platform",
                )
        self.assertGreater(checked, 0, "no shipped cost-model profiles found")

    def test_packaged_filename_hw_id_matches_contents(self):
        allowed = ("hw__", "gemm__", "hwmodel__")
        for p, doc, _fields in shipped_costmodel_docs():
            name = p.name
            self.assertTrue(name.startswith(allowed), f"unexpected clean profile {name}")
            if name.startswith("hw__"):
                embedded = name[len("hw__"):-len(".json")]
            else:
                embedded = name.split("__", 2)[1]
            self.assertEqual(
                embedded, doc["hw_id"],
                f"{name}: filename hw_id {embedded!r} != contents {doc['hw_id']!r}",
            )

    def test_bundled_profiles_have_no_legacy_op_or_mt_names(self):
        names = [p.name for p in PROFILE_DIR.iterdir() if p.is_file()]
        self.assertTrue(names)
        for n in names:
            self.assertTrue(n.endswith(".json"), n)
            self.assertTrue(n.startswith(("hw__", "gemm__", "hwmodel__")), n)
        self.assertFalse(list(PROFILE_DIR.glob("op__*.json")))
        self.assertFalse(list(PROFILE_DIR.glob("mt__*.json")))

    def test_h20_clean_install_selects_hwmodel(self):
        hw = fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 232448, 52428800, 2)
        with tempfile.TemporaryDirectory() as empty_user_dir:
            startup = cfgmod.StartupEnv(costmodel_dir=empty_user_dir, costmodel_lag=0)
            selector = sel.RuntimeSelector(startup_env=startup,
                                           hw_querier=lambda ep, dev=None: hw)
            buf = FakeBuffer(_skewed_topk(64, 256, 8), 256, hw.ep, 0, hidden=2048,
                             intermediate_hidden=512, num_shared_experts=0)
            buf.kernel_base = "v1"
            with install(all_reduce=lambda v, op=None, group=None: None):
                got = selector.select(buf, 64, "fp8xfp8", site="clean-install")
        self.assertEqual(got.source, "hwmodel")
        self.assertIsNotNone(got.variant)
        self.assertIsNotNone(got.predicted_us)
        self.assertTrue(got.profile_path and got.profile_path.endswith(H20_DOC.name))

    def test_documented_costmodel_dir_override_selects_on_h20(self):
        hw = fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 232448, 52428800, 2)
        with tempfile.TemporaryDirectory() as override_dir:
            shutil.copy2(H20_DOC, Path(override_dir) / H20_DOC.name)
            shutil.copy2(H20_L0, Path(override_dir) / H20_L0.name)
            startup = cfgmod.StartupEnv(costmodel_dir=override_dir, costmodel_lag=0)
            selector = sel.RuntimeSelector(startup_env=startup,
                                           hw_querier=lambda ep, dev=None: hw)
            buf = FakeBuffer(_skewed_topk(64, 256, 8), 256, hw.ep, 0, hidden=2048,
                             intermediate_hidden=512, num_shared_experts=0)
            buf.kernel_base = "v1"
            with install(all_reduce=lambda v, op=None, group=None: None):
                got = selector.select(buf, 64, "fp8xfp8", site="override")
        self.assertEqual(got.source, "hwmodel")
        self.assertTrue(str(got.profile_path).startswith(override_dir))

    def test_h20_ep4_knob_l0_profile_is_canonical(self):
        doc = json.loads((PROFILE_DIR / "hwmodel__sm90_nvidia_h20_78sm_ep4__fp8xfp8__v1.json")
                         .read_text(encoding="utf-8"))
        l0 = json.loads((PROFILE_DIR / "hw__sm90_nvidia_h20_78sm_ep4.json")
                        .read_text(encoding="utf-8"))
        self.assertEqual(doc["hw_id"], l0["hw_id"])
        self.assertIsNotNone(canonical_for(doc["hw_id"]))
        self.assertEqual(doc.get("layout"), "sb")
        self.assertTrue(doc.get("default_preferred"))

    def test_expectations_come_from_the_driver_string_canonicalization(self):
        for maj, mnr, name, sms, gcn in PLATFORM_FACTS:
            ep = 8 if gcn or maj == 9 else 4
            hw = fp.HardwareFingerprint(maj, mnr, name, sms, 0, 0, ep, gcn)
            self.assertEqual(canonical_for(hw.hw_id), hw.hw_id)
        self.assertIsNone(canonical_for("nvidia_h20_nvidia_h20_78cu_ep8"))
        self.assertIsNone(canonical_for("sm90_nvidia_h20_78cu_ep8"))
        self.assertIsNone(canonical_for("h20"))


if __name__ == "__main__":
    unittest.main()
