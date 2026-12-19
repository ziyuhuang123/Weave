"""Host-only (no-GPU) contracts on the ``hw_id`` of every shipped cost-model profile.

A profile whose ``hw_id`` differs from what ``query_fingerprint()`` yields on the real
device is rejected by ``selector._load_profile`` with a single warning, and the runtime
silently serves compiled defaults. The H20 archives under ``results/costmodel/h20_ep8/``
carried a sanitized-but-non-canonical id (``nvidia_h20_nvidia_h20_78cu_ep8``) while the L0
profile beside them was already canonical, so pointing ``WEAVE_COSTMODEL_FILE`` at them --
the override ``docs/faq.md`` documents for the archived calibration -- never selected
anything. These tests pin the canonical id, the filename/contents agreement, and the
documented override path end to end.

Expectations are derived from ``fingerprint.HardwareFingerprint`` itself, never from a
hand-written id string, so they cannot drift from the runtime's own predicate.
"""
from __future__ import annotations

import json
import re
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

# Real device facts of the supported platforms, as the driver reports them. The canonical
# ids are computed from these, not typed out.
PLATFORM_FACTS = (
    (9, 0, "NVIDIA H20", 78, ""),
    (10, 0, "NVIDIA B200", 152, ""),
    (10, 3, "NVIDIA B300", 148, ""),
    (9, 4, "AMD Instinct MI308X", 80, "gfx942"),
)
_EP_RE = re.compile(r"_ep(\d+)$")

H20 = fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 232448, 52428800, 8)
H20_ARCHIVE = REPO / "results" / "costmodel" / "h20_ep8"
SIX_MODELS = ("qwen3.8-2.4t", "qwen3.5-397b", "qwen3.5-122b", "qwen3.5-35b",
              "minimax-m3", "dskv4-flash")


def canonical_for(hw_id: str) -> str | None:
    """The id the runtime would produce for this profile's platform and EP, or None."""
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
    """Every hw_id-bearing field of a cost-model document, as (json_path, value)."""
    schema = str(doc.get("schema", ""))
    if schema in (cm.OP_SCHEMA, cm.HW_SCHEMA):
        yield "hw_id", doc.get("hw_id", "")
        return
    if isinstance(doc.get("hw"), dict) and "hw_id" in doc["hw"]:
        yield "hw.hw_id", doc["hw"]["hw_id"]
    if "op_profile_hw_id" in doc:
        yield "op_profile_hw_id", doc["op_profile_hw_id"]


def shipped_costmodel_docs():
    """(path, doc) for every shipped cost-model-schema JSON. Bench campaign records
    (no ``schema``, short platform tag in ``hw_id``) are a different format and excluded."""
    roots = (REPO / "weave_moe" / "mega" / "profiles", REPO / "results")
    for root in roots:
        for p in sorted(root.rglob("*.json")):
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
    def test_every_shipped_profile_hw_id_is_canonical(self):
        checked = 0
        for p, _doc, fields in shipped_costmodel_docs():
            for where, hid in fields:
                checked += 1
                self.assertIsNotNone(
                    canonical_for(hid),
                    f"{p.relative_to(REPO).as_posix()} {where}={hid!r} is not an id "
                    f"fingerprint.HardwareFingerprint produces for any supported platform; "
                    f"the selector would reject it and serve compiled defaults",
                )
        self.assertGreater(checked, 0, "no shipped cost-model profiles found")

    def test_packaged_filename_hw_id_matches_contents(self):
        for p, doc, fields in shipped_costmodel_docs():
            if p.parent != REPO / "weave_moe" / "mega" / "profiles":
                continue
            name = p.name
            if name.startswith("op__"):
                embedded = name[len("op__"):].split("__", 1)[0]
            elif name.startswith("hw__"):
                embedded = name[len("hw__"):-len(".json")]
            else:
                self.fail(f"unexpected bundled profile filename {name}")
            self.assertEqual(
                embedded, doc["hw_id"],
                f"{name}: filename hw_id {embedded!r} != contents {doc['hw_id']!r}; "
                f"resolve_op_profile_path() looks the file up by the runtime id",
            )

    def test_h20_archive_l0_and_l1_profiles_agree(self):
        l0 = json.loads((H20_ARCHIVE / "hw_h20_ep8.json").read_text(encoding="utf-8"))
        self.assertEqual(l0["hw_id"], H20.hw_id)
        ops = sorted(H20_ARCHIVE.glob("op_*_ep8.json"))
        self.assertEqual(len(ops), len(SIX_MODELS))
        for p in ops:
            doc = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(
                doc["hw_id"], l0["hw_id"],
                f"{p.name} disagrees with the L0 profile in the same directory",
            )

    def test_h20_ep4_knob_l0_profile_is_canonical(self):
        p = REPO / "results" / "costmodel" / "knobs_h20" / "hw_h20_ep4.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        want = fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 0, 0, 4).hw_id
        self.assertEqual(doc["hw_id"], want)

    def test_documented_costmodel_file_override_selects_on_h20(self):
        """docs/faq.md points WEAVE_COSTMODEL_FILE at the archived calibration."""
        for model in SIX_MODELS:
            path = H20_ARCHIVE / f"op_{model}_ep8.json"
            self.assertTrue(path.is_file(), path)
            E, K, H, I = fp.MODEL_PRESETS[model]
            with tempfile.TemporaryDirectory() as empty_user_dir:
                startup = cfgmod.StartupEnv(costmodel_dir=empty_user_dir, costmodel_lag=0,
                                            costmodel_file=str(path))
                selector = sel.RuntimeSelector(startup_env=startup,
                                               hw_querier=lambda ep, dev=None: H20)
                buf = FakeBuffer(_skewed_topk(64, E, K), E, H20.ep, 0,
                                 hidden=H, intermediate_hidden=I)
                with install(all_reduce=lambda v, op=None, group=None: None):
                    got = selector.select(buf, 64, "fp8xfp8", site=model)
            self.assertEqual(
                got.source, "costmodel",
                f"{path.name}: archived H20 profile fell back to {got.source!r} on a real "
                f"H20 fingerprint ({H20.hw_id})",
            )
            self.assertIsNotNone(got.variant, f"{path.name}: no variant selected")

    def test_expectations_come_from_the_driver_string_canonicalization(self):
        """Guards against a plausible-looking id that the runtime would not produce."""
        for maj, mnr, name, sms, gcn in PLATFORM_FACTS:
            ep = 8 if gcn or maj == 9 else 4
            hw = fp.HardwareFingerprint(maj, mnr, name, sms, 0, 0, ep, gcn)
            self.assertEqual(canonical_for(hw.hw_id), hw.hw_id)
        self.assertIsNone(canonical_for("nvidia_h20_nvidia_h20_78cu_ep8"))
        self.assertIsNone(canonical_for("sm90_nvidia_h20_78cu_ep8"))
        self.assertIsNone(canonical_for("h20"))


if __name__ == "__main__":
    unittest.main()
