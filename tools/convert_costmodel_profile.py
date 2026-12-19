#!/usr/bin/env python3
"""Convert and normalize Weave cost-model JSON files to the canonical runtime schema.

Ensures every archived/bundled HwProfile, OpProfile, and validation JSON uses the exact
public ``hw_id`` and ``device_name`` produced by ``weave_moe.mega.fingerprint``:

  - B300 (SM103, 148 SM): ``sm103_nvidia_b300_148sm_ep<ep>`` / ``NVIDIA B300``
  - H20  (SM90,   78 SM): ``sm90_nvidia_h20_78sm_ep<ep>``    / ``NVIDIA H20``
  - MI308X (gfx942, 80 CU): ``gfx942_amd_instinct_mi308x_80cu_ep<ep>`` / ``AMD Instinct MI308X``

Also strips dead ``pi_us == 0.0`` fields from OpProfile variants, strips absolute directory
prefixes from recorded profile paths, and verifies that pre- vs post-conversion selections
are 100% identical across synthetic routings.

Usage:
    python tools/convert_costmodel_profile.py --selftest
    python tools/convert_costmodel_profile.py --in-place <file_or_dir> [...]
    python tools/convert_costmodel_profile.py --bundle-dir <dst_dir> <file_or_dir> [...]
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "tests") not in sys.path:
    sys.path.insert(0, str(REPO / "tests"))

from weave_test_doubles import load_mega  # noqa: E402

_MEGA = load_mega()
_CM = _MEGA["costmodel"]
_FP = _MEGA["fingerprint"]

_ABS_PATH_RE = re.compile(r"^(?:/[A-Za-z0-9._-]+)+/([^/\s]+)$")
_HW_ID_SM_RE = re.compile(r"^(?:sm(\d+)(\d)|nvidia_[a-z0-9]+)_([a-z0-9_]+)_(\d+)(?:cu|sm)_ep(\d+)$")
_HW_ID_GFX_RE = re.compile(r"^(gfx\d+)_([a-z0-9_]+)_(\d+)cu_ep(\d+)$")


def canonical_hw_id(hw_id: str, *, family: str = "", num_sms: int = 0, ep: int = 0) -> Tuple[str, str]:
    """Return ``(canonical_hw_id, public_device_name)`` matching ``fingerprint.HardwareFingerprint``."""
    s = str(hw_id or "").strip()
    m_gfx = _HW_ID_GFX_RE.match(s)
    if m_gfx or family == "cdna3":
        gcn = m_gfx.group(1) if m_gfx else "gfx942"
        cus = int(m_gfx.group(3)) if m_gfx else (num_sms or 80)
        ep_n = int(m_gfx.group(4)) if m_gfx else (ep or 8)
        name = "AMD Instinct MI308X" if cus == 80 else _FP.normalize_device_name("", 9, 4, cus, gcn)
        hw = _FP.HardwareFingerprint(9, 4, name, cus, 0, 0, ep_n, gcn)
        return hw.hw_id, hw.device_name

    m_sm = _HW_ID_SM_RE.match(s)
    if m_sm:
        cc_maj = int(m_sm.group(1)) if m_sm.group(1) is not None else 0
        cc_min = int(m_sm.group(2)) if m_sm.group(2) is not None else 0
        mid = m_sm.group(3)
        sms = int(m_sm.group(4))
        ep_n = int(m_sm.group(5))
        if cc_maj == 0:
            if "h20" in s or sms == 78 or family == "hopper":
                cc_maj, cc_min = 9, 0
            elif sms == 148 or family == "blackwell":
                cc_maj, cc_min = 10, 3
        if cc_maj == 9 and cc_min == 0 and sms == 78:
            hw = _FP.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 0, 0, ep_n)
            return hw.hw_id, hw.device_name
        if cc_maj == 10 and cc_min == 3:
            hw = _FP.HardwareFingerprint(10, 3, "NVIDIA B300", sms, 0, 0, ep_n)
            return hw.hw_id, hw.device_name
        if cc_maj == 10 and cc_min == 0:
            dev = "NVIDIA B200" if "b200" in mid else _FP.normalize_device_name(mid, 10, 0, sms)
            hw = _FP.HardwareFingerprint(10, 0, dev, sms, 0, 0, ep_n)
            return hw.hw_id, hw.device_name
    return s, ""


def _strip_abs_path(val: Any) -> Any:
    if isinstance(val, str):
        m = _ABS_PATH_RE.match(val)
        if m:
            return m.group(1)
    return val


def convert_document(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Return a converted copy of an HwProfile, OpProfile, or bench validation JSON document."""
    out = copy.deepcopy(doc)
    schema = str(out.get("schema", ""))

    if schema == _CM.HW_SCHEMA:
        new_id, new_dev = canonical_hw_id(
            out.get("hw_id", ""), family=str(out.get("family", "")),
            num_sms=int(out.get("num_sms", 0)),
        )
        out["hw_id"] = new_id
        if new_dev and isinstance(out.get("source"), dict):
            out["source"]["device"] = new_dev
        return out

    if schema == _CM.OP_SCHEMA:
        model = out.get("model") or {}
        ep = int(model.get("ep", 0) or 0)
        new_id, _ = canonical_hw_id(out.get("hw_id", ""), ep=ep)
        out["hw_id"] = new_id
        for v in out.get("variants") or []:
            legacy_pi = v.pop("pi_us", 0.0)
            if legacy_pi and abs(float(legacy_pi)) > 1e-12:
                raise ValueError(f"cannot convert non-zero legacy pi_us={legacy_pi!r} in variant {v.get('name')}")
        method = out.get("method")
        if isinstance(method, dict):
            if "hw_profile" in method:
                method["hw_profile"] = _strip_abs_path(method["hw_profile"])
            if isinstance(method.get("amd_artifacts"), dict):
                for art in method["amd_artifacts"].values():
                    if isinstance(art, dict):
                        for k in ("co", "manifest", "build_dir"):
                            if k in art:
                                art[k] = _strip_abs_path(art[k])
        return out

    # Validation / benchmark JSON (weave_costmodel_bench/v1 or similar)
    if isinstance(out.get("hw"), dict):
        hw_d = out["hw"]
        new_id, new_dev = canonical_hw_id(
            hw_d.get("hw_id", ""),
            family=str(hw_d.get("family", "")),
            num_sms=int(hw_d.get("num_sms", 0)),
            ep=int(hw_d.get("ep", out.get("world", 0))),
        )
        hw_d["hw_id"] = new_id
        if new_dev:
            hw_d["device_name"] = new_dev
    if "op_profile_hw_id" in out:
        new_id, _ = canonical_hw_id(out["op_profile_hw_id"], ep=int(out.get("world", 0)))
        out["op_profile_hw_id"] = new_id
    if "op_profile" in out:
        out["op_profile"] = _strip_abs_path(out["op_profile"])
    if isinstance(out.get("variants"), list):
        for v in out["variants"]:
            if isinstance(v, dict):
                v.pop("pi_us", None)
    return out


def verify_op_selection_parity(before_doc: Dict[str, Any], after_doc: Dict[str, Any]) -> int:
    """Assert 100% identical variant selections and predicted costs pre- vs post-conversion."""
    p_before = _CM.OpProfile.from_dict(before_doc)
    p_after = _CM.OpProfile.from_dict(after_doc)
    m = p_after.model
    E, ep = int(m["E"]), max(1, int(m.get("ep", 4)))
    epr = max(1, E // ep)
    bms = tuple(p_after.block_ms())

    def _same(pb, pa, eb, ea):
        assert pb[0].variant == pa[0].variant, (pb[0].variant, pa[0].variant)
        assert abs(pb[0].us - pa[0].us) < 1e-9, (pb[0].us, pa[0].us)
        # Compare variant launch knobs (excluding CTA-0 profile injection which activates once hw_id matches)
        vb_env = {**p_before.base_env, **p_before.variant(pb[0].variant).env}
        va_env = {**p_after.base_env, **p_after.variant(pa[0].variant).env}
        assert vb_env == va_env, (vb_env, va_env)
        for k, v in va_env.items():
            assert eb.get(k) == v and ea.get(k) == v

    checked = 0
    for mult in (1, 4, 16, 64, 192):
        hists_bal = [[mult] * epr for _ in range(ep)]
        env_b, pr_b = _CM.select(p_before, hists_bal)
        env_a, pr_a = _CM.select(p_after, hists_bal)
        _same(pr_b, pr_a, env_b, env_a)
        hists_skew = [[mult * 4 if i == 0 else max(1, mult // 2) for i in range(epr)] for _ in range(ep)]
        env_b2, pr_b2 = _CM.select(p_before, hists_skew)
        env_a2, pr_a2 = _CM.select(p_after, hists_skew)
        _same(pr_b2, pr_a2, env_b2, env_a2)
        checked += 2
    for r_in, u_in in ((0, 0), (1024, 512), (4096, 2048)):
        feats = _CM.features_from_hists([[32] * epr for _ in range(ep)], bms)
        for f in feats:
            f["r_in"], f["u_in"] = r_in, u_in
        eb, pb = _CM.select_features(p_before, feats)
        ea, pa = _CM.select_features(p_after, feats)
        _same(pb, pa, eb, ea)
        checked += 1
    return checked


def canonical_filename(doc: Dict[str, Any]) -> Optional[str]:
    schema = str(doc.get("schema", ""))
    if schema == _CM.HW_SCHEMA:
        return f"hw__{doc['hw_id']}.json"
    if schema == _CM.OP_SCHEMA:
        m = doc["model"]
        mk = _CM.model_key(int(m["E"]), int(m["K"]), int(m["H"]), int(m["I"]),
                           int(m.get("shared", 0)), str(m["mma_type"]))
        return f"op__{doc['hw_id']}__{mk}.json"
    return None


def _iter_json_paths(inputs: List[str]) -> List[Path]:
    out: List[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(p.rglob("*.json")))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(raw)
    return out


def selftest() -> int:
    assert canonical_hw_id("nvidia_h20_nvidia_h20_78cu_ep8") == ("sm90_nvidia_h20_78sm_ep8", "NVIDIA H20")
    assert canonical_hw_id("sm103_nvidia_sm103_148sm_ep4") == ("sm103_nvidia_b300_148sm_ep4", "NVIDIA B300")
    assert canonical_hw_id("nvidia_sample_nvidia_sample_148cu_ep4") == ("sm103_nvidia_b300_148sm_ep4", "NVIDIA B300")
    assert canonical_hw_id("gfx942_amd_instinct_mi308x_80cu_ep8") == (
        "gfx942_amd_instinct_mi308x_80cu_ep8", "AMD Instinct MI308X"
    )
    sample_op = {
        "schema": _CM.OP_SCHEMA,
        "hw_id": "nvidia_h20_nvidia_h20_78cu_ep8",
        "model": {"E": 16, "K": 2, "H": 256, "I": 128, "shared": 0, "mma_type": "fp8xfp8", "ep": 8},
        "base_env": {},
        "variants": [
            {"name": "h32", "env": {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "32"},
             "block_m": 32, "t0_us": 5.0, "tau_us": 1.0, "gamma_us": 0.01, "pi_us": 0.0},
            {"name": "h64", "env": {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"},
             "block_m": 64, "t0_us": 6.0, "tau_us": 1.4, "gamma_us": 0.008, "pi_us": 0.0},
        ],
        "method": {"hw_profile": "/var/cache/profiles/hw_h20_ep8.json"},
    }
    conv = convert_document(sample_op)
    assert conv["hw_id"] == "sm90_nvidia_h20_78sm_ep8"
    assert all("pi_us" not in v for v in conv["variants"])
    assert conv["method"]["hw_profile"] == "hw_h20_ep8.json"
    assert canonical_filename(conv) == "op__sm90_nvidia_h20_78sm_ep8__E16_K2_H256_I128_S0_fp8xfp8.json"
    n_chk = verify_op_selection_parity(sample_op, conv)
    assert n_chk == 13
    print(f"[selftest] convert_costmodel_profile OK (parity checks={n_chk})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="JSON files or directories to convert")
    ap.add_argument("--in-place", action="store_true", help="overwrite input JSONs in place")
    ap.add_argument("--bundle-dir", default=None,
                    help="write converted hw/op profiles into this directory under canonical selector filenames")
    ap.add_argument("--strip-points", action="store_true",
                    help="when bundling OpProfiles, omit raw method.points calibration traces to keep package slim")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    if not args.paths:
        ap.error("provide at least one file/directory or --selftest")

    files = _iter_json_paths(args.paths)
    bundle_dir = Path(args.bundle_dir) if args.bundle_dir else None
    if bundle_dir is not None:
        bundle_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    parity_checks = 0
    for p in files:
        before = json.loads(p.read_text(encoding="utf-8"))
        after = convert_document(before)
        if after.get("schema") == _CM.OP_SCHEMA:
            parity_checks += verify_op_selection_parity(before, after)
        if args.in_place:
            p.write_text(json.dumps(after, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
            converted += 1
        if bundle_dir is not None:
            fname = canonical_filename(after)
            if fname is not None:
                bundled = copy.deepcopy(after)
                if args.strip_points and isinstance(bundled.get("method"), dict):
                    pts = bundled["method"].pop("points", None)
                    if pts is not None:
                        bundled["method"]["num_calibration_points"] = len(pts)
                        bundled["method"]["calibration_point_kinds"] = sorted(
                            {str(pt.get("kind", "grid")) for pt in pts}
                        )
                out_p = bundle_dir / fname
                out_p.write_text(json.dumps(bundled, indent=1, ensure_ascii=False) + "\n",
                                 encoding="utf-8", newline="\n")
                converted += 1
    print(f"[convert] processed={len(files)} wrote={converted} op_selection_parity_checks={parity_checks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
