#!/usr/bin/env python3
"""Every public knob must change the MI308X code object AND reach kernel code.

CPU only (hipcc/clang, no GPU).  The dry-run gate
(``tests/test_amd_build_knob_dry_run.py``) proves the build script *parses*
each knob and fails closed on illegal values; this gate proves the other half of
the public contract for the gfx942 EP8 build:

  * ``hash``    -- building with one non-default legal value yields a different
    ``.co`` SHA256 than the default build (the knob is compiled, not dropped);
  * ``wiring``  -- the macro the build script derives from that knob is actually
    referenced by the EP8 kernel sources, so the hash difference is real code
    and not a compiled-in knob signature.

Both are required: a knob whose macro is never read by the kernel can still
change the SHA (the build embeds the flag list) while doing nothing at run time,
which is exactly the "no-op" failure this gate exists to catch.

``WEAVE_PRECISION_MODE`` is the one honest exception on this hardware: gfx942 EP8
has only the fp8xfp8 path, so the only legal value is the default (``2``).  For
that knob the gate verifies the *fail-closed* contract instead of a hash change
(every other value must be rejected before the toolchain runs) and records the
reason.  Everything else must change the hash and be wired.

Four knobs (dispatch/scatter warps, ready-group size, scatter staging) used to
be EP16-only and were fail-closed by the EP8 build.  They now have real gfx942
EP8 code paths (4-wave payload cap, per-source scatter claim batch, SC0/SC1
return-store cache policy), so they are gated like every other knob: the EP8
build must accept the value, the ``.co`` hash must change, and the macro must be
read by the EP8 kernel sources.

Run ``--no-build`` to evaluate the static wiring half only (no toolchain).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weave_moe.mega import knobs as knobmod              # noqa: E402
from weave_moe.backends.amd.amd_co import AMDCoRegistry  # noqa: E402

EP8 = ROOT / "weave_moe" / "include" / "amd" / "gfx942" / "ep8"
EP16 = ROOT / "weave_moe" / "include" / "amd" / "gfx942" / "ep16"

# One legal non-default value per public knob, plus the macros the build script
# derives from it (the kernel-side spelling, which is not always the knob name).
MATRIX: Dict[str, Dict[str, object]] = {
    "WEAVE_DISPATCH_ACTIVE_SMS": {"value": "48", "macros": ["WEAVE_DISPATCH_ACTIVE_SMS"]},
    "WEAVE_SCATTER_ACTIVE_SMS": {"value": "64", "macros": ["WEAVE_SCATTER_ACTIVE_SMS"]},
    "WEAVE_DISPATCH_WARPS": {"value": "4", "macros": ["WEAVE_DISPATCH_WARPS"],
                            # the payload-wave cap is compiled inside the
                            # CU_WAVE_SPLIT==3 branch, so its legal exercise
                            # needs the 8-0 split to be live.
                            "extra": {"WEAVE_CU_WAVE_SPLIT": "8-0"}},
    "WEAVE_SCATTER_WARPS": {"value": "8", "macros": ["WEAVE_SCATTER_WARPS"]},
    "WEAVE_CU_WAVE_SPLIT": {"value": "4-4", "macros": ["WEAVE_CU_WAVE_SPLIT"]},
    "WEAVE_V_HEAD": {"value": "37", "macros": ["WEAVE_V_HEAD"]},
    "WEAVE_READY_GROUP_SIZE": {"value": "4", "macros": ["WEAVE_READY_GROUP_SIZE"]},
    "WEAVE_SCATTER_OWNER": {"value": "comm_only", "macros": ["WEAVE_SCATTER_OWNER"]},
    "WEAVE_PRECISION_MODE": {"value": "2", "macros": ["WEAVE_PRECISION_MODE"],
                             "pinned": "gfx942 EP8 has only the fp8xfp8 path"},
    "WEAVE_GEMM1_CONFIG": {"value": "32", "macros": ["WEAVE_BLOCK_M_L1"]},
    "WEAVE_GEMM2_CONFIG": {"value": "32", "macros": ["WEAVE_BLOCK_M_L2"]},
    "WEAVE_REG_PULL_BYTES": {"value": "2048", "macros": ["WEAVE_REG_PULL_BYTES"]},
    "WEAVE_DEDUP_MODE": {"value": "0", "macros": ["WEAVE_SELECTIVE_DEDUP"]},
    "WEAVE_SCATTER_STAGING": {"value": "1", "macros": ["WEAVE_SCATTER_STAGING"],
                              # smem/hbm staging is only legal with the comm-only
                              # scatter owner (weave_knobs.cuh #error guard), so the
                              # legal exercise of this knob carries its companion.
                              "extra": {"WEAVE_SCATTER_OWNER": "1"}},
}

# Illegal values must be rejected by the build script before any toolchain runs.
ILLEGAL = {
    "WEAVE_DISPATCH_ACTIVE_SMS": "81",
    "WEAVE_SCATTER_ACTIVE_SMS": "81",
    "WEAVE_DISPATCH_WARPS": "6",
    "WEAVE_SCATTER_WARPS": "2",
    "WEAVE_CU_WAVE_SPLIT": "2-6",
    "WEAVE_V_HEAD": "-1",
    "WEAVE_READY_GROUP_SIZE": "3",
    "WEAVE_SCATTER_OWNER": "mixed",
    "WEAVE_PRECISION_MODE": "bf16",
    "WEAVE_GEMM1_CONFIG": "48",
    "WEAVE_GEMM2_CONFIG": "48",
    "WEAVE_REG_PULL_BYTES": "512",
    "WEAVE_DEDUP_MODE": "2",
    "WEAVE_SCATTER_STAGING": "bad",
}

_KERNEL_SOURCES = [EP8 / "megamoe_amd_ep8.hip"] + sorted((EP8 / "include").glob("*.hpp"))
# EP16 builds amd/megamoe_amd.hip against the ep16 dual-CTA headers.  The shared
# knob-contract header only declares/validates the macros, so it is excluded
# from the wiring evidence (same rule as scheduler/weave_knobs.cuh on EP8).
_EP16_KNOB_HEADER = EP16 / "dual_cta" / "kernel" / "include" / "weave_ep16_knobs.hpp"
_EP16_SOURCES = sorted(EP16.rglob("*.hpp"))


def kernel_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in _KERNEL_SOURCES)


def ep16_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="ignore")
                     for p in _EP16_SOURCES if p != _EP16_KNOB_HEADER)


def wiring_count(text: str, macro: str) -> int:
    """Count kernel references, excluding the shared knob-contract header.

    ``scheduler/weave_knobs.cuh`` only *declares* and range-checks the macros, so
    a reference there is not evidence that the EP8 kernel reads the value.
    """
    return len(re.findall(rf"\b{macro}\b", text))


def dry_run(env: Dict[str, str], timeout: int = 120) -> Tuple[int, str]:
    """Run ``build_one.sh`` with WEAVE_DRY_RUN=1 (no toolchain, no build dir)."""
    script = (EP8 / "build_one.sh").read_text(encoding="utf-8").replace("\r\n", "\n")
    cleaned = {k: v for k, v in os.environ.items()
               if not k.startswith("WEAVE_") or k == "WEAVE_AMD_CO_CACHE"}
    cleaned["WEAVE_DRY_RUN"] = "1"
    cleaned.update(env)
    proc = subprocess.run(["bash", "-s", "--", "knob_matrix_test", "0"], input=script,
                          capture_output=True, text=True, timeout=timeout, env=cleaned)
    return proc.returncode, (proc.stderr or "") + (proc.stdout or "")


def test_ep16_packaged_paths_and_dual_cta_manifest(tmp_path):
    build = tmp_path / "build"
    rc, variants, output = ep16_dry_run({"WEAVE_BUILD_DIR": str(build)})
    assert rc == 0 and variants, output
    required = ("gda_mesh.hpp", "m16_packet_support.hpp",
                "deep_gemm/scheduler/weave_knobs.cuh", "ep16/ep16_transport.hpp")
    for variant in variants:
        assert Path(variant["tu"]).is_file()
        dirs = [Path(d) for d in variant["include_dirs"]]
        assert all(any((d / rel).is_file() for d in dirs) for rel in required)
    preset = EP16 / "dual_cta/dual_cta_preset.json"
    manifest = json.loads(preset.read_text(encoding="utf-8"))["source_manifest"]
    assert "nv/deep_gemm/scheduler/weave_knobs_defs.cuh" in manifest
    env = {k: v for k, v in os.environ.items() if not k.startswith("WEAVE_")}
    env["WEAVE_BUILD_DIR"] = str(build)
    for fi in (0, 2):
        proc = subprocess.run(
            [sys.executable, str(EP16 / "build_port.py"), "--champion", "dual_cta",
             "--dry-run", "--fi", str(fi), "--ignore-env"],
            capture_output=True, text=True, timeout=60, env=env, cwd=tmp_path)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        doc, _ = json.JSONDecoder().raw_decode(proc.stdout, proc.stdout.index("{"))
        closure = doc["include_closure"]
        assert doc["fi"] == fi and closure["manifest_ok"], closure
        assert closure["files"] == len(manifest)
    assert not build.exists()


def test_dual_cta_source_manifest_rejects_drift(tmp_path):
    include = ROOT / "weave_moe/include"
    preset = EP16 / "dual_cta/dual_cta_preset.json"
    manifest = json.loads(preset.read_text(encoding="utf-8"))["source_manifest"]
    builder = preset.parent / "build_dual_cta.py"
    for source in [builder, preset, *(include / key for key in manifest)]:
        target = tmp_path / source.relative_to(include)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    rel = "nv/deep_gemm/scheduler/weave_knobs_defs.cuh"
    target = tmp_path / rel
    target.write_bytes(target.read_bytes() + b"\n// drift\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("WEAVE_")}
    proc = subprocess.run(
        [sys.executable, str(tmp_path / builder.relative_to(include)), "--dry-run", "--ignore-env"],
        capture_output=True, text=True, timeout=60, env=env, cwd=tmp_path)
    assert proc.returncode != 0, proc.stdout + proc.stderr
    assert f"sha256 drift: {rel}" in proc.stdout


def ep16_dry_run(env: Dict[str, str], timeout: int = 300) -> Tuple[int, List[dict], str]:
    """Run ``amd/ep16/build_port.py --dry-run`` and collect its define sets."""
    cleaned = {k: v for k, v in os.environ.items()
               if not k.startswith("WEAVE_") or k == "WEAVE_AMD_CO_CACHE"}
    cleaned.update(env)
    proc = subprocess.run([sys.executable, str(EP16 / "build_port.py"), "--dry-run"],
                          capture_output=True, text=True, timeout=timeout,
                          env=cleaned, cwd=str(ROOT))
    variants: List[dict] = []
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        start = proc.stdout.find("{", pos)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(proc.stdout, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict) and "defines" in obj:
            variants.append(obj)
        pos = end
    return proc.returncode, variants, (proc.stderr or "") + proc.stdout[-400:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true", help="static wiring + fail-closed only")
    ap.add_argument("--out", default="", help="write the matrix as JSON")
    ap.add_argument("--only", default="", help="comma separated knob names")
    args = ap.parse_args()

    only = {n for n in args.only.split(",") if n}
    public = [k.name for k in knobmod.KNOBS]
    missing = [n for n in public if n not in MATRIX]
    extra = [n for n in MATRIX if n not in public]
    ok = not missing and not extra
    print(f"[matrix] {len(public)} public knobs; matrix covers {len(MATRIX)}")
    if missing or extra:
        print(f"  [FAIL] matrix/knobs.py mismatch: missing={missing} extra={extra}")

    text = kernel_text()
    registry: Optional[AMDCoRegistry] = None
    default_sha: Optional[str] = None
    if not args.no_build:
        registry = AMDCoRegistry()
        t0 = time.time()
        default = registry.ensure("knob_matrix", {}, name="default")
        default_sha = str(default["co_sha256"])
        print(f"[matrix] default build sha={default_sha[:16]} in {time.time() - t0:.1f}s")

    rows: List[Dict[str, object]] = []
    for name in public:
        if only and name not in only:
            continue
        spec = MATRIX.get(name)
        if spec is None:
            continue
        wired = {m: wiring_count(text, m) for m in spec["macros"]}
        row: Dict[str, object] = {"knob": name, "value": spec["value"],
                                  "macros": wired, "wired": any(wired.values())}
        pins = str(spec.get("pinned", ""))
        ep16_only = bool(spec.get("ep16_only"))
        if pins or ep16_only:
            # fail-closed contract instead of a hash change
            bad = ILLEGAL[name]
            rc, out = dry_run({name: bad})
            rejected = rc != 0 and name in out
            row.update(pinned=pins or None, illegal_value=bad,
                       illegal_rejected=rejected, hash_changed=None)
            if ep16_only:
                # EP8 must also reject the *legal* value (fail closed, pointing
                # at the entry point that implements it) ...
                rc8, out8 = dry_run({name: str(spec["value"])})
                row["ep8_rejects_legal"] = bool(rc8 != 0 and name in out8)
                # ... and EP16 must accept it, emit the macro, and read it.
                macro = spec["macros"][0]
                want = f"{spec['value']}u"
                rc16, variants, out16 = ep16_dry_run({name: str(spec["value"])})
                row["ep16_accepts"] = bool(rc16 == 0 and variants and all(
                    v["defines"].get(macro) == want for v in variants))
                row["ep16_macro_refs"] = len(re.findall(rf"\b{macro}\b", ep16_text()))
                if not row["ep16_accepts"]:
                    row["error"] = out16.strip()[-400:]
                row["ok"] = bool(rejected and row["ep8_rejects_legal"]
                                 and row["ep16_accepts"] and row["ep16_macro_refs"])
            else:
                row["ok"] = bool(rejected) and row["wired"] is False
                # wiring is *expected* to be absent here: the macro has no
                # alternative value to compile, so the contract is fail-closed,
                # not hash change.
        else:
            env = {name: str(spec["value"])}
            env.update({str(k): str(v) for k, v in (spec.get("extra") or {}).items()})
            if len(env) > 1:
                row["companion"] = {k: v for k, v in env.items() if k != name}
            rc, out = dry_run(env)
            row.update(dry_run_ok=(rc == 0), hash_changed=None)
            if rc != 0:
                row["error"] = out.strip()[-400:]
            elif not args.no_build:
                art = registry.ensure("knob_matrix", env, name=name)
                sha = str(art["co_sha256"])
                row["sha256"] = sha
                row["hash_changed"] = sha != default_sha
                if len(env) > 1:
                    # Companion knobs are a legal prerequisite, not the evidence:
                    # the tested knob must change the code on top of the base.
                    base = dict(row["companion"])
                    base_art = registry.ensure("knob_matrix", base,
                                               name=name + "+base")
                    base_sha = str(base_art["co_sha256"])
                    row["base_sha256"] = base_sha
                    row["beyond_base"] = sha != base_sha
            hash_ok = True if args.no_build else (row["hash_changed"] is True)
            if not args.no_build and row.get("beyond_base") is False:
                hash_ok = False
            row["ok"] = bool(row.get("dry_run_ok") is not False and row["wired"]
                             and hash_ok)
        rows.append(row)
        state = "PASS" if row["ok"] else "FAIL"
        detail = []
        if row["hash_changed"] is False:
            detail.append("hash unchanged")
        if row.get("beyond_base") is False:
            detail.append("companion alone explains the hash")
        if ep16_only:
            detail.append(f"EP16-only: EP8 fails closed, EP16 macro x{row['ep16_macro_refs']}")
        elif not row["wired"]:
            detail.append("macro never read by the EP8 kernel")
        if row.get("pinned"):
            detail.append(f"hardware-pinned: {pins}")
        print(f"  [{state}] {name:26s} = {str(spec['value']):13s} "
              f"hash={'n/a' if row['hash_changed'] is None else ('changed' if row['hash_changed'] else 'SAME')}"
              f" wired={wired}" + (f" ({'; '.join(detail)})" if detail else ""))

    if args.out:
        Path(args.out).write_text(json.dumps({"default_sha256": default_sha, "rows": rows},
                                             indent=1), encoding="utf-8")
        print(f"[matrix] wrote {args.out}")
    failed = [r["knob"] for r in rows if not r["ok"]]
    status = "PASS" if ok and not failed else "FAIL"
    print(f"\n[{status}] knob build matrix: {len(rows) - len(failed)}/{len(rows)} knobs")
    if failed:
        print("  failing knobs: " + ", ".join(failed))
    return 0 if (ok and not failed) else 1


if __name__ == "__main__":
    sys.exit(main())
