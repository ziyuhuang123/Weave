"""One-command resumable L0/L1 recalibration, holdout validation, reporting, and bundling pipeline.

Designed for shared multi-GPU machines:
  - Runs each GPU step (hwprobe, per-shape calibration, per-shape holdout/ref validation)
    as an isolated subprocess segment with a hard timeout cap (``--max-segment-s <= 1200``,
    i.e. <= 20 min) and releases ``--gpu-lock-cmd`` between every segment.
  - Persists atomic checkpoint state in ``<work_dir>/state.json`` after every segment so
    interrupted or timed-out runs resume cleanly without redoing finished segments.
  - Enforces the calibration/validation separation and the publication gates:
      * Strictly disjoint purely-synthetic calibration (rejects any ``natural`` point).
      * Pass/fail gates evaluated strictly on Holdout 9 (``S={2048,6144,12288} x zipf:{0.7,1.2,2.0}``):
        ``geomean_model_over_oracle <= 1.02``, ``max_regret <= 5%``,
        ``geomean_model_over_compiled_default <= 1.00``.
      * Reference 24 cells reported in a separate diagnostic table when ``--include-ref`` is set.
      * Report lists exact ``method.points[].kind`` counts for every calibrated profile.
      * Bundling verifies canonical public ``hw_id``/``device_name``, strips raw traces,
        audits for forbidden internal tokens/paths, and confirms ``RuntimeSelector`` discovery.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import costmodel as cm
from . import costmodel_calibrate as cc
from . import fingerprint as fp
from . import precision as prec

STATE_SCHEMA = "weave_recalibrate_state/v1"
REPORT_SCHEMA = "weave_recalibrate_report/v1"
MAX_ALLOWED_SEGMENT_S = 1200  # Hard 20-minute ceiling per GPU segment

HOLDOUT_S_CSV = ",".join(str(s) for s in cc.HOLDOUT_S)
HOLDOUT_ROUTINGS_CSV = ",".join(cc.HOLDOUT_ROUTINGS)
REF_S_CSV = ",".join(str(s) for s in cc.REFERENCE_S)
REF_ROUTINGS_CSV = ",".join(cc.REFERENCE_ROUTINGS)

ALLOWED_SYNTHETIC_KINDS = frozenset({"grid", "spread", "comm", "concentrated", "hotrank", "imbalanced", "k_hot", "skew"})

# Sanitization guard for bundled profiles: forbid non-public SKU labels, host paths, usernames, IPs.
_FORBIDDEN_BUNDLE_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("internal_sku", re.compile(r"\bL2\d[A-Za-z0-9_-]*\b", re.IGNORECASE)),
    ("unix_home_path", re.compile(r"(?:/home/[A-Za-z0-9._-]+/|/root/[A-Za-z0-9._-]+/)")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+")),
    ("rfc1918_ip", re.compile(r"\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b")),
)

# Pass/fail gate thresholds on Holdout 9; see docs/TUNABLE_PARAMETERS.md for the published results.
GATE_MAX_GEOMEAN = 1.02
GATE_MAX_REGRET = 0.05
GATE_MAX_VS_COMPILED_DEFAULT = 1.00


BENCH_SCRIPT_RELPATH = ("tests", "bench_costmodel_e2e.py")


def resolve_bench_script(root: Path) -> str:
    """Locate the validation harness, which lives in the repo and not in the wheel.

    ``MANIFEST.in`` prunes ``tests`` and ``setup.py`` packages only ``weave_moe*``, so an
    installed copy has no ``tests/bench_costmodel_e2e.py``. Fail closed here, before any
    GPU segment is planned, rather than letting the interpreter emit a bare
    "can't open file" several minutes into a run.
    """
    script = root.joinpath(*BENCH_SCRIPT_RELPATH)
    if script.is_file():
        return str(script)
    raise FileNotFoundError(
        f"recalibrate validation needs {script}, which is not shipped in the installed "
        f"package (tests/ is excluded from the wheel). Either run from a source checkout, "
        f"or pass --repo-root pointing at one. To calibrate without validation, use "
        f"--stages hwprobe,calibrate,report,bundle."
    )


def default_ep_for_family(family: str) -> int:
    arch = prec.normalize_arch_family(family)
    return 4 if arch == "sm10x" else 8


def default_fingerprint_for_target(family: str, ep: int) -> fp.HardwareFingerprint:
    """Public canonical HardwareFingerprint for offline/dry-run planning."""
    arch = prec.normalize_arch_family(family)
    if arch == "sm10x":
        return fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, int(ep))
    if arch == "sm90":
        return fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 232448, 52428800, int(ep))
    return fp.HardwareFingerprint(9, 4, "AMD Instinct MI308X", 80, 65536, 4 * 2 ** 20, int(ep), "gfx942")


def resolve_model_list(spec: str) -> List[str]:
    """Expand ``paper | oss | all | csv`` into an ordered deduplicated list of model names."""
    out: List[str] = []
    seen = set()
    for raw in str(spec or "all").split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok == "paper":
            items = list(fp.PAPER_MODELS)
        elif tok == "oss":
            items = list(fp.OSS_MODELS)
        elif tok == "all":
            items = list(fp.ALL_CALIBRATION_MODELS)
        else:
            # Validate preset / E_K_H_I syntax immediately
            fp.resolve_model_preset(tok)
            items = [tok]
        for item in items:
            if item not in seen:
                seen.add(item)
                out.append(item)
    if not out:
        raise ValueError(f"empty model list from spec={spec!r}")
    return out


def resolve_precision_list(spec: str, family: str) -> List[str]:
    """Expand ``auto | csv`` into canonical precisions for ``family``."""
    arch = prec.normalize_arch_family(family)
    raw = str(spec or "auto").strip().lower()
    if raw in ("", "auto"):
        return list(prec.SUPPORTED_PRECISIONS[arch])
    out: List[str] = []
    seen = set()
    for tok in raw.split(","):
        t = tok.strip()
        if not t:
            continue
        cp = prec.canonical_precision(t)
        if cp not in seen:
            seen.add(cp)
            out.append(cp)
    if not out:
        raise ValueError(f"empty precision list from spec={spec!r}")
    return out


def sanitize_check_text(text: str) -> List[str]:
    """Return a list of forbidden-token findings (empty list means clean for bundling)."""
    hits: List[str] = []
    for label, pat in _FORBIDDEN_BUNDLE_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(f"{label}:{m.group(0)!r}")
    return hits


def point_kind_counts(op_doc: Dict[str, Any]) -> Dict[str, int]:
    """Count ``method.points[].kind`` occurrences in an OpProfile JSON document."""
    pts = (op_doc.get("method") or {}).get("points")
    if not isinstance(pts, list):
        return {}
    cnt = Counter(str(pt.get("kind", "unknown")) for pt in pts)
    return dict(sorted(cnt.items()))


def evaluate_holdout_gate(val_doc: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate the publication pass/fail gates on a Holdout 9 validation JSON."""
    summary = dict(val_doc.get("summary") or {})
    gm = summary.get("geomean_model_over_oracle")
    mx = summary.get("max_regret")
    cd = summary.get("geomean_model_over_compiled_default")
    n_cells = int(summary.get("n_cells", len(val_doc.get("cells") or [])))
    reasons: List[str] = []
    if n_cells != 9:
        reasons.append(f"expected 9 holdout cells, got {n_cells}")
    def _gate(name: str, value: Any, limit: float) -> None:
        # A missing metric still fails the gate, but it was not measured -- saying
        # "None > 1.02" reads as a measured overshoot.
        if value is None:
            reasons.append(f"{name} is missing from the validation summary (not measured)")
        elif float(value) > limit:
            reasons.append(f"{name}={value} > {limit}")

    _gate("geomean_model_over_oracle", gm, GATE_MAX_GEOMEAN)
    _gate("max_regret", mx, GATE_MAX_REGRET)
    _gate("geomean_model_over_compiled_default", cd, GATE_MAX_VS_COMPILED_DEFAULT)
    return {
        "pass": len(reasons) == 0,
        "reasons": reasons,
        "n_cells": n_cells,
        "geomean_model_over_oracle": gm,
        "max_regret": mx,
        "geomean_model_over_compiled_default": cd,
    }


@dataclass
class SegmentSpec:
    seg_id: str
    stage: str                    # hwprobe | calibrate | validate_holdout | validate_ref
    model: Optional[str]
    precision: Optional[str]
    cmd: List[str]
    output_path: Path
    uses_gpu: bool = True
    notes: str = ""


@dataclass
class PipelinePlan:
    hw: fp.HardwareFingerprint
    work_dir: Path
    bundle_dir: Path
    hw_profile_path: Path
    models: List[str]
    precisions: List[str]
    segments: List[SegmentSpec] = field(default_factory=list)
    skipped: List[Dict[str, Any]] = field(default_factory=list)
    pairs: List[Dict[str, Any]] = field(default_factory=list)


def build_plan(
    *,
    hw: fp.HardwareFingerprint,
    models: Sequence[str],
    precisions: Sequence[str],
    work_dir: Path,
    bundle_dir: Path,
    python_exe: str = sys.executable,
    repo_root: Optional[Path] = None,
    hw_profile_override: Optional[Path] = None,
    include_ref: bool = False,
    calib_buffer_s: int = 8192,
    val_buffer_s: int = 16384,
    rounds: int = 3,
    seed: int = 20261126,
    stages: Optional[Sequence[str]] = None,
) -> PipelinePlan:
    """Build the ordered deterministic segment plan for one target GPU machine."""
    root = repo_root or Path(__file__).resolve().parents[2]
    fam = hw.family or "blackwell"
    active_stages = set(stages) if stages is not None else {
        "hwprobe", "calibrate", "validate_holdout", "report", "bundle",
        *(("validate_ref",) if include_ref else ()),
    }
    hw_out = hw_profile_override if hw_profile_override is not None else (work_dir / "hw" / f"hw__{hw.hw_id}.json")
    plan = PipelinePlan(
        hw=hw, work_dir=work_dir, bundle_dir=bundle_dir, hw_profile_path=hw_out,
        models=list(models), precisions=list(precisions),
    )

    if "hwprobe" in active_stages and hw_profile_override is None:
        plan.segments.append(SegmentSpec(
            seg_id=f"hwprobe__{hw.hw_id}",
            stage="hwprobe",
            model=None,
            precision=None,
            cmd=[python_exe, "-m", "weave_moe.mega.hwprobe", "--ep", str(hw.ep), "--out", str(hw_out)],
            output_path=hw_out,
            uses_gpu=True,
        ))

    bench_script = (resolve_bench_script(root)
                    if {"validate_holdout", "validate_ref"} & active_stages else "")
    for model in models:
        E, K, H, I = fp.resolve_model_preset(model)
        for mma in precisions:
            why = prec.check_shape_precision_supported(E, K, H, I, mma, fam, hw.ep)
            if why is not None:
                plan.skipped.append({
                    "model": model, "precision": mma, "dims": [E, K, H, I], "reason": why,
                })
                continue
            mk = cm.model_key(E, K, H, I, 0, mma)
            op_out = work_dir / "op" / f"op__{hw.hw_id}__{mk}.json"
            hold_out = work_dir / "val" / f"hold9__{model}__{mma}.json"
            ref_out = work_dir / "val" / f"ref24__{model}__{mma}.json"
            advisory = ""
            if fam == "cdna3" and not prec.amd_ep8_prebuilt_supported(E, K, H, I):
                advisory = "cdna3 ISA-legal; requires MODEL_SPECS/.co build entry on MI308X"
            plan.pairs.append({
                "model": model, "precision": mma, "dims": [E, K, H, I], "model_key": mk,
                "op_path": str(op_out), "hold_path": str(hold_out), "ref_path": str(ref_out),
                "advisory": advisory,
            })
            if "calibrate" in active_stages:
                plan.segments.append(SegmentSpec(
                    seg_id=f"calibrate__{model}__{mma}",
                    stage="calibrate",
                    model=model,
                    precision=mma,
                    cmd=[
                        python_exe, "-m", "weave_moe.mega.costmodel_calibrate",
                        "--model", model,
                        "--precision", mma,
                        "--ep", str(hw.ep),
                        "--hw-profile", str(hw_out),
                        "--buffer-s", str(calib_buffer_s),
                        "--rounds", str(rounds),
                        "--seed", str(seed),
                        "--out", str(op_out),
                    ],
                    output_path=op_out,
                    uses_gpu=True,
                    notes=advisory,
                ))
            alias_flag = ["--alias-default-kernel", "1"] if mma in ("fp4xfp4", "bf16") else []
            if "validate_holdout" in active_stages:
                plan.segments.append(SegmentSpec(
                    seg_id=f"validate_holdout__{model}__{mma}",
                    stage="validate_holdout",
                    model=model,
                    precision=mma,
                    cmd=[
                        python_exe, bench_script,
                        "--model", model,
                        "--num-processes", str(hw.ep),
                        "--mma-type", mma,
                        "--op-profile", str(op_out),
                        "--s-list", HOLDOUT_S_CSV,
                        "--routings", HOLDOUT_ROUTINGS_CSV,
                        "--buffer-s", str(val_buffer_s),
                        "--rounds", str(rounds),
                        "--seed", str(seed),
                        *alias_flag,
                        "--out", str(hold_out),
                    ],
                    output_path=hold_out,
                    uses_gpu=True,
                ))
            if "validate_ref" in active_stages:
                plan.segments.append(SegmentSpec(
                    seg_id=f"validate_ref__{model}__{mma}",
                    stage="validate_ref",
                    model=model,
                    precision=mma,
                    cmd=[
                        python_exe, bench_script,
                        "--model", model,
                        "--num-processes", str(hw.ep),
                        "--mma-type", mma,
                        "--op-profile", str(op_out),
                        "--s-list", REF_S_CSV,
                        "--routings", REF_ROUTINGS_CSV,
                        "--buffer-s", str(val_buffer_s),
                        "--rounds", str(rounds),
                        "--seed", str(seed),
                        *alias_flag,
                        "--out", str(ref_out),
                    ],
                    output_path=ref_out,
                    uses_gpu=True,
                ))
    return plan


def wrap_with_gpu_lock(cmd: Sequence[str], gpu_lock_cmd: Optional[str]) -> List[str]:
    """Wrap one segment command with an optional GPU lock prefix (released when segment exits)."""
    if not gpu_lock_cmd or not str(gpu_lock_cmd).strip():
        return list(cmd)
    prefix = shlex.split(str(gpu_lock_cmd).strip())
    return prefix + list(cmd)


def _default_runner(cmd: Sequence[str], timeout_s: int, cwd: Optional[Path] = None) -> Tuple[int, str, bool]:
    """Run one segment subprocess with hard timeout; returns ``(returncode, message, timed_out)``."""
    try:
        proc = subprocess.run(
            list(cmd), cwd=str(cwd) if cwd else None,
            timeout=int(timeout_s), capture_output=True, text=True,
        )
        msg = (proc.stderr or proc.stdout or "")[-400:].strip()
        return int(proc.returncode), msg, False
    except subprocess.TimeoutExpired:
        return 124, f"segment exceeded max_segment_s={timeout_s}s and was terminated", True


def load_state(state_path: Path, hw: fp.HardwareFingerprint) -> Dict[str, Any]:
    if state_path.is_file():
        doc = json.loads(state_path.read_text(encoding="utf-8"))
        if doc.get("schema") == STATE_SCHEMA:
            return doc
    return {
        "schema": STATE_SCHEMA,
        "hw_id": hw.hw_id,
        "device_name": hw.device_name,
        "family": hw.family,
        "ep": hw.ep,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "segments": {},
    }


def save_state(state: Dict[str, Any], state_path: Path) -> None:
    state["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cm.save_json(state, state_path)


def generate_report(plan: PipelinePlan, state: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """Build structured ``report.json`` and human-readable ``report.md`` (Holdout 9 vs Ref 24)."""
    hold_rows: List[Dict[str, Any]] = []
    ref_rows: List[Dict[str, Any]] = []
    calib_rows: List[Dict[str, Any]] = []

    for pair in plan.pairs:
        model, mma = pair["model"], pair["precision"]
        op_p = Path(pair["op_path"])
        hold_p = Path(pair["hold_path"])
        ref_p = Path(pair["ref_path"])

        kinds: Dict[str, int] = {}
        disjoint_ok = True
        op_present = op_p.is_file()
        if op_present:
            op_doc = json.loads(op_p.read_text(encoding="utf-8"))
            kinds = point_kind_counts(op_doc)
            bad_kinds = sorted(set(kinds.keys()) - ALLOWED_SYNTHETIC_KINDS)
            disjoint_ok = len(bad_kinds) == 0
            calib_rows.append({
                "model": model, "precision": mma, "op_path": op_p.name,
                "n_points": sum(kinds.values()), "point_kinds": kinds,
                "purely_synthetic": disjoint_ok, "bad_kinds": bad_kinds,
                "advisory": pair.get("advisory", ""),
            })
        else:
            calib_rows.append({
                "model": model, "precision": mma, "op_path": op_p.name,
                "n_points": 0, "point_kinds": {}, "purely_synthetic": False,
                "bad_kinds": ["missing_op_profile"], "advisory": pair.get("advisory", ""),
            })

        if hold_p.is_file():
            hdoc = json.loads(hold_p.read_text(encoding="utf-8"))
            gate = evaluate_holdout_gate(hdoc)
            if not disjoint_ok:
                gate["pass"] = False
                gate["reasons"].append("calibration profile contains non-synthetic point kinds")
            hold_rows.append({
                "model": model, "precision": mma, **gate, "point_kinds": kinds,
            })
        else:
            hold_rows.append({
                "model": model, "precision": mma, "pass": False,
                "reasons": ["missing holdout validation output"], "n_cells": 0,
                "geomean_model_over_oracle": None, "max_regret": None,
                "geomean_model_over_compiled_default": None, "point_kinds": kinds,
            })

        if ref_p.is_file():
            rdoc = json.loads(ref_p.read_text(encoding="utf-8"))
            s = dict(rdoc.get("summary") or {})
            ref_rows.append({
                "model": model, "precision": mma,
                "n_cells": int(s.get("n_cells", len(rdoc.get("cells") or []))),
                "geomean_model_over_oracle": s.get("geomean_model_over_oracle"),
                "max_regret": s.get("max_regret"),
                "geomean_model_over_compiled_default": s.get("geomean_model_over_compiled_default"),
            })

    n_pass = sum(1 for r in hold_rows if r["pass"])
    report: Dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "hw_id": plan.hw.hw_id,
        "device_name": plan.hw.device_name,
        "family": plan.hw.family,
        "ep": plan.hw.ep,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gate_thresholds": {
            "geomean_model_over_oracle_max": GATE_MAX_GEOMEAN,
            "max_regret_max": GATE_MAX_REGRET,
            "geomean_model_over_compiled_default_max": GATE_MAX_VS_COMPILED_DEFAULT,
        },
        "holdout_summary": {"passed": n_pass, "total": len(hold_rows), "all_passed": n_pass == len(hold_rows)},
        "calibration": calib_rows,
        "holdout_9": hold_rows,
        "reference_24": ref_rows,
        "skipped": plan.skipped,
        "segments_state": state.get("segments", {}),
    }

    def _fmt(val: Optional[float], pct: bool = False) -> str:
        if val is None:
            return "n/a"
        return f"{float(val) * 100.0:.2f}%" if pct else f"{float(val):.5f}"

    lines = [
        f"# Weave Cost-Model Recalibration Report — `{plan.hw.hw_id}`",
        "",
        f"- **Hardware**: `{plan.hw.device_name}` (`family={plan.hw.family}`, `EP={plan.hw.ep}`)",
        f"- **Holdout 9 Gate**: **{n_pass}/{len(hold_rows)} PASS** "
        f"(criteria: `geomean <= {GATE_MAX_GEOMEAN}`, `max_regret <= {GATE_MAX_REGRET*100:.0f}%`, "
        f"`vs_compiled_default <= {GATE_MAX_VS_COMPILED_DEFAULT}`)",
        "",
        "## Holdout 9 Gate Results (`S in {2048,6144,12288} x {zipf:0.7,zipf:1.2,zipf:2.0}`)",
        "",
        "| Model | Precision | Cells | Geomean vs Oracle | Max Regret | Geomean vs Compiled Default | Status | Notes |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for r in hold_rows:
        st = "PASS" if r["pass"] else "FAIL"
        notes = "; ".join(r.get("reasons") or [])
        lines.append(
            f"| {r['model']} | {r['precision']} | {r['n_cells']} | "
            f"{_fmt(r['geomean_model_over_oracle'])} | {_fmt(r['max_regret'], pct=True)} | "
            f"{_fmt(r['geomean_model_over_compiled_default'])} | {st} | {notes} |"
        )

    lines.extend([
        "",
        "## Calibration Point Provenance (`method.points[].kind`)",
        "",
        "| Model | Precision | Total Points | `method.points[].kind` Counts | Purely Synthetic |",
        "|---|---|---:|---|---|",
    ])
    for c in calib_rows:
        kinds_str = ", ".join(f"`{k}`={v}" for k, v in c["point_kinds"].items()) or "none"
        lines.append(
            f"| {c['model']} | {c['precision']} | {c['n_points']} | {kinds_str} | "
            f"{'YES' if c['purely_synthetic'] else 'NO (' + ','.join(c['bad_kinds']) + ')'} |"
        )

    if ref_rows:
        lines.extend([
            "",
            "## Reference 24 Diagnostic Results (Separate from Holdout Gate)",
            "",
            "| Model | Precision | Cells | Geomean vs Oracle | Max Regret | Geomean vs Compiled Default |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for r in ref_rows:
            lines.append(
                f"| {r['model']} | {r['precision']} | {r['n_cells']} | "
                f"{_fmt(r['geomean_model_over_oracle'])} | {_fmt(r['max_regret'], pct=True)} | "
                f"{_fmt(r['geomean_model_over_compiled_default'])} |"
            )

    if plan.skipped:
        lines.extend([
            "",
            "## Skipped Unsupported `(Model, Precision)` Pairs",
            "",
            "| Model | Precision | Reason |",
            "|---|---|---|",
        ])
        for sk in plan.skipped:
            lines.append(f"| {sk['model']} | {sk['precision']} | {sk['reason']} |")

    return report, "\n".join(lines) + "\n"


def _canonicalize_for_bundle(doc: Dict[str, Any], target_hw: fp.HardwareFingerprint,
                             *, strip_points: bool = True) -> Tuple[Dict[str, Any], str]:
    """Normalize, validate hardware identity, strip traces, and audit sanitization for one profile."""
    out = copy.deepcopy(doc)
    schema = str(out.get("schema", ""))
    if schema == cm.HW_SCHEMA:
        if out.get("hw_id") != target_hw.hw_id:
            raise ValueError(f"HwProfile hw_id={out.get('hw_id')!r} does not match target {target_hw.hw_id!r}")
        if isinstance(out.get("source"), dict):
            out["source"]["device"] = target_hw.device_name
        fname = f"hw__{target_hw.hw_id}.json"
    elif schema == cm.OP_SCHEMA:
        if out.get("hw_id") != target_hw.hw_id:
            raise ValueError(f"OpProfile hw_id={out.get('hw_id')!r} does not match target {target_hw.hw_id!r}")
        m = out.get("model") or {}
        if int(m.get("ep", -1)) != target_hw.ep:
            raise ValueError(f"OpProfile ep={m.get('ep')!r} does not match target ep={target_hw.ep}")
        for v in out.get("variants") or []:
            legacy_pi = v.pop("pi_us", 0.0)
            if legacy_pi and abs(float(legacy_pi)) > 1e-12:
                raise ValueError(f"non-zero legacy pi_us in variant {v.get('name')}")
        method = out.get("method")
        if isinstance(method, dict):
            if "hw_profile" in method and isinstance(method["hw_profile"], str):
                method["hw_profile"] = Path(method["hw_profile"]).name
            if strip_points:
                pts = method.pop("points", None)
                if pts is not None:
                    method["num_calibration_points"] = len(pts)
                    method["calibration_point_kinds"] = sorted({str(pt.get("kind", "grid")) for pt in pts})
        mk = cm.model_key(int(m["E"]), int(m["K"]), int(m["H"]), int(m["I"]),
                          int(m.get("shared", 0)), str(m["mma_type"]))
        fname = f"op__{target_hw.hw_id}__{mk}.json"
    else:
        raise ValueError(f"unsupported profile schema {schema!r}")

    payload = json.dumps(out, indent=1, ensure_ascii=False) + "\n"
    hits = sanitize_check_text(payload)
    if hits:
        raise ValueError(f"sanitization audit failed for {fname}: {hits}")
    return out, fname


def bundle_profiles(plan: PipelinePlan, report: Dict[str, Any], *,
                    bundle_only_passing: bool = True,
                    strip_points: bool = True) -> Dict[str, Any]:
    """Bundle verified HwProfile and OpProfiles into ``plan.bundle_dir`` and check discovery."""
    plan.bundle_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    skipped_bundle: List[Dict[str, str]] = []
    pass_map = {(r["model"], r["precision"]): bool(r["pass"]) for r in report.get("holdout_9", [])}

    if plan.hw_profile_path.is_file():
        hw_doc = json.loads(plan.hw_profile_path.read_text(encoding="utf-8"))
        conv_hw, fname = _canonicalize_for_bundle(hw_doc, plan.hw, strip_points=strip_points)
        cm.save_json(conv_hw, plan.bundle_dir / fname)
        written.append(fname)

    for pair in plan.pairs:
        model, mma = pair["model"], pair["precision"]
        op_p = Path(pair["op_path"])
        if not op_p.is_file():
            skipped_bundle.append({"model": model, "precision": mma, "reason": "missing op profile"})
            continue
        if bundle_only_passing and not pass_map.get((model, mma), False):
            skipped_bundle.append({"model": model, "precision": mma, "reason": "did not pass Holdout 9 gate"})
            continue
        before = json.loads(op_p.read_text(encoding="utf-8"))
        conv, fname = _canonicalize_for_bundle(before, plan.hw, strip_points=strip_points)
        # Verify selection parity pre- vs post-bundling on a quick synthetic check
        p_before = cm.OpProfile.from_dict(before)
        p_after = cm.OpProfile.from_dict(conv)
        E, ep = int(p_after.model["E"]), max(1, int(p_after.model.get("ep", plan.hw.ep)))
        epr = max(1, E // ep)
        for mult in (4, 64):
            _, pb = cm.select(p_before, [[mult] * epr for _ in range(ep)])
            _, pa = cm.select(p_after, [[mult] * epr for _ in range(ep)])
            if pb[0].variant != pa[0].variant or abs(pb[0].us - pa[0].us) > 1e-9:
                raise ValueError(f"bundling parity mismatch for {fname}: {pb[0]} vs {pa[0]}")
        out_p = plan.bundle_dir / fname
        cm.save_json(conv, out_p)
        # Confirm resolver discovers the bundled file cleanly
        E, K, H, I = pair["dims"]
        found = cm.find_op_profile_path(plan.hw.hw_id, E, K, H, I, 0, mma, override_dir=str(plan.bundle_dir))
        if found is None or found.resolve() != out_p.resolve():
            raise RuntimeError(f"discovery verification failed for {fname}: got {found}")
        written.append(fname)

    return {"bundle_dir": str(plan.bundle_dir), "written": written, "skipped": skipped_bundle}


def run_pipeline(
    plan: PipelinePlan,
    *,
    max_segment_s: int = MAX_ALLOWED_SEGMENT_S,
    gpu_lock_cmd: Optional[str] = None,
    resume: bool = True,
    force: bool = False,
    dry_run: bool = False,
    run_report: bool = True,
    run_bundle: bool = True,
    bundle_only_passing: bool = True,
    runner: Optional[Callable[[Sequence[str], int, Optional[Path]], Tuple[int, str, bool]]] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute the planned segments with checkpointing, hard segment cap, and lock release."""
    if not (1 <= int(max_segment_s) <= MAX_ALLOWED_SEGMENT_S):
        raise ValueError(f"max_segment_s must be in [1, {MAX_ALLOWED_SEGMENT_S}] (<= 20 min), got {max_segment_s}")

    if dry_run:
        return {
            "dry_run": True,
            "hw_id": plan.hw.hw_id,
            "device_name": plan.hw.device_name,
            "max_segment_s": int(max_segment_s),
            "gpu_lock_cmd": gpu_lock_cmd or "",
            "segments": [
                {
                    "seg_id": s.seg_id, "stage": s.stage, "model": s.model, "precision": s.precision,
                    "output_path": str(s.output_path),
                    "cmd": wrap_with_gpu_lock(s.cmd, gpu_lock_cmd if s.uses_gpu else None),
                    "notes": s.notes,
                }
                for s in plan.segments
            ],
            "skipped": plan.skipped,
        }

    plan.work_dir.mkdir(parents=True, exist_ok=True)
    state_path = plan.work_dir / "state.json"
    state = load_state(state_path, plan.hw) if resume else load_state(Path("__nonexistent__"), plan.hw)
    exec_fn = runner if runner is not None else _default_runner
    root = repo_root or Path(__file__).resolve().parents[2]

    executed: List[str] = []
    reused: List[str] = []
    failed: List[str] = []

    for seg in plan.segments:
        prev = state["segments"].get(seg.seg_id)
        if (not force and resume and prev and prev.get("status") == "done"
                and seg.output_path.is_file()):
            reused.append(seg.seg_id)
            continue

        seg.output_path.parent.mkdir(parents=True, exist_ok=True)
        full_cmd = wrap_with_gpu_lock(seg.cmd, gpu_lock_cmd if seg.uses_gpu else None)
        state["segments"][seg.seg_id] = {
            "stage": seg.stage, "model": seg.model, "precision": seg.precision,
            "status": "running", "output_path": str(seg.output_path),
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        save_state(state, state_path)

        t0 = time.monotonic()
        rc, msg, timed_out = exec_fn(full_cmd, int(max_segment_s), root)
        wall_s = round(time.monotonic() - t0, 2)

        if timed_out:
            status = "timeout"
        elif rc == 0 and seg.output_path.is_file():
            # Reject any non-synthetic calibration point immediately after the segment
            if seg.stage == "calibrate":
                op_doc = json.loads(seg.output_path.read_text(encoding="utf-8"))
                kinds = point_kind_counts(op_doc)
                bad = sorted(set(kinds.keys()) - ALLOWED_SYNTHETIC_KINDS)
                if bad:
                    status = "failed"
                    msg = f"calibration output contains non-synthetic point kinds: {bad}"
                else:
                    status = "done"
            else:
                status = "done"
        else:
            status = "failed"
            if rc == 0 and not seg.output_path.is_file():
                msg = f"command exited 0 but expected output missing: {seg.output_path}"

        state["segments"][seg.seg_id] = {
            "stage": seg.stage, "model": seg.model, "precision": seg.precision,
            "status": status, "returncode": rc, "wall_s": wall_s,
            "output_path": str(seg.output_path), "error": "" if status == "done" else msg,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        save_state(state, state_path)

        if status == "done":
            executed.append(seg.seg_id)
        else:
            failed.append(seg.seg_id)

    result: Dict[str, Any] = {
        "dry_run": False,
        "hw_id": plan.hw.hw_id,
        "state_path": str(state_path),
        "executed": executed,
        "reused": reused,
        "failed": failed,
    }

    report_doc: Optional[Dict[str, Any]] = None
    if run_report:
        report_doc, report_md = generate_report(plan, state)
        cm.save_json(report_doc, plan.work_dir / "report.json")
        (plan.work_dir / "report.md").write_text(report_md, encoding="utf-8", newline="\n")
        result["report_json"] = str(plan.work_dir / "report.json")
        result["report_md"] = str(plan.work_dir / "report.md")
        result["holdout_summary"] = report_doc["holdout_summary"]

    if run_bundle and report_doc is not None:
        result["bundle"] = bundle_profiles(
            plan, report_doc, bundle_only_passing=bundle_only_passing, strip_points=True,
        )

    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="weave-moe recalibrate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--models", default="all",
                    help="model set: paper | oss | all | comma-separated presets (default: all)")
    ap.add_argument("--precisions", default="auto",
                    help="precision set: auto | comma-separated precisions (default: auto)")
    ap.add_argument("--family", default=None,
                    help="override GPU family for offline/dry-run planning (blackwell | hopper | cdna3)")
    ap.add_argument("--ep", type=int, default=None,
                    help="EP size (default: 4 for blackwell, 8 for hopper/cdna3)")
    ap.add_argument("--work-dir", default="results/recalibrate",
                    help="checkpoint, raw outputs, and report directory")
    ap.add_argument("--bundle-dir", default=str(cm.bundled_dir()),
                    help="destination directory for verified bundled profiles")
    ap.add_argument("--hw-profile", default=None,
                    help="reuse an existing L0 hw__*.json instead of running hwprobe")
    ap.add_argument("--include-ref", action="store_true",
                    help="also run separate 24-cell reference validation segments")
    ap.add_argument("--stages", default=None,
                    help="comma subset of stages: hwprobe,calibrate,validate_holdout,validate_ref,report,bundle")
    ap.add_argument("--max-segment-s", type=int, default=MAX_ALLOWED_SEGMENT_S,
                    help=f"hard timeout cap per GPU segment in seconds (<= {MAX_ALLOWED_SEGMENT_S})")
    ap.add_argument("--gpu-lock-cmd", default="",
                    help="lock wrapper prefix executed per GPU segment (e.g. 'flock /tmp/weave_gpu.lock')")
    ap.add_argument("--buffer-s", type=int, default=8192, help="calibration buffer S_global")
    ap.add_argument("--val-buffer-s", type=int, default=16384, help="validation buffer S_global")
    ap.add_argument("--rounds", type=int, default=3, help="timing rounds per point/cell")
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--no-resume", action="store_true", help="ignore prior state.json and start fresh")
    ap.add_argument("--force", action="store_true", help="re-run segments even if already done")
    ap.add_argument("--bundle-all", action="store_true",
                    help="bundle all calibrated profiles even if holdout gate failed")
    ap.add_argument("--dry-run", action="store_true", help="print planned segments without running GPUs")
    ap.add_argument("--repo-root", default=None,
                    help="source checkout holding tests/bench_costmodel_e2e.py; required for "
                         "the validation stages when running from an installed wheel")
    args = ap.parse_args(argv)

    if args.family:
        ep = int(args.ep) if args.ep else default_ep_for_family(args.family)
        hw = default_fingerprint_for_target(args.family, ep)
    else:
        ep_guess = int(args.ep) if args.ep else 4
        hw = fp.query_fingerprint(ep_guess)
        if args.ep is None and hw.family in ("hopper", "cdna3") and hw.ep != 8:
            hw = fp.query_fingerprint(8)

    models = resolve_model_list(args.models)
    precisions = resolve_precision_list(args.precisions, hw.family or "blackwell")
    stage_list = [s.strip() for s in args.stages.split(",") if s.strip()] if args.stages else None
    try:
        plan = build_plan(
            hw=hw,
            models=models,
            precisions=precisions,
            work_dir=Path(args.work_dir),
            bundle_dir=Path(args.bundle_dir),
            hw_profile_override=Path(args.hw_profile) if args.hw_profile else None,
            include_ref=bool(args.include_ref),
            calib_buffer_s=int(args.buffer_s),
            val_buffer_s=int(args.val_buffer_s),
            rounds=int(args.rounds),
            seed=int(args.seed),
            stages=stage_list,
            repo_root=Path(args.repo_root).resolve() if args.repo_root else None,
        )
    except FileNotFoundError as exc:
        print(f"weave-moe recalibrate: {exc}", file=sys.stderr)
        return 2
    run_report = stage_list is None or "report" in stage_list
    run_bundle = stage_list is None or "bundle" in stage_list
    res = run_pipeline(
        plan,
        max_segment_s=int(args.max_segment_s),
        gpu_lock_cmd=args.gpu_lock_cmd or None,
        resume=not args.no_resume,
        force=bool(args.force),
        dry_run=bool(args.dry_run),
        run_report=run_report,
        run_bundle=run_bundle,
        bundle_only_passing=not args.bundle_all,
        repo_root=Path(args.repo_root).resolve() if args.repo_root else None,
    )
    print(json.dumps(res, indent=2))
    if not args.dry_run and res.get("failed"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
