from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import array
import re
from ._model_profiles import Variant

HOST_BM_CANDIDATES = (16, 32, 64, 128, 192, 240)

def _distinct_bms(variants: Sequence[Variant]) -> List[int]:
    return sorted({int(v.block_m) for v in variants} | {int(v.bm2()) for v in variants}
                  | set(HOST_BM_CANDIDATES))

def _doc_names(hw_id: str, precision: str, kernel_base: Optional[str] = None) -> List[str]:
    """Candidate deploy-doc filenames, most specific first.

    One hw_id x precision can serve two kernel bases with different candidate sets and
    different measured timings (B300 fp8xfp4: retired v1 vs shipped v2), so a base-specific
    document wins over the generic one when the buffer reports that base.
    """
    names = []
    if kernel_base:
        names.append(f"hwmodel__{hw_id}__{precision}__{kernel_base}.json")
    names.append(f"hwmodel__{hw_id}__{precision}.json")
    return names

def _doc_dirs(override_dir: Optional[str] = None) -> List[Path]:
    dirs = []
    if override_dir:
        dirs.append(Path(override_dir))
    dirs.append(Path(__file__).resolve().parent / "profiles")
    return dirs

_EP_SUFFIX_RE = re.compile(r"_ep\d+$")

def _pick_doc(dirs: Sequence[Path], hw_id: str, precision: str,
              kernel_base: Optional[str]) -> Optional[Path]:
    """First existing candidate, dropping an ambiguous generic fallback.

    For most hw_id x precision pairs the generic document is the only study, so it serves
    every base.  When a base-specific sibling exists (B300 fp8xfp4: retired v1 generic plus
    shipped v2), the generic document is *another kernel's* measurements: a base with no
    document of its own (``v2_sgl``) must keep compiled_default rather than be steered by it.

    If no document exists for the exact ``hw_id`` (e.g. an uncalibrated EP size on the same
    GPU silicon), fall back to a sibling-EP document on the same silicon while preserving the
    same kernel-base isolation rules (preferring ``default_preferred`` Scheme B documents).
    """
    names = _doc_names(hw_id, precision, kernel_base)
    if kernel_base and kernel_base != "v1" and len(names) > 1:
        stem = f"hwmodel__{hw_id}__{precision}__"
        if any(p.name.startswith(stem) for d in dirs for p in d.glob(stem + "*.json")):
            names = names[:1]
    for d in dirs:
        for fn in names:
            p = d / fn
            if p.exists():
                return p
    # Cross-EP silicon fallback: hardware compute/timeline scalars are GPU properties, while
    # target EP interconnect bandwidth comes from the target EP's own hw__<hw_id>.json.
    base = _EP_SUFFIX_RE.sub("", str(hw_id))
    if base != hw_id:
        import json
        # Respect kernel-base isolation across the silicon: if any sibling has a base-specific
        # doc and kernel_base != "v1", never fall back to a generic v1 doc for another base.
        allow_generic = True
        if kernel_base and kernel_base != "v1":
            if any(True for d in dirs
                   for _ in d.glob(f"hwmodel__{base}_ep*__{precision}__*.json")):
                allow_generic = False
        patterns = []
        if kernel_base:
            patterns.append(f"hwmodel__{base}_ep*__{precision}__{kernel_base}.json")
        if allow_generic:
            patterns.append(f"hwmodel__{base}_ep*__{precision}.json")
        candidates: List[Tuple[int, str, Path]] = []
        for d in dirs:
            for pat in patterns:
                for p in sorted(d.glob(pat)):
                    try:
                        dobj = json.loads(p.read_text(encoding="utf-8"))
                        pref = 0 if dobj.get("default_preferred") else 1
                    except Exception:
                        pref = 2
                    candidates.append((pref, p.name, p))
            if candidates:
                candidates.sort(key=lambda t: (t[0], t[1]))
                return candidates[0][2]
    return None

def load_deploy_doc(hw_id: str, precision: str, override_dir: Optional[str] = None,
                    kernel_base: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Load a deployment hardware-parameter document (weave_costmodel_hwmodel/v1)."""
    import json
    p = _pick_doc(_doc_dirs(override_dir), hw_id, precision, kernel_base)
    return json.loads(p.read_text(encoding="utf-8")) if p is not None else None

def deploy_doc_path(hw_id: str, precision: str, override_dir: Optional[str] = None,
                    kernel_base: Optional[str] = None) -> Path:
    """Resolved path of the deploy doc (override dir first, then bundled profiles)."""
    dirs = _doc_dirs(override_dir)
    p = _pick_doc(dirs, hw_id, precision, kernel_base)
    return p if p is not None else dirs[-1] / _doc_names(hw_id, precision, kernel_base)[0]

def default_preferred(hw_id: str, precision: str, kernel_base: Optional[str] = None,
                      override_dir: Optional[str] = None) -> bool:
    """True when this shape's deploy doc claims the zero-environment default entry.

    GOAL_SCHB: a ``default_preferred`` hardware-model doc outranks both the per-model op__
    calibration and the measured mt__ raw-timing table, so the delivered default really is
    the physical cost model.  Cached: this is consulted on the plan-load path only.
    """
    key = (hw_id, precision, kernel_base, override_dir)
    hit = _DEFAULT_PREFERRED_CACHE.get(key)
    if hit is None:
        doc = load_deploy_doc(hw_id, precision, override_dir=override_dir,
                              kernel_base=kernel_base)
        hit = bool(doc and doc.get("default_preferred", False))
        _DEFAULT_PREFERRED_CACHE[key] = hit
    return hit

def distrust_evidence(doc: Dict[str, Any], dims: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the leave-one-model-out distrust record for this shape, or ``None``.

    ``distrust_shapes`` lists model shapes (E, K, H, I) whose LOO holdout evaluation measured
    the guarded hardware-model pick *slower* than compiled_default (geomean over cd > 1).  For
    those shapes the runtime keeps compiled_default with zero routing-sampling overhead
    (the bottom line: the selected configuration must not be slower than
    compiled_default).  The record is offline LOO evidence on synthetic holdout routing only:
    no per-model fitted coefficient and no acceptance traffic enters it, and the hardware
    parameters themselves stay leave-one-model-out.  An unseen shape absent from the list uses
    the normal residual guard.  Matching is on (E, K, H, I); precision / kernel_base / EP are
    already fixed by the document the record lives in.
    """
    for s in doc.get("distrust_shapes", []) or []:
        if all(int(s[k]) == int(dims[k]) for k in ("E", "K", "H", "I")):
            return s
    return None

def distrust_shapes_from_folds(folds: Sequence[Dict[str, Any]],
                               dims_of: Any) -> List[Dict[str, Any]]:
    """Build ``distrust_shapes`` from LOO folds whose holdout geomean over cd exceeds 1.

    ``dims_of(held_out_name)`` returns the model's (E, K, H, I) dict.  Pure offline metadata;
    shared by the deploy-doc and LOO-doc generators so both carry the same validated envelope.
    """
    out: List[Dict[str, Any]] = []
    for f in folds:
        hs = f.get("holdout_summary") or {}
        over_cd = hs.get("geomean_over_cd")
        if over_cd is not None and float(over_cd) > 1.0:
            d = dims_of(f["held_out"])
            out.append(dict(E=int(d["E"]), K=int(d["K"]), H=int(d["H"]), I=int(d["I"]),
                            held_out=f["held_out"], holdout_over_cd=float(over_cd)))
    out.sort(key=lambda s: (s["E"], s["K"], s["H"], s["I"]))
    return out

def variants_from_doc(doc: Dict[str, Any]) -> List[Variant]:
    return [Variant(name=v["name"], env=dict(v.get("env", {})), block_m=int(v["block_m"]),
                    block_m2=int(v.get("block_m2", v["block_m"])),
                    adaptive_plan=bool(v.get("adaptive_plan", False)))
            for v in doc.get("variants", [])]

def filter_legal_variants(variants: Sequence[Variant], dims: Dict[str, Any],
                          family: str) -> List[Variant]:
    """Keep only variants whose knobs are legal for this model shape.

    The platform deploy set is the union over models, so it contains candidates that are
    illegal for some shapes (e.g. WEAVE_REG_PULL_BYTES=4096 on a 2048-byte token row).  The
    hardware model must never select an illegal launch, so filter with the same host-side
    ``static_legal`` mirror the costmodel path relies on.
    """
    from ..mega.config import static_legal, act_row_bytes
    H = int(dims["H"]); mma = str(dims.get("mma_type", ""))
    ep = int(dims.get("ep", 0) or 0)
    rb = act_row_bytes(H, mma)
    E = int(dims.get("E", 0) or 0)
    intermediate = int(dims.get("I", 0) or 0)
    return [v for v in variants
            if static_legal(v.env, family, ep, row_bytes=rb, mma_type=mma,
                            num_experts=E, intermediate_hidden=intermediate) is None]

_DEFAULT_PREFERRED_CACHE: Dict[Tuple[Any, ...], bool] = {}
HW_COEFF_STRIDE = 24
HW_META_STRIDE = 10
HW_META_HEADER = 4
HW_META_MAGIC = 0x57455648
HW_FLAG_ADAPTIVE = 1 << 0
HW_FLAG_SPLIT = 1 << 1
HW_FLAG_HOSTBM = 1 << 2
HW_FLAG_PER_EXPERT = 1 << 3
HW_FLAG_ADDITIVE_RELOAD = 1 << 4
HW_FLAG_UNIFIED_TILE = 1 << 5
HW_FLAG_SYM_EPI_OVERLAP = 1 << 6
HW_FLAG_HOSTBM_COLD = 1 << 7
HW_COEFF_NAMES = (
    "tau", "alpha_wave", "wpass_us", "rho0", "kappa_l2_bytes", "act_per_row",
    "phi", "epi_per_row", "scat_per_row", "pull_per_row", "head_per_row",
    "t_head_fixed", "hoff", "c_cont", "tail_per_row", "tail_hot",
    "m_first_cap", "owner_comm", "dedup", "wbytes", "epr",
    "gamma_epi", "rd_econc_cap", "cold_exp_us",
)
_HW_I32_TYPECODE = "i" if array.array("i").itemsize == 4 else "l"

def _resolve_cpp_hw_selectors() -> Tuple[Any, Any]:
    try:
        from .. import _C
    except (ImportError, ValueError):
        return None, None
    if _C is None or getattr(_C, "_weave_rocm_stub", False):
        return None, None
    return (getattr(_C, "select_hwmodel_from_rows", None),
            getattr(_C, "select_hwmodel_from_vec", None))

def has_cpp_hw_selector() -> bool:
    """True when the compiled hardware-model selector is available (calibration/parity tool)."""
    return _CPP_HW_VEC is not None

_CPP_HW_ROWS, _CPP_HW_VEC = _resolve_cpp_hw_selectors()

@dataclass(frozen=True)
class HwTable:
    """Contiguous hardware-model coefficient table packed once per (hp, hw, variants, dims).

    ``params_buf`` (float64, V*16), ``meta_buf`` (int32, V*5) and ``adtab_buf`` (float64,
    per-adaptive-variant tile-height LUT) implement PEP 3118 so the C++ selector reads them
    zero-copy.  ``default_idx`` is the empty-env compiled-default variant (-1 if none, in
    which case the guard references the host heuristic's dynamic ``default_block_m``).
    """
    bms: Tuple[int, ...]
    names: Tuple[str, ...]
    params_buf: Any
    meta_buf: Any
    adtab_buf: Any
    num_variants: int
    default_idx: int
    layout: str = "fixed"
    # True packed world/epr (E // ep) from the plan dims.  Tiered5 tables use the
    # real epr for histogram validation; params_buf[20] holds another Tiered5 param.
    world: int = 0
    epr: int = 0

def _packed_world_epr(dims: Dict[str, Any]) -> Tuple[int, int]:
    try:
        E = int(dims.get("E", 0) or 0)
        world = int(dims.get("ep", 0) or 0)
    except (TypeError, ValueError):
        return 0, 0
    if E <= 0 or world <= 0 or E % world != 0:
        return max(0, world), 0
    return world, E // world

def _rows_abi_label(table: Any) -> str:
    if getattr(table, "curve_buf", None) is not None:
        return "Scheme B rows selector"
    return f"select_hw_table_rows: {getattr(table, 'layout', '') or 'fixed'}"

def _check_rows_abi(table: Any, rows: Sequence[Sequence[int]], label: str) -> int:
    """Validate the packed rows ABI (world + ``18 + n_bm`` width) before any layout runs.

    ``n_bm`` is read from the packed table, NEVER inferred from ``len(rows[0])``: deriving
    it from the input let uniformly truncated rows re-derive a smaller ``n_bm`` and shift
    every column the physical model reads, producing a plausible but wrong prediction.
    A wrong ``world`` likewise re-scaled the histogram lanes instead of failing.
    """
    if not rows:
        raise ValueError("empty feature matrix")
    packed_world = int(getattr(table, "world", 0) or 0)
    if packed_world > 0 and len(rows) != packed_world:
        raise ValueError(
            f"{label}: rows world={len(rows)} does not match the packed table "
            f"world={packed_world}")
    n_bm = int(getattr(table, "n_bm", 0) or 0) or len(table.bms)
    expected_width = 18 + n_bm
    for j, r in enumerate(rows):
        if len(r) != expected_width:
            raise ValueError(
                f"{label}: routing feature row {j} width {len(r)} != 18+n_bm "
                f"({expected_width}); the packed rows ABI is [experts, rows, k_tiles(n_bm), "
                "r_in, u_in, hot_rows, flat_rows, plan_pad, plan_tiles, tiers(5), firsts(5)]")
    return n_bm
