# ==============================================================================
# GPU 硬件型号识别与模型规格表（weave_moe/mega/fingerprint.py）
# - 自动识别当前 GPU 型号/SM(CU)数/L2大小/EP规模，生成唯一 hw_id 匹配档案
# ==============================================================================
"""Hardware fingerprinting and model presets for Weave MegaMoE.

Pure Python at import time (imports ``torch`` lazily inside ``query_fingerprint``).
Device strings are canonicalized to public product/architecture names so generated
profiles and ``hw_id`` keys never leak raw engineering-sample SKU labels.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

_PUBLIC_CDNA3_RE = re.compile(r"\b(?:mi\d{3}[a-z0-9]*|cdna3|gfx94\d)\b", re.IGNORECASE)
_PUBLIC_SM103_RE = re.compile(r"\b(?:g?b300[a-z0-9]*|sm103[a-z]?|blackwell)\b", re.IGNORECASE)
_PUBLIC_SM100_RE = re.compile(r"\b(?:g?b[12]00[a-z0-9]*|sm100[a-z]?|blackwell)\b", re.IGNORECASE)
_PUBLIC_SM10X_RE = re.compile(r"\b(?:g?b\d{3}[a-z0-9]*|sm10\d[a-z]?|blackwell)\b", re.IGNORECASE)
_PUBLIC_SM90_RE = re.compile(r"\b(?:g?h(?:20|100|200|800)[a-z0-9]*|sm90[a-z]?|hopper)\b", re.IGNORECASE)
# Public marketing names for families outside SM90 / SM10x (Ampere, Ada, consumer
# Blackwell, ...). Anything that does not match is treated as an engineering-sample
# SKU and replaced, so a raw driver string can never reach a generated hw_id.
_PUBLIC_NVIDIA_PRODUCT_RE = re.compile(
    r"\b(?:geforce|rtx|quadro|tesla|titan|grace|gh200|gb200|a(?:100|800|30|40|10|16|2)"
    r"|l(?:40s|40|4)|v100|t4|p(?:100|40|4))\b", re.IGNORECASE)


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return s or "gpu"


def normalize_gcn_arch(gcn_arch: str) -> str:
    """Keep only genuine AMD GCN arch tags (e.g. 'gfx942'); drop non-GCN strings."""
    s = str(gcn_arch or "").strip().split(":")[0].strip()
    return s if s.lower().startswith("gfx") else ""


def normalize_device_name(device_name: str, cc_major: int, cc_minor: int,
                          num_sms: int = 0, gcn_arch: str = "") -> str:
    """Canonicalize raw driver device strings to public GPU product/architecture names."""
    gcn = normalize_gcn_arch(gcn_arch)
    raw = " ".join(str(device_name or "").strip().split())
    if gcn.lower().startswith("gfx94"):
        if _PUBLIC_CDNA3_RE.search(raw):
            return raw
        if int(num_sms) == 80:
            return "AMD Instinct MI308X"
        if int(num_sms) == 304:
            return "AMD Instinct MI300X"
        return f"AMD {gcn.upper()}"
    if not gcn and int(cc_major) == 10:
        if int(cc_minor) == 3:
            return raw if _PUBLIC_SM103_RE.search(raw) else "NVIDIA B300"
        if int(cc_minor) == 0:
            return raw if _PUBLIC_SM100_RE.search(raw) else "NVIDIA B200"
        return raw if _PUBLIC_SM10X_RE.search(raw) else f"NVIDIA SM10{int(cc_minor)}"
    if not gcn and int(cc_major) == 9:
        if _PUBLIC_SM90_RE.search(raw):
            return raw
        return "NVIDIA H20" if int(num_sms) == 78 else "NVIDIA SM90"
    if gcn:
        return f"AMD {gcn.upper()}"
    if _PUBLIC_NVIDIA_PRODUCT_RE.search(raw):
        return raw
    if int(cc_major) > 0:
        return f"NVIDIA SM{int(cc_major)}{int(cc_minor)}"
    return "GPU"


def arch_family(cc_major: int, gcn_arch: str = "") -> Optional[str]:
    """MegaMoE kernel family of a compute capability / GCN arch (None = unsupported)."""
    if gcn_arch and str(gcn_arch).lower().startswith("gfx94"):
        return "cdna3"
    if int(cc_major) == 10:
        return "blackwell"
    if int(cc_major) == 9:
        return "hopper"
    return None


def default_mma_type(family: Optional[str]) -> str:
    return "fp8xfp8" if family in ("hopper", "cdna3") else "fp8xfp4"


def default_kernel_base(family: Optional[str], mma_type: str) -> str:
    """Match the base carried by a freshly allocated buffer for offline previews."""
    return "v2" if family == "blackwell" and mma_type == "fp8xfp4" else "v1"


@dataclass(frozen=True)
class HardwareFingerprint:
    cc_major: int
    cc_minor: int
    device_name: str
    num_sms: int
    smem_per_sm: int
    l2_bytes: int
    ep: int
    gcn_arch: str = ""

    def __post_init__(self) -> None:
        gcn = normalize_gcn_arch(self.gcn_arch)
        name = normalize_device_name(self.device_name, self.cc_major, self.cc_minor, self.num_sms, gcn)
        object.__setattr__(self, "gcn_arch", gcn)
        object.__setattr__(self, "device_name", name)

    @property
    def hw_id(self) -> str:
        if self.gcn_arch:
            return f"{slug(self.gcn_arch)}_{slug(self.device_name)}_{self.num_sms}cu_ep{self.ep}"
        return f"sm{self.cc_major}{self.cc_minor}_{slug(self.device_name)}_{self.num_sms}sm_ep{self.ep}"

    @property
    def family(self) -> Optional[str]:
        return arch_family(self.cc_major, self.gcn_arch)

    @property
    def sm_align(self) -> int:
        if self.family == "cdna3":
            return 4
        return 2 if self.cc_major == 10 else 1

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if not self.gcn_arch:
            d.pop("gcn_arch", None)
        d["hw_id"] = self.hw_id
        d["family"] = self.family
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "HardwareFingerprint":
        return HardwareFingerprint(
            int(d["cc_major"]), int(d["cc_minor"]), str(d["device_name"]),
            int(d["num_sms"]), int(d.get("smem_per_sm", 0)),
            int(d.get("l2_bytes", 0)), int(d["ep"]),
            str(d.get("gcn_arch", "")),
        )


def query_fingerprint(ep: int, device: Optional[int] = None) -> HardwareFingerprint:
    import torch
    dev = torch.cuda.current_device() if device is None else device
    p = torch.cuda.get_device_properties(dev)
    smem = int(getattr(p, "shared_memory_per_multiprocessor", 0) or
               getattr(p, "max_shared_memory_per_multiprocessor", 0) or 0)
    l2 = int(getattr(p, "L2_cache_size", 0) or getattr(p, "l2_cache_size", 0) or 0)
    gcn = normalize_gcn_arch(str(getattr(p, "gcnArchName", "") or ""))
    major, minor, nsm = int(p.major), int(p.minor), int(p.multi_processor_count)
    name = normalize_device_name(str(p.name), major, minor, nsm, gcn)
    return HardwareFingerprint(major, minor, name, nsm, smem, l2, int(ep), gcn)


def model_key(num_experts: int, num_topk: int, hidden: int, intermediate_hidden: int,
              num_shared_experts: int, mma_type: str) -> str:
    return (f"E{int(num_experts)}_K{int(num_topk)}_H{int(hidden)}_I{int(intermediate_hidden)}"
            f"_S{int(num_shared_experts)}_{mma_type}")


def align_down(x: int, a: int) -> int:
    return max(a, (int(x) // a) * a)


def sm_fraction(frac: float, hw: HardwareFingerprint) -> int:
    """Alias of :func:`config.sm_fraction`, the one implementation calibration uses.

    This used to round-then-align-down while ``config`` aligns the quotient, so the two
    disagreed on 1896 of 8844 sampled (num_sms, sm_align, frac) combinations -- including
    frac=0.8 at 148 SM / align 4 (120 vs 116), a fraction ``costmodel_calibrate`` actually
    requests. Only ``config``'s version ever reached a kernel.
    """
    from .config import sm_fraction as _sm_fraction
    return _sm_fraction(frac, hw)


PAPER_MODELS: Tuple[str, ...] = (
    "qwen3.8-2.4t",
    "qwen3.5-35b",
    "qwen3.5-122b",
    "qwen3.5-397b",
    "minimax-m3",
    "dskv4-flash",
)

OSS_MODELS: Tuple[str, ...] = (
    "qwen3-235b",
    "qwen3-30b-a3b",
    "qwen2-57b",
    "deepseek-v3",
    "glm-4.5",
    "minimax-m2",
)

ALL_CALIBRATION_MODELS: Tuple[str, ...] = PAPER_MODELS + OSS_MODELS

MODEL_PRESETS: Dict[str, Tuple[int, int, int, int]] = {
    # Paper 6 canonical shapes (E, K, H, I) covering bound_utilization_90cells_3hw.json
    "qwen3.8-2.4t": (512, 10, 8192, 2048),
    "qwen3.5-35b": (256, 8, 2048, 512),
    "qwen3.5-122b": (256, 8, 3072, 1024),
    "qwen3.5-397b": (512, 10, 4096, 1024),
    "minimax-m3": (128, 4, 6144, 3072),
    "dskv4-flash": (256, 6, 4096, 2048),
    # Real OSS 6 canonical shapes (E, K, H, I)
    "qwen3-235b": (128, 8, 4096, 1536),
    "qwen3-30b-a3b": (128, 8, 2048, 768),
    "qwen2-57b": (64, 8, 3584, 2560),
    "deepseek-v3": (256, 8, 7168, 2048),
    "glm-4.5": (160, 8, 5120, 1536),
    "minimax-m2": (256, 8, 3072, 1536),
    # Documented aliases (paper + OSS)
    "qwen3.8-max": (512, 10, 8192, 2048),
    "qwen38max": (512, 10, 8192, 2048),
    # The shared judge's model names, so `weave-moe explain --model kimik3` matches its cells.
    "qwen38": (512, 10, 8192, 2048),
    "kimik3": (896, 16, 7168, 3072),
    "kimi-k3": (896, 16, 7168, 3072),
    "qwen3.5-35b-a3b": (256, 8, 2048, 512),
    "qwen3.5-122b-a10b": (256, 8, 3072, 1024),
    "qwen3.5-397b-a17b": (512, 10, 4096, 1024),
    "qwen36-35b": (256, 8, 2048, 512),
    "minimax_m3": (128, 4, 6144, 3072),
    "deepseek-v4-flash": (256, 6, 4096, 2048),
    "dskv4_flash": (256, 6, 4096, 2048),
    "qwen3-235b-a22b": (128, 8, 4096, 1536),
    "qwen3_235b": (128, 8, 4096, 1536),
    "qwen3-30b": (128, 8, 2048, 768),
    "qwen3_30b_a3b": (128, 8, 2048, 768),
    "qwen2-57b-a14b": (64, 8, 3584, 2560),
    "qwen2_57b": (64, 8, 3584, 2560),
    "deepseek-v3-671b": (256, 8, 7168, 2048),
    "deepseek_v3": (256, 8, 7168, 2048),
    "dsv3": (256, 8, 7168, 2048),
    "glm4.5": (160, 8, 5120, 1536),
    "glm-4.5-355b": (160, 8, 5120, 1536),
    "glm_4_5": (160, 8, 5120, 1536),
    "minimax_m2": (256, 8, 3072, 1536),
    "minimax-m2-230b": (256, 8, 3072, 1536),
}

_SHAPE_TUPLE_RE = re.compile(r"^e(\d+)[_-]k(\d+)[_-]h(\d+)[_-]i(\d+)$", re.IGNORECASE)


def model_catalog() -> Dict[str, Dict[str, Any]]:
    """Canonical 12-model calibration catalog (6 paper + 6 OSS) with dims and group tag."""
    paper_set = set(PAPER_MODELS)
    out: Dict[str, Dict[str, Any]] = {}
    for name in ALL_CALIBRATION_MODELS:
        e, k, h, i = MODEL_PRESETS[name]
        out[name] = {
            "group": "paper" if name in paper_set else "oss",
            "E": e, "K": k, "H": h, "I": i,
        }
    return out


def resolve_model_preset(name: str) -> Tuple[int, int, int, int]:
    """Case- and separator-insensitive lookup in MODEL_PRESETS or ``E.._K.._H.._I..`` tuple."""
    raw = str(name).strip().lower()
    if raw in MODEL_PRESETS:
        return MODEL_PRESETS[raw]
    norm = raw.replace("_", "-").replace(" ", "-")
    if norm in MODEL_PRESETS:
        return MODEL_PRESETS[norm]
    m = _SHAPE_TUPLE_RE.match(raw)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    raise KeyError(f"unknown model preset {name!r}; expected one of {sorted(MODEL_PRESETS)}")
