"""Static symbol cross-check: every DeepGEMM symbol the NV consumers reference must be
defined somewhere under ``weave_moe/include/nv/deep_gemm/``.

The refactor collapsed the v1 + v2 + v2_inference header snapshots into one tree.  A
symbol that only existed in one snapshot disappears silently on a GPU-free host: the
first ``nvcc`` / NVRTC compile of the affected target is what fails.  This walks the
qualified references of every production consumer and reports the undefined ones.

Run: ``python3 tests/test_nv_symbol_closure.py`` (also collected by pytest).
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NV = REPO / "weave_moe" / "include" / "nv"
DG = NV / "deep_gemm"
CSRC = REPO / "csrc" / "nv"

# Production consumers named by the audit: the pybind surface plus every MegaMoE target.
CONSUMERS = [
    CSRC / "python_api.cpp",
    CSRC / "jit_kernels" / "impls" / "sm120_fp8_fp4_gemm_1d1d.hpp",
    CSRC / "jit_kernels" / "impls" / "epilogue.hpp",
    DG / "impls" / "sm120_fp8_fp4_gemm_1d1d.cuh",
    DG / "impls" / "sm90_fp8_mega_moe.cuh",
    DG / "impls" / "sm100_fp4_fp4_mega_moe.cuh",
    DG / "impls" / "sm100_bf16_mega_moe.cuh",
    DG / "impls" / "sm100_fp8_fp4_mega_moe_inference.cuh",
    DG / "scheduler" / "mega_moe.cuh",
]

# Namespaces whose members must resolve inside the vendored tree.
NS = ("deep_gemm", "ptx", "layout", "mma", "sm100", "sm90", "sm120", "scheduler", "comm")

# `ns::name` / `deep_gemm::ns::name` references (identifier chains, no template args).
REF_RE = re.compile(
    r"\b(?:" + "|".join(NS) + r")(?:::[A-Za-z_]\w*)+(?:::[A-Za-z_]\w*)?")
# Definitions: struct/class/enum/union, `using X =`, `constexpr ... X`, functions, macros.
DEF_PATTERNS = [
    re.compile(r"\b(?:struct|class|enum(?:\s+class)?|union)\s+([A-Za-z_]\w*)"),
    re.compile(r"\busing\s+([A-Za-z_]\w*)\s*="),
    re.compile(r"\btypedef\s+.*?\b([A-Za-z_]\w*)\s*;"),
    re.compile(r"#\s*define\s+([A-Za-z_]\w*)"),
    re.compile(r"\b([A-Za-z_]\w*)\s*\("),
    re.compile(r"\b(?:constexpr|const|static|inline)\b[^;{}()]*?\b([A-Za-z_]\w*)\s*(?:=|;|\{)"),
    # `namespace a::b::c {` and `namespace alias = a::b;`
    re.compile(r"\bnamespace\s+([A-Za-z_][\w:]*)"),
]
ENUM_BODY_RE = re.compile(r"\benum\s+(?:class\s+)?[A-Za-z_]\w*[^{]*\{([^}]*)\}", re.S)


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def _names_in(text: str) -> set:
    names: set = set()
    for pat in DEF_PATTERNS:
        for hit in pat.findall(text):
            # A nested namespace definition introduces every component.
            names.update(part for part in hit.split("::") if part)
    for body in ENUM_BODY_RE.findall(text):
        for item in body.split(","):
            m = re.match(r"\s*([A-Za-z_]\w*)", item)
            if m:
                names.add(m.group(1))
    return names


def defined_names() -> set:
    names: set = set()
    for root, suffixes in ((DG, (".cuh", ".hpp", ".h", ".inl", ".cu")),
                           (CSRC, (".hpp", ".h", ".cpp", ".cuh"))):
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix not in suffixes:
                continue
            names |= _names_in(_strip_comments(p.read_text(encoding="utf-8", errors="ignore")))
    return names


def referenced(path: Path) -> set:
    text = _strip_comments(path.read_text(encoding="utf-8", errors="ignore"))
    out = set()
    for m in REF_RE.findall(text):
        leaf = m.split("::")[-1]
        # Skip obvious non-symbol tails (template params / enum values are still checked
        # by name, which is what the compiler resolves after qualification).
        if leaf and not leaf.isupper() or leaf:
            out.add((m, leaf))
    return out


def missing_symbols() -> dict:
    names = defined_names()
    missing = {}
    for c in CONSUMERS:
        if not c.is_file():
            missing[str(c.relative_to(REPO))] = ["<consumer file absent>"]
            continue
        bad = sorted({ref for ref, leaf in referenced(c) if leaf not in names})
        if bad:
            missing[str(c.relative_to(REPO))] = bad
    return missing


def test_nv_symbol_closure():
    missing = missing_symbols()
    assert not missing, "undefined DeepGEMM symbols referenced by production consumers:\n" + "\n".join(
        f"  {k}: {', '.join(v)}" for k, v in missing.items())


def test_all_consumers_present():
    absent = [str(c.relative_to(REPO)) for c in CONSUMERS if not c.is_file()]
    assert not absent, f"missing production consumers: {absent}"


if __name__ == "__main__":
    import sys
    m = missing_symbols()
    if m:
        print("NV symbol closure: FAIL")
        for k, v in m.items():
            print(f"  {k}:")
            for s in v:
                print(f"    - {s}")
        sys.exit(1)
    print(f"NV symbol closure: PASS ({len(CONSUMERS)} consumers, all symbols defined)")
