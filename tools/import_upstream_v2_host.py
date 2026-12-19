"""Import the upstream MegaMoE *host* closure into weave as a self-contained v2 snapshot.

Companion to ``tools/import_upstream_v2.py`` (device side).  The device snapshot in
``weave_moe/include/deep_gemm/v2/`` is byte-identical to ``sgl-project/DeepGEMM``
branch ``dev`` (commit ``6b10678``), so the host heuristics / JIT codegen that drive it
have to come from the very same commit.

Why a separate ``csrc/v2/`` tree instead of editing weave's host files:
weave forked DeepGEMM before ``MmaKind`` / ``MegaMoEWeightLayout`` existed, and both
trees define ``deep_gemm::MmaKind``, ``deep_gemm::GemmType``,
``deep_gemm::layout::kLCMCandidateBlockM`` ... with *different* bodies.  Including both
in one translation unit is a redefinition error.  So the v2 host lives in
``namespace deep_gemm::v2`` and is compiled in its own TU (``csrc/v2/python_api_v2.cpp``)
that includes only the v2 device headers.  Generic infrastructure that carries no
device-header dependency (the JIT/runtime singleton, host asserts) is shared with weave
through thin forwarding headers, so there is still exactly one JIT cache and one
``set_num_sms``.

Three mechanical rewrites, nothing else:
  * ``#include <deep_gemm/...>``  -> ``#include <deep_gemm/v2/...>``
  * ``namespace deep_gemm``       -> ``namespace deep_gemm::v2`` (declarations and the
    matching closing comment only; ``using namespace deep_gemm;`` inside the JIT source
    string is left alone, because the device kernel really is in ``deep_gemm``)
  * the JIT kernel name gains a ``_v2`` suffix so cache entries cannot collide.

    python tools/import_upstream_v2_host.py --src <upstream repo root> [--dry-run]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "csrc" / "v2"
UPSTREAM_COMMIT = "6b106787ad0fb9463a1e524083ccbf65169ea929"
UPSTREAM_REF = "sgl-project/DeepGEMM dev"

# Verbatim upstream host headers, copied with the rewrites above.
VERBATIM = [
    "utils/math.hpp",
    "utils/layout.hpp",
    "runtime/locality_domain.hpp",
    "runtime/mlopart.hpp",
    "jit_kernels/heuristics/common.hpp",
    "jit_kernels/heuristics/utils.hpp",
    "jit_kernels/heuristics/runtime.hpp",
    "jit_kernels/heuristics/config.hpp",
    "jit_kernels/heuristics/sm90.hpp",
    "jit_kernels/heuristics/sm100.hpp",
    "jit_kernels/heuristics/mega_moe.hpp",
    "jit_kernels/impls/runtime_utils.hpp",
    "jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp",
]

# Weave's own copies of these carry no device-header dependency (only macro-only
# `common/exception.cuh` / `common/compile.cuh`, which are identical upstream), so the
# v2 TU shares them: one JIT runtime, one cuBLASLt handle, one `set_num_sms`.
SHARED = [
    "runtime/runtime.hpp",
    "runtime/jit.hpp",
    "utils/exception.hpp",
    "utils/compatibility.hpp",
]

BANNER_MARKER = "// Verbatim upstream host snapshot -- DO NOT EDIT THE BODY."

BANNER = """// ---------------------------------------------------------------------------
// Verbatim upstream host snapshot -- DO NOT EDIT THE BODY.
// Source: {ref}, csrc/{rel}
// Upstream commit {commit}, MIT License.
// Copied by tools/import_upstream_v2_host.py; the only changes are the include root
// (<deep_gemm/...> -> <deep_gemm/v2/...>), the enclosing namespace
// (deep_gemm -> deep_gemm::v2) and the `_v2` JIT kernel name, so this host code drives
// the verbatim v2 device snapshot instead of weave's forked headers.
// ---------------------------------------------------------------------------
"""

SHIM = """#pragma once

// Shared with weave: this header pulls in no weave device header, so the v2 translation
// unit can use the same JIT/runtime singleton as the rest of the extension.
#include "../../{rel}"
{extra}"""

# Upstream `csrc/runtime/runtime.hpp` also includes `locality_domain.hpp`; weave's fork
# dropped that edge, so restore it (plus the older-DeepJIT driver shim) for the v2 host.
SHIM_EXTRA = {
    "runtime/runtime.hpp": """
#include "driver_compat.hpp"
#include "locality_domain.hpp"
""",
}

# The API layer is sliced out of upstream `csrc/apis/mega_moe_inference.hpp` rather than
# copied whole: the rest of that file is BF16 / pre-dispatch / pybind registration, which
# weave already has its own (newer) versions of.  The slice below is byte-identical upstream.
APIS_REL = "apis/mega_moe_inference.hpp"
APIS_BEGIN = "static int get_token_alignment_for_mega_moe() {"
APIS_END = "static void bf16_mega_moe("
APIS_HEAD = """#pragma once

#include <functional>
#include <string>
#include <torch/torch.h>

// `DG_HOST_ASSERT` must exist before the v2 device headers: their host-side constructors
// use `DG_UNIFIED_ASSERT`, which expands to it outside CUDA compilation.
#include "../runtime/runtime.hpp"

#include <deep_gemm/v2/common/types.cuh>
#include <deep_gemm/v2/scheduler/mega_moe/inference.cuh>

#include "../jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp"

// SM -> locality-domain probing is hardware discovery, not kernel code: reuse weave's
// probe (it already implements upstream's even-TPC fallback and TPC balancing).
#include "../../apis/locality_domain.hpp"

namespace deep_gemm::v2::mega {

"""
APIS_TAIL = """
} // namespace deep_gemm::v2::mega
"""

NS_DECL_RE = re.compile(r"^namespace deep_gemm(?:::(\w+))?", re.M)
NS_CLOSE_RE = re.compile(r"^\}(\s*)// namespace deep_gemm(?:::(\w+))?", re.M)


def rewrite(text: str) -> str:
    text = text.replace("<deep_gemm/", "<deep_gemm/v2/")
    text = NS_DECL_RE.sub(lambda m: "namespace deep_gemm::v2" + (f"::{m.group(1)}" if m.group(1) else ""), text)
    text = NS_CLOSE_RE.sub(lambda m: "}" + m.group(1) + "// namespace deep_gemm::v2" + (f"::{m.group(2)}" if m.group(2) else ""), text)
    text = text.replace('jit->compile("sm100_fp8_fp4_mega_moe"', 'jit->compile("sm100_fp8_fp4_mega_moe_v2"')
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="upstream sgl-project/DeepGEMM checkout root")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    src = Path(args.src) / "csrc"

    total = 0
    for rel in VERBATIM:
        p = src / rel
        if not p.is_file():
            raise SystemExit(f"missing upstream file: {p}")
        n = p.read_text(encoding="utf-8").count("\n")
        total += n
        print(f"{rel:55s} {n:6d} lines")
    print(f"\n{len(VERBATIM)} verbatim files, {total} lines; {len(SHARED)} shared shims")
    # Importer-owned files carry the verbatim banner; weave's own headers do not, so
    # pruning by banner never touches the knob layer or the pybind glue.
    keep = set(VERBATIM) | {APIS_REL}
    stale = sorted(str(p.relative_to(DEST)) for p in DEST.rglob("*.hpp")
                   if str(p.relative_to(DEST)) not in keep
                   and BANNER_MARKER in p.read_text(encoding="utf-8", errors="replace")[:200])
    if stale:
        print("STALE (renamed/dropped upstream, will be removed):")
        for s in stale:
            print("  ", s)
    if args.dry_run:
        return

    for rel in VERBATIM:
        out = DEST / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        body = rewrite((src / rel).read_text(encoding="utf-8"))
        out.write_text(BANNER.format(ref=UPSTREAM_REF, rel=rel, commit=UPSTREAM_COMMIT) + body, encoding="utf-8")
    for rel in SHARED:
        out = DEST / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(SHIM.format(rel=rel, extra=SHIM_EXTRA.get(rel, "")), encoding="utf-8")

    apis = (src / APIS_REL).read_text(encoding="utf-8")
    begin = apis.index(APIS_BEGIN)
    end = apis.index(APIS_END)
    out = DEST / APIS_REL
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        BANNER.format(ref=UPSTREAM_REF, rel=APIS_REL, commit=UPSTREAM_COMMIT)
        + APIS_HEAD + apis[begin:end].rstrip() + "\n" + APIS_TAIL,
        encoding="utf-8")
    print(f"{APIS_REL:55s} {apis[begin:end].count(chr(10)):6d} lines (sliced)")
    for rel in stale:
        (DEST / rel).unlink()
    print(f"\nwrote {len(VERBATIM) + len(SHARED) + 1} files to {DEST}, removed {len(stale)} stale")


if __name__ == "__main__":
    main()
