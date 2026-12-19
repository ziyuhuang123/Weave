"""Import the upstream NVFP4-capable MegaMoE kernel into weave as a self-contained v2 snapshot.

Source: ``sgl-project/DeepGEMM`` branch ``dev`` (commit ``6b10678``), whose unified
``impls/sm100_fp8_fp4_mega_moe_inference.cuh`` handles fp8xfp4 / mxf4xmxf4 / nvfp4xnvfp4.
Weave's own unified kernel has no NVFP4 mode at all, and weave's dedicated
``sm100_fp4_fp4_mega_moe.cuh`` is a different architecture, so the v2 base for
fp4xfp4 has to come from upstream.

Only the transitive include closure of that kernel is copied (the full upstream
include tree is ~450k lines).  Includes are rewritten to the snapshot root so the
v2 kernel compiles against verbatim upstream infrastructure and never against
weave's modified headers.  Nothing else is edited: the body stays byte-identical.

Upstream renamed the kernel between ``release/v0.2.9`` and ``dev`` (``*_mega_moe.cuh``
-> ``*_mega_moe_inference.cuh``), so files left over from an older closure are pruned.

    python tools/import_upstream_v2.py --src <upstream include/deep_gemm> [--dry-run]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "6b106787ad0fb9463a1e524083ccbf65169ea929"
UPSTREAM_REF = "sgl-project/DeepGEMM dev"
PROFILES = {
    "nvfp4": {
        "dest": REPO / "weave_moe" / "include" / "deep_gemm" / "v2",
        "inc_prefix": "deep_gemm/v2/",
        "roots": ["impls/sm100_fp8_fp4_mega_moe_inference.cuh"],
        "banner": """// ---------------------------------------------------------------------------
// Verbatim upstream snapshot -- DO NOT EDIT THE BODY.
// Source: {ref}, include/deep_gemm/{rel}
// Upstream commit {commit}, MIT License.
// Copied by tools/import_upstream_v2.py; the only change is the include root
// (<deep_gemm/...> -> <deep_gemm/v2/...>) so this kernel compiles against its own
// verbatim infrastructure instead of weave's modified headers.
// ---------------------------------------------------------------------------
""",
    },
    "fp8": {
        "dest": REPO / "weave_moe" / "include" / "deep_gemm" / "v2_inference",
        "inc_prefix": "deep_gemm/v2_inference/",
        "roots": ["impls/sm100_fp8_fp4_mega_moe_inference.cuh"],
        "banner": """// ---------------------------------------------------------------------------
// Verbatim upstream snapshot -- DO NOT EDIT THE BODY.
// Source: deepseek-ai/DeepGEMM commit 09e7d8e (Public release 26/11/26, #525),
//         deep_gemm/include/deep_gemm/{rel}, MIT License.
// Copied by tools/import_upstream_v2.py --profile fp8; the only change is the
// include root (<deep_gemm/...> -> <deep_gemm/v2_inference/...>) so this kernel
// compiles against verbatim upstream 09e7d8e infrastructure without colliding
// with weave v1 or sgl_deep_gemm v2 headers.
// ---------------------------------------------------------------------------
""",
    },
}
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"](deep_gemm/[^>"]+)[>"]', re.M)


def closure(src: Path, roots):
    seen, order, missing = set(), [], []
    stack = list(roots)
    while stack:
        rel = stack.pop()
        if rel in seen:
            continue
        seen.add(rel)
        p = src / rel
        if not p.is_file():
            missing.append(rel)
            continue
        order.append(rel)
        for m in INCLUDE_RE.finditer(p.read_text(encoding="utf-8", errors="replace")):
            stack.append(m.group(1)[len("deep_gemm/"):])
    return sorted(order), sorted(missing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="upstream include/deep_gemm directory")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="nvfp4")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    prof = PROFILES[args.profile]
    dest = prof["dest"]
    inc_prefix = prof["inc_prefix"]
    banner = prof["banner"]
    src = Path(args.src)
    files, missing = closure(src, prof["roots"])
    total = 0
    for rel in files:
        text = (src / rel).read_text(encoding="utf-8")
        total += text.count("\n")
        print(f"{rel:60s} {text.count(chr(10)):6d} lines")
    print(f"\n{len(files)} files, {total} lines")
    if missing:
        print("MISSING (not in upstream tree):")
        for m in missing:
            print("  ", m)
    stale = sorted(str(p.relative_to(dest)) for p in dest.rglob("*.cuh")
                   if str(p.relative_to(dest)) not in set(files))
    if stale:
        print("STALE (dropped from the closure, will be removed):")
        for s in stale:
            print("  ", s)
    if args.dry_run:
        return
    for rel in files:
        text = (src / rel).read_text(encoding="utf-8")
        text = text.replace("<deep_gemm/", f"<{inc_prefix}").replace('"deep_gemm/', f'"{inc_prefix}')
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(banner.format(ref=UPSTREAM_REF, rel=rel, commit=UPSTREAM_COMMIT) + text,
                       encoding="utf-8", newline="\n")
    for rel in stale:
        (dest / rel).unlink()
    print(f"\nwrote {len(files)} files to {dest}, removed {len(stale)} stale")


if __name__ == "__main__":
    main()
