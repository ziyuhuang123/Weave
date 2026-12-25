"""The JIT include closure must resolve and stay parseable by IncludeParser.

``csrc/nv/jit/include_parser.hpp`` walks every ``<deep_gemm/...>`` include reachable
from the generated device code and hashes each file it opens. Two failure modes
are invisible to a GPU-free build but fatal on the first JIT compile:

* a dangling target (a header renamed or deleted upstream) -> ``Failed to open``
* an include that is not exactly ``#include <deep_gemm/...>`` (quoted, or extra
  whitespace) -> ``Non-standard include``

Snapshot upgrades and file renames are precisely what introduces both, and no
other host test walks the closure, so lock it here.

The search roots mirror the runtime exactly (``include/nv`` for ``<deep_gemm/...>``,
``include`` for the vendored ``<cute/...>`` / ``<cutlass/...>`` trees).
"""
import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
CSRC = REPO / "csrc"
INCLUDE = REPO / "weave_moe" / "include"
INCLUDE_ROOTS = (INCLUDE / "nv", INCLUDE)

# Same pattern as IncludeParser::get_includes, including its tolerance for
# `#  include` spacing that the strict form check below then rejects.
INCLUDE_RE = re.compile(r'#\s*include\s*[<"][^>"]+[>"]')
SEED_RE = re.compile(r"#\s*include\s*<(deep_gemm/[^>]+)>")
SOURCE_SUFFIXES = {".cuh", ".hpp", ".h", ".cu", ".cpp", ".inl", ".inc"}


def strict_form(match_text):
    """True when IncludeParser accepts the directive and it names a deep_gemm header."""
    return (
        match_text[:10] == "#include <"
        and match_text[-1] == ">"
        and match_text[10] != " "
        and match_text[-2] != " "
    )


class JitIncludeClosure(unittest.TestCase):
    def test_closure_resolves_and_is_parseable(self):
        seeds = set()
        for p in sorted(CSRC.rglob("*")):
            if p.is_file() and p.suffix in SOURCE_SUFFIXES:
                seeds.update(SEED_RE.findall(p.read_text(encoding="utf-8")))
        self.assertTrue(seeds, "no <deep_gemm/...> seeds found under csrc/")

        seen, missing, malformed = set(), [], []
        stack = sorted(seeds)
        while stack:
            name = stack.pop()
            if name in seen:
                continue
            seen.add(name)
            target = next((r / name for r in INCLUDE_ROOTS if (r / name).is_file()), None)
            if target is None:
                missing.append(name)
                continue
            for m in INCLUDE_RE.finditer(target.read_text(encoding="utf-8")):
                text = m.group(0)
                if not strict_form(text):
                    malformed.append(f"{name}: {text}")
                elif text[10:-1].startswith("deep_gemm"):
                    stack.append(text[10:-1])

        self.assertFalse(missing, f"dangling JIT includes: {sorted(missing)}")
        self.assertFalse(malformed, f"IncludeParser would reject: {sorted(malformed)}")
        # A closure that silently shrinks to a handful of files means the seeds or
        # the include root moved; the NV device tree is far larger than this.
        self.assertGreater(len(seen), 50, f"JIT closure unexpectedly small: {len(seen)}")


if __name__ == "__main__":
    unittest.main()
