"""The v2 store-tile translation must reproduce upstream for every mma spelling.

``weave_v2_store_block_m`` re-derives the store heights the verbatim upstream snapshot
computes in ``get_mega_moe_config``, so that weave's ``WEAVE_V2_BLOCK_M`` override can walk
tiles upstream never selects.  With every knob unset the translation has to be a no-op:
the snapshot is supposed to stay cycle-faithful to upstream.

Upstream branches on ``mma_kind == MmaKind::MXFP8FP4``, and ``parse_mma_kind`` maps BOTH
``fp8xfp4`` and ``fp8xfp8`` to that kind.  Matching only the first spelling sent ``fp8xfp8``
down the 40/40 arm at BLOCK_M=240 instead of upstream's 24/8.  Nothing covered this on the
host: ``test_v2_host_heuristic_parity`` needs a built ``_C.v2`` plus an importable upstream
(and does not walk ``fp8xfp8``), and ``test_weave_knobs_surface`` covers the v1 resolver.

This contract reads the two C++ sources directly, so it runs with no GPU, no compiler and
no built extension.

Run: pytest tests/test_v2_store_tile_parity.py
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KNOBS = REPO / "csrc/v2/apis/weave_v2_knobs.hpp"
HEUR = REPO / "csrc/v2/jit_kernels/heuristics/mega_moe.hpp"

# layout::kCandidateBlockM, the tiles the v2 device snapshot accepts.
CANDIDATES = (8, 16, 32, 64, 96, 128, 192, 240)
SPELLINGS = ("bf16xbf16", "fp8xfp4", "fp8xfp8", "mxf4xmxf4", "nvfp4xnvfp4")


def _body(text: str, signature: str) -> str:
    i = text.index(signature)
    return text[i:text.index("\n}", i)]


def _mxfp8fp4_spellings() -> set[str]:
    """The mma_type strings parse_mma_kind maps to MmaKind::MXFP8FP4.

    The guard and the return sit on separate lines, so read the condition that precedes
    the return rather than the return line itself.
    """
    body = _body(HEUR.read_text(encoding="utf-8"), "static MmaKind parse_mma_kind(")
    out: set[str] = set()
    for m in re.finditer(r"return MmaKind::MXFP8FP4;", body):
        head = body[:m.start()]
        guard = head[head.rindex("if ("):]
        out |= set(re.findall(r'mma_type_str\s*==\s*"([^"]+)"', guard))
    return out


def _translation():
    """(predicate variable, spellings it accepts, l1 expression, l2 expression)."""
    body = _body(KNOBS.read_text(encoding="utf-8"),
                 "static std::pair<int, int> weave_v2_store_block_m(")
    m = re.search(r"const bool (\w+)\s*=\s*([^;]+);", body)
    if m is None:
        raise AssertionError("no predicate variable in weave_v2_store_block_m")
    var, expr = m.group(1), m.group(2)
    spellings = set(re.findall(r'mma_type\s*==\s*"([^"]+)"', expr))
    l1 = re.search(r"const int upstream_l1\s*=\s*(.*?);", body, re.S).group(1)
    l2 = re.search(r"const int upstream_l2\s*=\s*(.*?);", body, re.S).group(1)
    return var, spellings, l1, l2


def _upstream_exprs() -> tuple[str, str]:
    text = HEUR.read_text(encoding="utf-8")
    l1 = re.search(r"int store_block_m_l1\s*=\s*(.*?);", text, re.S).group(1)
    l2 = re.search(r"int store_block_m_l2\s*=\s*(.*?);", text, re.S).group(1)
    return l1, l2


def _canonical(expr: str, var: str) -> str:
    """Collapse whitespace and name both sides' predicates/variables identically."""
    expr = re.sub(r"\s+", " ", expr).strip()
    expr = expr.replace("mma_kind == MmaKind::MXFP8FP4", "FLAG")
    expr = re.sub(rf"\b{var}\b", "FLAG", expr)
    expr = re.sub(r"\b(?:upstream_l1|store_block_m_l1)\b", "L1", expr)
    return expr.replace("(", "").replace(")", "")


def _split_top(expr: str, ch: str) -> int:
    depth = 0
    for i, c in enumerate(expr):
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == ch and depth == 0:
            return i
    return -1


def _to_python(expr: str) -> str:
    """Translate a right-associative C ternary chain into a Python conditional."""
    expr = expr.strip()
    while expr.startswith("(") and _split_top(expr[1:-1], ")") == -1 and expr.endswith(")"):
        inner = expr[1:-1]
        if _split_top(inner, "(") == -1 or _balanced(inner):
            expr = inner.strip()
        else:
            break
    q = _split_top(expr, "?")
    if q < 0:
        return expr
    cond, rest = expr[:q].strip(), expr[q + 1:]
    c = _split_top(rest, ":")
    if c < 0:
        raise AssertionError(f"unbalanced ternary: {expr}")
    yes, no = rest[:c].strip(), rest[c + 1:].strip()
    return f"({_to_python(yes)} if ({cond}) else {_to_python(no)})"


def _balanced(expr: str) -> bool:
    depth = 0
    for c in expr:
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _tiles(l1: str, l2: str, var: str, block_m: int, flag: bool) -> tuple[int, int]:
    ns = {"BM": block_m, "FLAG": flag}
    py1 = _to_python(re.sub(r"\bblock_m\b", "BM", _canonical(l1, var)))
    v1 = int(eval(py1, ns))  # noqa: S307 - fixed C arithmetic from the repo's own headers
    ns["L1"] = v1
    py2 = _to_python(re.sub(r"\bblock_m\b", "BM", _canonical(l2, var)))
    return v1, int(eval(py2, ns))  # noqa: S307


def _legal_store_block_m(upstream: int, wg_block_m: int) -> int:
    """Python model of weave_v2_legal_store_block_m, same file."""
    if upstream % 8 == 0 and wg_block_m % upstream == 0:
        return upstream
    for s in range(wg_block_m, 7, -8):
        if wg_block_m % s == 0:
            return s
    return 0


class V2StoreTileParity(unittest.TestCase):
    def test_predicate_covers_every_spelling_upstream_maps_to_mxfp8fp4(self):
        want = _mxfp8fp4_spellings()
        self.assertTrue(want, "parse_mma_kind no longer maps anything to MXFP8FP4")
        var, got, _l1, _l2 = _translation()
        self.assertEqual(got, want,
                         f"weave's `{var}` accepts {sorted(got)} but upstream's MXFP8FP4 "
                         f"covers {sorted(want)}; the missing spellings get the wrong store arm")

    def test_ternary_chains_match_upstream_textually(self):
        var, _got, l1, l2 = _translation()
        u1, u2 = _upstream_exprs()
        self.assertEqual(_canonical(l1, var), _canonical(u1, var), "L1 store-height ladder diverges")
        self.assertEqual(_canonical(l2, var), _canonical(u2, var), "L2 store-height rule diverges")

    def test_every_candidate_and_spelling_reproduces_upstream(self):
        var, spellings, l1, l2 = _translation()
        u1, u2 = _upstream_exprs()
        mxf = _mxfp8fp4_spellings()
        checked, divergent = 0, []
        for block_m in CANDIDATES:
            for mma in SPELLINGS:
                wg = block_m // 2
                uw1, uw2 = _tiles(u1, u2, var, block_m, mma in mxf)
                gw1, gw2 = _tiles(l1, l2, var, block_m, mma in spellings)
                want = (_legal_store_block_m(uw1, wg), _legal_store_block_m(uw2, wg))
                got = (_legal_store_block_m(gw1, wg), _legal_store_block_m(gw2, wg))
                checked += 1
                if got != want:
                    divergent.append((block_m, mma, got, want))
        self.assertEqual(checked, len(CANDIDATES) * len(SPELLINGS))
        self.assertFalse(divergent, f"store tiles diverge from upstream: {divergent}")

    def test_nvfp4_cap_runs_before_the_tile_override(self):
        # WEAVE_V2_BLOCK_M's docstring warns that forcing 240 on fp4xfp4 discards upstream's
        # measured 192-row cap.  That is only true while the cap precedes the DG_MEGA_MOE_TILES
        # hook; if the order ever flips, the warning becomes false and the knob stops overriding.
        text = HEUR.read_text(encoding="utf-8")
        cap = text.index("block_m = std::min(block_m, 192);")
        hook = text.index('get_env<std::string>("DG_MEGA_MOE_TILES")')
        self.assertLess(cap, hook, "the NVFP4 192-row cap must run before the tile override")
        self.assertIn("mma_kind == MmaKind::NVFP4", text[cap - 200:cap])

    def test_fp8xfp8_at_240_is_the_asymmetric_arm(self):
        # The concrete regression: 24/8, not 40/40.  Pin the numbers so a future ladder
        # change cannot quietly move both spellings back to the symmetric arm.
        var, spellings, l1, l2 = _translation()
        self.assertIn("fp8xfp8", spellings)
        for mma in ("fp8xfp4", "fp8xfp8"):
            raw1, raw2 = _tiles(l1, l2, var, 240, mma in spellings)
            self.assertEqual((raw1, raw2), (24, 8), mma)
            self.assertEqual((_legal_store_block_m(raw1, 120), _legal_store_block_m(raw2, 120)),
                             (24, 8), mma)
        self.assertEqual(_tiles(l1, l2, var, 240, False)[0], 40)


if __name__ == "__main__":
    unittest.main()
