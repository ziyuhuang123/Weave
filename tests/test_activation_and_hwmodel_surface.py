"""Activation normalization at the default entry, and the hardware model's documented surface.

Three review items on already-shipped code, none of which may change behaviour:

* ``weave_mega_moe`` normalized ``activation`` with a nested conditional whose first branch
  (``activation in ("swiglu", "silu")``) overlapped the second one's ``"silu"`` case. It is now
  normalize-then-map. The equivalence is proved here against the pre-cleanup expression over a
  generated corpus, by executing the assignment block read out of the shipped source with
  ``ast`` -- no torch, no buffer, no compiled extension needed.
* ``hwmodel``'s module docstring did not say which functions are the runtime hot path and which
  are public calibration/parity tools, so three test-only callers looked like dead code.
* The hardware-model cost formula carries a ``0.0 * dup_in`` term. It is a deliberate parity
  placeholder (the op-calibration formula has a real fitted ``dup`` coefficient, the hardware
  model has none), and deleting it on one side only would break the bitwise C++/Python parity
  contract. Both sides now say so.

Pure CPU.
"""
from __future__ import annotations

import ast
import functools
import itertools
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _src(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _reference_activation(activation: object) -> str:
    """The pre-cleanup expression, kept verbatim as the equivalence oracle."""
    return "swiglu" if activation in ("swiglu", "silu") else (
        "swiglu" if str(activation).strip().lower() == "silu" else str(activation).strip().lower()
    )


@functools.lru_cache(maxsize=1)
def _activation_block() -> ast.AST:
    """The ``act = ...`` statements at the top of ``weave_mega_moe``, read from the source."""
    tree = ast.parse(_src("weave_moe/ops.py"))
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "weave_mega_moe")
    stmts: list[ast.stmt] = []
    started = False
    for st in fn.body:
        targets = [t.id for t in getattr(st, "targets", []) if isinstance(t, ast.Name)]
        if not started:
            if "act" in targets:
                started = True
            else:
                continue
        if isinstance(st, ast.Assign) and "act" in targets:
            stmts.append(st)
            continue
        if isinstance(st, ast.If) and any(
                isinstance(s, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "act" for t in s.targets)
                for s in st.body):
            stmts.append(st)
            continue
        break
    assert stmts, "no activation normalization block found in weave_mega_moe"
    return ast.fix_missing_locations(ast.Module(body=stmts, type_ignores=[]))


@functools.lru_cache(maxsize=1)
def _activation_code():
    return compile(_activation_block(), "<activation-block>", "exec")


def _shipped_activation(activation: object) -> str:
    ns: dict = {"activation": activation}
    exec(_activation_code(), ns)
    return ns["act"]


def _corpus() -> list[object]:
    names = ["swiglu", "silu", "gelu", "relu", "relu2", "powlu_3p5", "situ", "", "swiglu ",
             "SiLu", "SWIGLU", "gelu_tanh", "none"]
    out: list[object] = []
    for base, case, pre, post in itertools.product(
            names, (str.lower, str.upper, str.title, str.swapcase),
            ("", " ", "\t", "\n", "  "), ("", " ", "\t", "\n", "  ")):
        out.append(pre + case(base) + post)
    out += [None, 0, 1, 3.5, True, b"swiglu", b"silu", ("swiglu",), ["silu"], {"a": 1},
            float("nan"), float("inf")]
    return out


def test_activation_normalization_is_unchanged_by_the_cleanup() -> None:
    block = _activation_block()
    bad = []
    corpus = _corpus()
    for value in corpus:
        want = _reference_activation(value)
        got = _shipped_activation(value)
        if got != want:
            bad.append((repr(value), want, got))
    assert len(corpus) >= 1000, f"corpus silently shrank: {len(corpus)}"
    assert not bad, f"activation normalization changed on {len(bad)} inputs: {bad[:8]}"
    assert block is not None


def test_activation_normalization_is_normalize_then_map() -> None:
    """The redundant nested conditional is gone: one normalize, one membership map."""
    tree = ast.parse(_src("weave_moe/ops.py"))
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "weave_mega_moe")
    block = _activation_block()
    lines = _src("weave_moe/ops.py").splitlines()
    seg = "\n".join(lines[block.body[0].lineno - 1:block.body[-1].end_lineno])
    assert "act = " in seg
    assert "if activation in (" not in seg, "the overlapping first branch is back"
    assert seg.count("str(activation)") == 1, "activation is stringified more than once"
    assert fn is not None


def test_hwmodel_docstring_separates_hot_path_from_calibration_tools() -> None:
    tree = ast.parse(_src("weave_moe/mega/hwmodel.py"))
    doc = ast.get_docstring(tree) or ""
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    hot = ("select_hw_table_vec", "pack_hw_table", "filter_legal_variants", "deploy_doc_path")
    tools = ("fit_hwparams", "select_hw_table_rows", "has_cpp_hw_selector")
    for group in (hot, tools):
        for n in group:
            assert n in names, f"{n} no longer exists; update the API-surface note"
            assert n in doc, f"module docstring does not mention {n}"
    assert "hot path" in doc and "calibration" in doc
    # The three tools must carry their own docstrings, not just the module note.
    for n in tools:
        fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == n)
        assert ast.get_docstring(fn), f"{n} has no docstring"


def test_hwmodel_parity_placeholder_is_documented_on_both_sides() -> None:
    py = _src("weave_moe/mega/hwmodel.py")
    cpp = _src("csrc/apis/routing_features.hpp")
    assert "comm = gam * d_rows + psi * d_uin + 0.0 * dup_in" in py
    assert "const double comm = gam * d_rows + psi * d_uin + 0.0 * dup_in;" in cpp
    anchors = ((py, "hwmodel.py", "comm = gam * d_rows + psi * d_uin + 0.0 * dup_in"),
               (cpp, "routing_features.hpp",
                "const double comm = gam * d_rows + psi * d_uin + 0.0 * dup_in;"))
    for text, label, anchor in anchors:
        i = text.index(anchor)
        window = text[max(0, i - 700):i]
        assert re.search(r"parity", window, re.I), f"{label}: placeholder not explained"
        assert re.search(r"dup_us|fitted dedup|no fitted", window), \
            f"{label}: the note must say the hardware model has no dedup coefficient"
    # The op-calibration formula really does use a fitted coefficient, as the note
    # claims.  That selector lives in the shared core fragment routing_features.hpp
    # includes, so search both texts.
    cpp_full = cpp + _src("csrc/apis/routing_cost_core.hpp")
    assert re.search(r"double comm = gam \* c_rows \+ psi \* d_uin \+ dup \* dup_in;", cpp_full)
    assert "dup_us=0.0" in py
