"""The public selection-chain documents must describe the chain the runtime actually runs.

Six documents publish a numbered "selection order" list. Three of them had drifted from
``selector.py`` / ``periodic.py``: the ``hwmodel`` tier was missing from four lists, and the
measured kernel-time tables plus the decode fixed-config path (both merged with the measured
selector) were missing from all six, so a reader could not learn from the docs that
``Selection.source`` can be ``measured``, ``measured_decode``, ``measured_nosample``,
``measured_default`` or ``decode_fixed``. The source vocabulary here is derived from the code
with ``ast``, not hardcoded, so a new tier turns these contracts red until it is documented.

The shipped-profile coverage sentences and the B200 hardware-model acceptance paragraph are
held to the same rule: they must name what actually ships, in both languages.

Pure CPU: no torch, no compiled extension, no GPU.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Documents that publish a numbered runtime selection order, and the line that introduces it.
SELECTION_DOCS = {
    "README.md": "Selection order, from",
    "README_zh.md": "选择顺序（`RuntimeSelector.select`",
    "docs/cost-model.md": "## Runtime selection order",
    "docs/AUTOTUNE_AND_TUNING_GUIDE.md": "每次调用按以下优先级决策",
    "docs/WEAVE_TWO_LEVEL_FRAMEWORK.md": "one host-side selection chain",
    "docs/TUNABLE_PARAMETERS.md": "## 6. Effective precedence order",
}

# Documents that publish which platforms the bundled profiles cover.
COVERAGE_DOCS = ("README.md", "README_zh.md", "docs/faq.md", "docs/PACKAGING.md")

# Public name tokens per architecture family, as used in the prose.
FAMILY_NAMES = {
    "sm103": ("SM103",),
    "sm100": ("SM100",),
    "sm90": ("H20", "SM90"),
    "gfx942": ("MI308X", "gfx942"),
}


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _const_strings(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.IfExp):
        return _const_strings(node.body) | _const_strings(node.orelse)
    return set()


def runtime_sources() -> set[str]:
    """Every ``Selection.source`` value the runtime can return, read out of the code.

    ``planload`` returns ``(source, digest, loaded)`` while ``periodic`` returns
    ``(cfg, source, name, ...)``, so both leading tuple positions are inspected. Only literal
    identifiers qualify: digests and paths are computed, never constant.
    """
    found: set[str] = set()
    for name in ("selector.py", "periodic.py", "planload.py"):
        tree = ast.parse((ROOT / "weave_moe" / "mega" / name).read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple) and len(n.value.elts) >= 2:
                for pos in (0, 1):
                    found |= {s for s in _const_strings(n.value.elts[pos])
                              if re.fullmatch(r"[a-z][a-z0-9_]{2,}", s)}
            if isinstance(n, ast.Assign):
                ids = [t.id for t in n.targets if isinstance(t, ast.Name)]
                if any(i in ("src", "source") for i in ids):
                    found |= _const_strings(n.value)
                if "res" in ids and isinstance(n.value, ast.Tuple) and len(n.value.elts) >= 2:
                    found |= {s for s in _const_strings(n.value.elts[1])
                              if re.fullmatch(r"[a-z][a-z0-9_]{2,}", s)}
            if isinstance(n, ast.Call):
                for kw in n.keywords:
                    if kw.arg == "source":
                        found |= _const_strings(kw.value)
    # "error" is the cross-rank abort sentinel: it raises, it is never a Selection.source.
    return found - {"error"}


def selection_list(rel: str) -> str:
    """The numbered list that follows the document's selection-order introduction."""
    lines = _text(rel).splitlines()
    marker = SELECTION_DOCS[rel]
    start = next(i for i, l in enumerate(lines) if marker in l)
    first = next(i for i in range(start, len(lines)) if re.match(r"^1\.\s", lines[i]))
    out = []
    for l in lines[first:]:
        if not l.strip():
            out.append(l)
            continue
        if re.match(r"^\d+\.\s", l) or l.startswith((" ", "\t", "-", "*")):
            out.append(l)
            continue
        break
    return "\n".join(out)


def _paragraphs(rel: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", _text(rel)) if p.strip()]


def shipped_families() -> set[str]:
    fams = set()
    for p in (ROOT / "weave_moe" / "mega" / "profiles").glob("*.json"):
        m = re.match(r"(?:op|hw|hwmodel)__(sm\d+|gfx\d+)_", p.name)
        assert m, f"unrecognised profile name {p.name}"
        fams.add(m.group(1))
    return fams


def test_runtime_source_vocabulary_is_not_empty() -> None:
    """Guards the extractor itself: a refactor that hides the literals must not pass silently."""
    src = runtime_sources()
    assert {"explicit", "manual", "disabled", "costmodel", "hwmodel", "compiled_default",
            "graph_pinned", "measured", "measured_decode", "measured_nosample",
            "measured_default", "decode_fixed"} <= src, sorted(src)


def test_every_selection_order_document_lists_every_runtime_source() -> None:
    src = runtime_sources()
    missing = {}
    for rel in SELECTION_DOCS:
        body = selection_list(rel)
        absent = sorted(s for s in src if s not in body)
        if absent:
            missing[rel] = absent
    assert not missing, f"selection-order lists missing runtime sources: {missing}"


def test_selection_order_documents_keep_the_tier_order() -> None:
    """costmodel -> hwmodel -> compiled_default is the fallback order the code walks."""
    for rel in SELECTION_DOCS:
        body = selection_list(rel)
        pos = {}
        for tier in ("costmodel", "hwmodel", "compiled_default"):
            hits = [m.start() for m in re.finditer(re.escape(tier), body)]
            assert hits, f"{rel}: tier {tier} not documented"
            pos[tier] = min(hits)
        assert pos["costmodel"] < pos["hwmodel"] < pos["compiled_default"], (rel, pos)


def test_shipped_profile_coverage_names_every_platform_family() -> None:
    fams = shipped_families()
    assert len(fams) >= 4, sorted(fams)
    missing = {}
    for rel in COVERAGE_DOCS:
        paras = [p for p in _paragraphs(rel) if "weave_moe/mega/profiles/" in p]
        assert paras, f"{rel}: no bundled-profile coverage paragraph"
        ok = False
        for p in paras:
            if all(any(tok in p for tok in FAMILY_NAMES[f]) for f in fams):
                ok = True
                break
        if not ok:
            missing[rel] = sorted(f for f in fams
                                  if not any(tok in "\n".join(paras) for tok in FAMILY_NAMES[f]))
    assert not missing, f"coverage paragraphs missing shipped platform families: {missing}"


def _acceptance_paragraph(rel: str) -> str:
    paras = [p for p in _paragraphs(rel) if "1.0869" in p]
    assert len(paras) == 1, f"{rel}: expected one B200 hwmodel acceptance paragraph, got {len(paras)}"
    return paras[0]


def test_both_readmes_quote_the_b200_hwmodel_acceptance_from_the_shipped_receipt() -> None:
    rel = "results/costmodel/hwmodel/b200_accept_v2/summary_hwmodel2.json"
    geo = json.loads((ROOT / rel).read_text(encoding="utf-8"))["geomean"]
    want = set()
    for caliber in ("full", "drop2"):
        off = geo[caliber]["hwmodel_vs_official"]
        orc = geo[caliber]["hwmodel_vs_oracle"]
        want.add(f"{off:.4f}")
        want.add(f"{abs(off - 1.0) * 100:.2f}")
        want.add(f"{abs(orc - 1.0) * 100:.2f}".rstrip("0").rstrip("."))
    for readme in ("README.md", "README_zh.md"):
        para = _acceptance_paragraph(readme)
        absent = sorted(w for w in want if w not in para)
        assert not absent, f"{readme}: acceptance paragraph missing {absent} (from {rel})"
        assert "oracle" in para, f"{readme}: the oracle gap must be attributed to the oracle"


def test_the_oracle_gap_states_both_sequence_conventions() -> None:
    """0.6% is the drop-first-2 sequence; the whole 200-step sequence is 2.26%. Quoting one
    number without its convention reads as a whole-sequence claim."""
    geo = json.loads((ROOT / "results/costmodel/hwmodel/b200_accept_v2/summary_hwmodel2.json")
                     .read_text(encoding="utf-8"))["geomean"]
    full = f"{abs(geo['full']['hwmodel_vs_oracle'] - 1.0) * 100:.2f}"
    drop = f"{abs(geo['drop2']['hwmodel_vs_oracle'] - 1.0) * 100:.2f}".rstrip("0").rstrip(".")
    for readme in ("README.md", "README_zh.md"):
        para = _acceptance_paragraph(readme)
        assert full in para and drop in para, (readme, full, drop)
        assert re.search(r"drop[- ]first[- ]2|去掉前 2 步|去前 2 步", para), readme
        assert re.search(r"whole|全序列", para), readme
