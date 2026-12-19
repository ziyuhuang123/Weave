"""Public docs must state the hardware / legality facts the code actually enforces.

Each contract here re-derives the fact from the tree (host C++ spec, shipped L0 profile,
the runtime shape gate, the docs-number verifier) instead of hardcoding a number, so a doc
that drifts from the code turns red. The defects these hold down were all live: the H20
legal ``BLOCK_M`` set was published as the SM103 set (``80``/``240``/``256`` are rejected on
H20 and ``8`` was missing), the FAQ gave SM100 the SM103 SM count, the changelog quoted a
years-old verifier check count, ``cost-model.md`` cited a data path that does not exist, and
the SGLang guide published the removed v1 ``I % 512`` constraint as the fp8xfp4 default plus a
``Selection.source`` value (``cold_start``) that no code path ever produces.

Pure CPU: no GPU and no compiled extension. ``weave_moe.mega.precision`` / ``knobs`` import
without them.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

PUBLIC_DOCS = ("README.md", "README_zh.md", "CHANGELOG.md")
REPO_TOP = ("results/", "data/", "weave_moe/", "csrc/", "docs/", "tools/", "scripts/",
            "tests/", "examples/", "ablation/", "baselines/")


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _all_public_docs() -> list[Path]:
    return [ROOT / n for n in PUBLIC_DOCS] + sorted((ROOT / "docs").glob("*.md"))


def host_legal_bm_sm90() -> set[int]:
    t = _text("csrc/jit_kernels/heuristics/sm90_mega_moe.hpp")
    m = re.search(r'key == "l1_bm" or key == "l2_bm".*?one_of\(\{([^}]*)\}\)', t, re.S)
    assert m, "l1_bm/l2_bm one_of spec not found"
    return {int(x) for x in re.findall(r"\d+", m.group(1))}


def host_legal_bm_sm10x() -> set[int]:
    t = _text("csrc/jit_kernels/heuristics/weave_knob_config.hpp")
    m = re.search(r"is_candidate_block_m\(.*?candidate : \{([^}]*)\}", t, re.S)
    assert m, "is_candidate_block_m set not found"
    return {int(x) for x in re.findall(r"\d+", m.group(1))} | {0}


def _fmt(vals: set[int]) -> str:
    return "{" + ", ".join(str(v) for v in sorted(vals)) + "}"


def test_two_level_legal_block_m_table_matches_the_host_specs() -> None:
    t = _text("docs/WEAVE_TWO_LEVEL_FRAMEWORK.md")
    want = {"NVIDIA SM103": host_legal_bm_sm10x() - {0}, "NVIDIA H20": host_legal_bm_sm90() - {0}}
    for backend, legal in want.items():
        m = re.search(r"\|\s*" + re.escape(backend) + r"\s*\|\s*`([^`]*)`\s*\|", t)
        assert m, f"{backend} row missing from the legal BLOCK_M table"
        got = {int(x) for x in re.findall(r"\d+", m.group(1))}
        assert got == legal, f"{backend}: doc {sorted(got)} != host {sorted(legal)}"


def test_knob_spec_and_generated_doc_state_the_h20_set_separately() -> None:
    from weave_moe.mega import knobs

    spec = next(k for k in knobs.KNOBS if k.name == "WEAVE_GEMM1_CONFIG")
    h20 = _fmt(host_legal_bm_sm90() - {0})
    sm10x = _fmt(host_legal_bm_sm10x() - {0})
    assert h20 in spec.values, f"WEAVE_GEMM1_CONFIG spec does not state the H20 set {h20}"
    assert sm10x in spec.values, f"WEAVE_GEMM1_CONFIG spec does not state the SM103 set {sm10x}"
    assert "on SM103/H20" not in spec.values, "one set claimed for two backends with different specs"
    doc = _text("docs/TUNABLE_PARAMETERS.md")
    assert h20 in doc, "generated TUNABLE doc does not carry the H20 legal set"


def test_faq_sm_counts_match_the_shipped_l0_profiles() -> None:
    faq = _text("docs/faq.md")
    for p in sorted((ROOT / "weave_moe" / "mega" / "profiles").glob("hw__*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        n = int(d["num_sms"])
        arch = re.match(r"hw__(sm\d+|gfx\d+)_", p.name).group(1)
        if arch == "gfx942":
            assert f"{n} CU" in faq, f"{p.name}: {n} CU not stated in the FAQ"
        else:
            assert f"{n} SM" in faq, f"{p.name}: {n} SM not stated in the FAQ"
    # SM100 and SM103 have different SM counts; one number cannot stand for both.
    sm100 = json.loads((ROOT / "weave_moe/mega/profiles/hw__sm100_nvidia_b200_152sm_ep4.json")
                       .read_text(encoding="utf-8"))["num_sms"]
    sm103 = json.loads((ROOT / "weave_moe/mega/profiles/hw__sm103_nvidia_b300_148sm_ep4.json")
                       .read_text(encoding="utf-8"))["num_sms"]
    assert sm100 != sm103
    assert not re.search(r"SM100\s*/\s*SM103\s*\(\d+", faq), "one SM count claimed for both architectures"


def test_changelog_verifier_check_count_is_current() -> None:
    p = subprocess.run([sys.executable, "scripts/verify_docs_numbers.py"], cwd=str(ROOT),
                       capture_output=True)
    out = (p.stdout or b"").decode("utf-8", "replace")
    assert p.returncode == 0, out[-2000:]
    m = re.search(r"(\d+)/(\d+) documented numbers reproduce", out)
    assert m, out[-500:]
    actual = int(m.group(2))
    quoted = re.search(r"\((\d+) checks\)", _text("CHANGELOG.md"))
    assert quoted, "CHANGELOG does not quote the verifier check count"
    assert int(quoted.group(1)) == actual, f"CHANGELOG says {quoted.group(1)}, verifier runs {actual}"


def test_public_docs_cite_no_dead_repo_paths() -> None:
    """Backticked repo-rooted paths must exist. Relative shorthands (``impls/foo.cuh``) and
    other projects' paths (SGLang) are out of scope; a top-level directory prefix is not."""
    rx = re.compile(r"`([^`\n]+)`")
    dead, alive = [], 0
    for p in _all_public_docs():
        for m in rx.finditer(p.read_text(encoding="utf-8")):
            tok = m.group(1).strip()
            if not tok.startswith(REPO_TOP) or any(c in tok for c in "*<>{}$| "):
                continue
            if not re.search(r"\.(json|py|hpp|cuh|md|csv|sh|jsonl|txt)$", tok):
                continue
            if (ROOT / tok).exists():
                alive += 1
            else:
                dead.append(f"{p.relative_to(ROOT)}: {tok}")
    assert alive >= 150, f"scan silently shrank: {alive} live citations"
    assert not dead, "dead repo citations:\n" + "\n".join(dead)


def test_sglang_alignment_row_matches_the_runtime_shape_gate() -> None:
    from weave_moe.mega import precision as P

    row = next(l for l in _text("docs/SGLANG_INTEGRATION.md").splitlines()
               if "**隐藏维与中间维对齐**" in l)
    v1, v2 = P.fp8xfp4_intermediate_align("v1"), P.fp8xfp4_intermediate_align("v2")
    default = P.fp8xfp4_intermediate_align()
    assert default == v2, "the documented default base must be the one the factory defaults to"
    assert f"I % {v2} == 0" in row and f"I % {v1} == 0" in row, row
    assert re.search(r"默认\s*`?v2`?", row), "the row must say which base is the default"
    # bf16 on SM10x is H % 256 (and H % 512 above 4096), not H % 128.
    assert P.check_shape_precision_supported(256, 8, 2048, 768, "bf16", family="sm10x", ep=4) is None
    assert P.check_shape_precision_supported(256, 8, 2176, 768, "bf16", family="sm10x", ep=4) is not None
    assert "H % 256 == 0" in row and "H % 512 == 0" in row, row
    # The v2 default really accepts I=768; the removed v1 constraint must not be the headline.
    assert P.check_shape_precision_supported(256, 8, 2048, 768, "fp8xfp4", family="sm10x", ep=4,
                                             kernel_base="v2") is None
    assert P.check_shape_precision_supported(256, 8, 2048, 768, "fp8xfp4", family="sm10x", ep=4,
                                             kernel_base="v1") is not None


def test_no_document_publishes_a_source_value_the_runtime_never_returns() -> None:
    from test_docs_selection_chain_parity import runtime_sources

    real = runtime_sources()
    bogus = []
    for p in _all_public_docs():
        for m in re.finditer(r'(?:Selection\.)?source\s*=\s*"([a-z_]+)"', p.read_text(encoding="utf-8")):
            if m.group(1) not in real:
                bogus.append(f"{p.relative_to(ROOT)}: {m.group(1)}")
    assert not bogus, "documents publish unknown Selection.source values:\n" + "\n".join(bogus)
