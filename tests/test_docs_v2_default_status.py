"""The docs must not present the experimental opt-in v2 NVFP4 base as the product default.

``allocate_symm_buffer`` defaults ``fp4xfp4`` to ``v1`` and warns when ``v2`` is selected,
because v2 has not been cleared end-to-end on a real quantized checkpoint. No public document
said so: ``WEAVE_KERNEL_BASE`` appeared only as a name in the tunable-variable list, while
``v2_advantages.md``'s "B200 NVFP4 defaults" and both READMEs' limitation bullets described that
opt-in path's defaults as if they were what a caller gets. Two item status lines also still said
"measurement pending" above their own measured keep/drop decisions.

The default base is read out of the factory source, not hardcoded, so flipping the default
without updating the docs turns these contracts red.

Pure CPU: no GPU, no compiled extension.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def factory_defaults() -> tuple[str, str]:
    """(fp4xfp4 default base, default base for the other precisions) from the factory source."""
    src = _text("weave_moe/mega/__init__.py")
    m = re.search(r'default_kb = "(\w+)" if canonical_precision == "fp4xfp4" else "(\w+)"', src)
    assert m, "allocate_symm_buffer no longer picks the default kernel base in one place"
    return m.group(1), m.group(2)


def test_both_readmes_state_the_fp4xfp4_default_base_and_the_opt_in() -> None:
    fp4_default, other_default = factory_defaults()
    for readme in ("README.md", "README_zh.md"):
        t = _text(readme)
        assert "WEAVE_KERNEL_BASE" in t, f"{readme} never names the base selector"
        assert re.search(r"`fp4xfp4`[^\n]*`" + fp4_default + "`", t), \
            f"{readme} does not state the fp4xfp4 default base {fp4_default}"
        assert f"WEAVE_KERNEL_BASE={other_default}" in t, \
            f"{readme} does not name the opt-in value that selects the v2 base"
        assert re.search(r"RuntimeWarning", t), f"{readme} does not mention the opt-in warning"
        assert re.search(r"not been cleared|尚未在真实量化", t), \
            f"{readme} does not say the v2 base is not cleared end-to-end"


def test_v2_advantages_scopes_its_defaults_to_the_opt_in_base() -> None:
    fp4_default, _ = factory_defaults()
    t = _text("docs/v2_advantages.md")
    sec = t.split("## B200 NVFP4 defaults", 1)[1].split("### ", 1)[0]
    assert "opt-in" in sec, "the defaults section does not say it describes the opt-in base"
    assert fp4_default in sec and "WEAVE_KERNEL_BASE" in sec, sec[:400]
    assert re.search(r"not been cleared", sec), "the scope note must carry the clearance caveat"


def test_no_item_status_line_contradicts_its_own_decision() -> None:
    t = _text("docs/v2_advantages.md")
    items = re.split(r"\n## Item \d+", t)[1:]
    assert len(items) >= 2, "expected the two recorded v2 tuning items"
    stale = []
    for body in items:
        if "### Decision:" not in body:
            continue
        status = body.split("###", 1)[0]
        if re.search(r"measurement pending|prediction written, measurement", status):
            stale.append(status.strip().splitlines()[0])
    assert not stale, f"status lines still pending above a measured decision: {stale}"


def test_hwprobe_duration_claims_carry_the_build_convention() -> None:
    """Three documents quoted three different hwprobe durations without saying whether the
    one-off microbenchmark build was inside the number."""
    m = re.search(r"On B300 EP4 this took \*\*([^*]+)\*\* wall \(including", _text("docs/cost-model.md"))
    assert m, "the measured hwprobe wall clock (including the build) is no longer published"
    measured = m.group(1)
    for rel in ("docs/SGLANG_INTEGRATION.md", "docs/AUTOTUNE_AND_TUNING_GUIDE.md"):
        t = _text(rel)
        assert measured in t, f"{rel} does not cross-reference the measured wall clock {measured}"
        assert re.search(r"不含|excluding", t), f"{rel} does not say the build is excluded"


def test_the_loo_gaps_sentence_is_labelled_offline() -> None:
    t = _text("docs/cost-model.md")
    i = t.find("retain documented gaps")
    assert i >= 0
    window = t[i:i + 700]
    assert re.search(r"offline leave-one-model-out gate", window), \
        "the LOO gap sentence must be labelled offline, not read as a runtime acceptance verdict"
    assert re.search(r"runtime acceptance", window), window[:400]
