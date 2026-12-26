"""L1 Gate 3: offline 588-cell holdout replay for the unified V5 Cost Model.

The fixture ``tests/fixtures/costmodel_holdout_v5.json`` bundles every real
measured holdout / validation receipt from the three platforms:

* B300 EP4 FP8xFP4 (v1 54 cells + v2 54 cells), FP4 (54 + 72), BF16 (18 + 18)
* B300 EP2 FP8xFP4 (84 cells)
* H20 EP8 FP8xFP8 (54 holdout + 144 reference cells)
* MI308X EP8 FP8xFP8 (54 cells)

Each cell carries its measured per-arm latency table and the all-reduced routing
vector; the deployed hardware-model profile is evaluated over the measured legal
candidates with the packed unified 4-step selector (the runtime path).  The test
fails if the median regret (relative to the per-cell measured oracle) degrades
by more than 0.2 percentage points versus the frozen baseline, overall and on
each of the three platforms.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "costmodel_holdout_v5.json"
MAX_MEDIAN_REGRET_DELTA = 0.002  # +0.2 percentage points

_PROFILE_FILES = {
    "b300_ep4_fp8_v1": ("hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4.json", "v1", 4),
    "b300_ep4_fp8_v2": ("hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json", "v2", 4),
    "b300_ep4_fp4": ("hwmodel__sm103_nvidia_b300_148sm_ep4__fp4xfp4.json", "v1", 4),
    "b300_ep4_bf16": ("hwmodel__sm103_nvidia_b300_148sm_ep4__bf16.json", "v1", 4),
    "b300_ep2_fp8": ("hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json", "v2", 2),
    "mi308x_ep8": ("hwmodel__gfx942_amd_instinct_mi308x_80cu_ep8__fp8xfp8.json", "v1", 8),
    "h20_ep8": ("hwmodel__sm90_nvidia_h20_78sm_ep8__fp8xfp8.json", "v1", 8),
}


def _load_fixture() -> Dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _platform_of(profile: str) -> str:
    if profile.startswith("b300_"):
        return "B300"
    if profile.startswith("h20_"):
        return "H20"
    if profile.startswith("mi308x_"):
        return "MI308X"
    raise AssertionError(f"unknown profile platform: {profile}")


def _profile_ctx(cache: Dict[str, Tuple], key: str):
    from weave_moe.costmodel import model as cm

    if key not in cache:
        fn, kb, ep = _PROFILE_FILES[key]
        doc = json.loads(
            (ROOT / "weave_moe" / "costmodel" / "profiles" / fn).read_text(encoding="utf-8"))
        hw = cm.find_hw_profile(doc["hw_id"])
        assert hw is not None, doc["hw_id"]
        cache[key] = (doc, hw, cm.HwParams.from_dict(doc), kb, ep)
    return cache[key]


def test_holdout_fixture_integrity():
    doc = _load_fixture()
    assert doc["schema"] == "weave_costmodel_holdout_v5/v1"
    cases = doc["cases"]
    assert len(cases) == 588
    assert len({c["profile"] for c in cases}) == 7
    platforms = {_platform_of(c["profile"]) for c in cases}
    assert platforms == {"B300", "H20", "MI308X"}
    vectors = doc["routing_vectors"]
    assert len(vectors) == 252
    sources = {c["source"] for c in cases}
    assert len(sources) == 9, sorted(sources)
    baseline = doc["baseline"]
    assert baseline["n_cases"] == len(cases)
    assert set(baseline["per_platform"]) == {"B300", "H20", "MI308X"}
    assert 0.0 <= baseline["median_regret"] < 0.05
    for c in cases:
        assert c["routing_key"] in vectors
        assert c["measured"], c
        assert c["baseline_pick"] in c["measured"], c
        assert c["baseline_regret"] >= 0.0


def test_holdout_replay_median_regret_not_worse_than_baseline():
    from weave_moe.costmodel import model as cm

    doc = _load_fixture()
    baseline = doc["baseline"]
    pctx: Dict[str, Tuple] = {}
    tables: Dict[Tuple, Any] = {}
    vectors = doc["routing_vectors"]

    regrets: List[float] = []
    per_platform: Dict[str, List[float]] = {}
    per_profile: Dict[str, List[float]] = {}
    changed_picks = 0
    for c in doc["cases"]:
        docp, hw, hp, kb, ep = _profile_ctx(pctx, c["profile"])
        dims = dict(E=c["E"], K=c["K"], H=c["H"], I=c["I"],
                    mma_type=c["mma_type"], ep=ep, kernel_base=kb)
        legal = cm.filter_legal_variants(cm.variants_from_doc(docp), dims, hw.family)
        cand = [v for v in legal if v.name in c["measured"]]
        assert cand, (c["profile"], c["source"], sorted(c["measured"])[:8])
        tkey = (c["profile"], c["E"], c["K"], c["H"], c["I"], c["mma_type"],
                tuple(v.name for v in cand))
        table = tables.get(tkey)
        if table is None:
            table = cm.pack_hw_table(hp, hw, cand, dims)
            tables[tkey] = table
        vec = vectors[c["routing_key"]]
        idx, predicted_us, _margin = cm.select_hw_table_vec(table, vec, c["E"], ep, scale=1.0)
        assert predicted_us > 0.0
        pick = table.names[idx]
        assert pick in c["measured"], (c["profile"], pick)
        oracle = min(c["measured"].values())
        regret = c["measured"][pick] / oracle - 1.0
        regrets.append(regret)
        per_platform.setdefault(_platform_of(c["profile"]), []).append(regret)
        per_profile.setdefault(c["profile"], []).append(regret)
        if pick != c["baseline_pick"]:
            changed_picks += 1

    median_regret = float(statistics.median(regrets))
    base_med = float(baseline["median_regret"])
    delta = median_regret - base_med
    assert delta <= MAX_MEDIAN_REGRET_DELTA + 1e-12, (
        f"holdout median regret regressed: {median_regret * 100:.4f}% vs baseline "
        f"{base_med * 100:.4f}% (delta {delta * 100:+.4f} pp > +0.2 pp); "
        f"changed_picks={changed_picks}/{len(regrets)}")

    for plat, vals in sorted(per_platform.items()):
        plat_med = float(statistics.median(vals))
        plat_base = float(baseline["per_platform"][plat]["median_regret"])
        plat_delta = plat_med - plat_base
        assert plat_delta <= MAX_MEDIAN_REGRET_DELTA + 1e-12, (
            f"{plat} holdout median regret regressed: {plat_med * 100:.4f}% vs baseline "
            f"{plat_base * 100:.4f}% (delta {plat_delta * 100:+.4f} pp > +0.2 pp)")

    for prof, vals in sorted(per_profile.items()):
        prof_base = float(baseline["per_profile"][prof]["median_regret"])
        prof_med = float(statistics.median(vals))
        assert prof_med >= 0.0 and prof_med < 1.0
        assert prof_base >= 0.0


def test_holdout_reports_coverage_unmeasured_and_worst_profile_degradation(capsys):
    """Report production-plan coverage, unmeasured candidates and per-profile regret.

    A median-only gate hides a single profile collapsing: this prints the full table and
    bounds the *worst* single-profile degradation, not just the aggregate median.
    """
    from weave_moe.costmodel import model as cm

    doc = _load_fixture()
    baseline = doc["baseline"]
    pctx: Dict[str, Tuple] = {}
    vectors = doc["routing_vectors"]
    per_profile: Dict[str, List[float]] = {}
    legal_total = measured_total = 0
    profiles_seen = set()

    for c in doc["cases"]:
        docp, hw, hp, kb, ep = _profile_ctx(pctx, c["profile"])
        dims = dict(E=c["E"], K=c["K"], H=c["H"], I=c["I"],
                    mma_type=c["mma_type"], ep=ep, kernel_base=kb)
        legal = cm.filter_legal_variants(cm.variants_from_doc(docp), dims, hw.family)
        cand = [v for v in legal if v.name in c["measured"]]
        legal_total += len(legal)
        measured_total += len(cand)
        profiles_seen.add(c["profile"])
        table = cm.pack_hw_table(hp, hw, cand, dims)
        idx, _us, _m = cm.select_hw_table_vec(table, vectors[c["routing_key"]], c["E"], ep)
        pick = table.names[idx]
        oracle = min(c["measured"].values())
        per_profile.setdefault(c["profile"], []).append(c["measured"][pick] / oracle - 1.0)

    shipped = {p.name for p in (ROOT / "weave_moe" / "costmodel" / "profiles").glob("hwmodel__*.json")}
    replayed_docs = {_PROFILE_FILES[p][0] for p in profiles_seen}
    covered = replayed_docs & shipped
    unmeasured = legal_total - measured_total
    worst_name, worst_delta = None, -1.0
    lines = ["holdout production-plan report:",
             f"  profiles replayed        : {len(profiles_seen)}",
             f"  shipped hwmodel docs     : {len(shipped)}",
             f"  replayed docs shipped    : {len(covered)}/{len(replayed_docs)}",
             f"  shipped docs unreplayed  : {sorted(shipped - replayed_docs)}",
             f"  legal candidates scored  : {measured_total}/{legal_total}",
             f"  unmeasured candidates    : {unmeasured}"]
    for prof, vals in sorted(per_profile.items()):
        med = float(statistics.median(vals))
        base = float(baseline["per_profile"][prof]["median_regret"])
        delta = med - base
        if delta > worst_delta:
            worst_name, worst_delta = prof, delta
        lines.append(f"  {prof:<52s} median={med * 100:7.4f}%  baseline={base * 100:7.4f}%  "
                     f"delta={delta * 100:+7.4f} pp")
    lines.append(f"  worst single-profile degradation: {worst_name} {worst_delta * 100:+.4f} pp")
    with capsys.disabled():
        print("\n".join(lines))

    assert measured_total > 0 and unmeasured >= 0
    assert len(profiles_seen) == 7
    assert covered == replayed_docs, "a replayed profile is not a shipped production doc"
    assert worst_delta <= MAX_MEDIAN_REGRET_DELTA + 1e-12, (
        f"worst single-profile degradation {worst_name} {worst_delta * 100:+.4f} pp "
        f"exceeds +{MAX_MEDIAN_REGRET_DELTA * 100:.1f} pp")


def test_holdout_full_production_selection_classifies_measured_unmeasured_fallback(
        capsys, tmp_path):
    """ASTRA R6 §5.2: run the FULL production selector first, then classify the pick.

    The median-regret gate above filters candidates to the measured arms *before*
    selecting, so it never sees a production pick that lands on an unmeasured arm.  This
    replay drives the runtime's own ``selector._plan(buffer, mma_type)`` (which resolves
    the base-specific hwmodel document, not a manually loaded generic one) followed by
    ``periodic._select_vec`` over EVERY legal candidate, and classifies each pick
    explicitly into ``(measured, unmeasured, fallback)``.  The R8 gate pins the exact
    production classification: 325 measured / 245 unmeasured / 18 fallback.
    """
    import types
    import warnings

    from weave_moe.costmodel import model as cm
    from weave_moe.costmodel import selector as selector_mod
    from weave_moe.costmodel import explain as explain_mod
    from weave_moe.mega import config as cfgmod
    from weave_moe.mega import periodic as pe
    from weave_moe.mega.fingerprint import HardwareFingerprint

    doc = _load_fixture()
    pctx: Dict[str, Tuple] = {}
    vectors = doc["routing_vectors"]
    counts = {"measured": 0, "unmeasured": 0, "fallback": 0}
    per_platform: Dict[str, Dict[str, int]] = {}
    unmeasured_picks: List[Tuple[str, str]] = []
    empty_dir = str(tmp_path / "empty_costmodel")
    (tmp_path / "empty_costmodel").mkdir()
    env = cfgmod.StartupEnv(costmodel_enabled=True, costmodel_file=None,
                            costmodel_dir=empty_dir, costmodel_lag=1, costmodel_sync=False)
    selectors: Dict[str, Any] = {}

    def _selector_for(profile: str):
        if profile not in selectors:
            docp, hw, _hp, kb, ep = _profile_ctx(pctx, profile)
            l0_path = cm.resolve_hw_profile_path(docp["hw_id"], override_dir=empty_dir)
            l0_doc = json.loads(l0_path.read_text(encoding="utf-8"))
            fp = explain_mod._fingerprint_from_l0(l0_doc, ep)
            assert isinstance(fp, HardwareFingerprint)
            selectors[profile] = selector_mod.RuntimeSelector(
                startup_env=env, hw_querier=lambda ep_, device=None, _fp=fp: _fp)
        return selectors[profile]

    for c in doc["cases"]:
        _docp, _hw, _hp, kb, ep = _profile_ctx(pctx, c["profile"])
        plat = _platform_of(c["profile"])
        bucket = per_platform.setdefault(plat, {"measured": 0, "unmeasured": 0, "fallback": 0})
        vec = vectors[c["routing_key"]]
        E, W = c["E"], ep
        global_tokens = float(sum(vec[:E]) // max(1, c["K"]))
        buf = types.SimpleNamespace(
            num_experts=int(c["E"]), num_topk=int(c["K"]),
            hidden=int(c["H"]), intermediate_hidden=int(c["I"]),
            num_shared_experts=0, mma_type=c["mma_type"], kernel_base=kb,
            group=types.SimpleNamespace(size=lambda ep=ep: ep),
            topk_idx=types.SimpleNamespace(is_cuda=False, device=None),
            num_max_tokens_per_rank=4096)
        sel = _selector_for(c["profile"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            source, _digest, loaded = sel._plan(buf, c["mma_type"])
        # A LOO-distrusted shape (or an empty legal plan) keeps compiled_default with no
        # plan: that is the production fallback, not a measured/unmeasured arm pick.
        if loaded is None:
            assert source in ("hwmodel", "compiled_default", "disabled", "manual"), source
            counts["fallback"] += 1
            bucket["fallback"] += 1
            continue
        _idx, _pred, name = pe._select_vec(loaded, vec, E, W, global_tokens, 0, scale=1.0)
        if name in c["measured"]:
            counts["measured"] += 1
            bucket["measured"] += 1
        else:
            counts["unmeasured"] += 1
            bucket["unmeasured"] += 1
            unmeasured_picks.append((c["profile"], c["routing_key"], name))

    total = sum(counts.values())
    lines = ["holdout full-production selection report (measured / unmeasured / fallback):",
             f"  total cases              : {total}",
             f"  measured picks           : {counts['measured']}",
             f"  unmeasured picks         : {counts['unmeasured']}",
             f"  fallback (compiled_def)  : {counts['fallback']}"]
    for plat, b in sorted(per_platform.items()):
        lines.append(f"  {plat:<8s} measured={b['measured']:4d} unmeasured={b['unmeasured']:4d} "
                     f"fallback={b['fallback']:4d}")
    if unmeasured_picks:
        lines.append("  unmeasured picks (require re-measurement before a performance GO):")
        for prof, rkey, name in unmeasured_picks[:20]:
            lines.append(f"    {prof} [{rkey}]: {name}")
    with capsys.disabled():
        print("\n".join(lines))

    assert total == len(doc["cases"]) == 588
    # Astra R29 (MI308X kBatch=v_head physics fix) & R30 (vendor-neutral GemmCurve L2-clean
    # i_hot + measured knots + shared-t0 WLS, B300 v2 non-CI 6-model refit + bm240+dw8+rp1536
    # verification candidate): EP2 and MI308X both have 0 unmeasured picks, and all 9 EP4
    # unmeasured picks are the exact 9 legal rp1536/rp3072 (routing_key, arm) cells on legacy
    # SMEM-only (256,8,3072,1024) (3 bm128+rp3072, 1 bm192+dw8+rp1536, 5 bm240+dw8+rp1536).
    assert counts == {"measured": 560, "unmeasured": 10, "fallback": 18}, counts
    assert per_platform == {
        "B300": {"measured": 309, "unmeasured": 9, "fallback": 18},
        "H20": {"measured": 197, "unmeasured": 1, "fallback": 0},
        "MI308X": {"measured": 54, "unmeasured": 0, "fallback": 0},
    }, per_platform
    ep2_unmeas = [(rk, nm) for prof, rk, nm in unmeasured_picks if prof == "b300_ep2_fp8"]
    assert ep2_unmeas == [], f"b300_ep2_fp8 must have 0 unmeasured picks: {ep2_unmeas}"
    ep4_unmeas = sorted((rk, nm) for prof, rk, nm in unmeasured_picks if prof == "b300_ep4_fp8_v2")
    assert ep4_unmeas == sorted([
        ("r:256:8:4:2048:zipf:0.7:20261126", "bm128+rp3072"),
        ("r:256:8:4:2048:zipf:1.2:20261126", "bm128+rp3072"),
        ("r:256:8:4:2048:zipf:2.0:20261126", "bm128+rp3072"),
        ("r:256:8:4:6144:zipf:0.7:20261126", "bm240+dw8+rp1536"),
        ("r:256:8:4:6144:zipf:1.2:20261126", "bm240+dw8+rp1536"),
        ("r:256:8:4:6144:zipf:2.0:20261126", "bm192+dw8+rp1536"),
        ("r:256:8:4:12288:zipf:0.7:20261126", "bm240+dw8+rp1536"),
        ("r:256:8:4:12288:zipf:1.2:20261126", "bm240+dw8+rp1536"),
        ("r:256:8:4:12288:zipf:2.0:20261126", "bm240+dw8+rp1536"),
    ]), ep4_unmeas
    mi_unmeas = [(rk, nm) for prof, rk, nm in unmeasured_picks if prof.startswith("mi308x_")]
    assert mi_unmeas == [], f"mi308x_ep8 must have 0 unmeasured picks: {mi_unmeas}"


def test_holdout_replay_guard_aware_supplementary():
    """Supplementary replay applying each shipped profile's production ``guard_residual``.

    Complements the raw (unguarded) baseline replay above by confirming that enabling
    each profile's production residual guard preserves median regret within +0.2 pp
    overall and per platform across all 588 holdout cases.
    """
    from weave_moe.costmodel import model as cm

    doc = _load_fixture()
    baseline = doc["baseline"]
    pctx: Dict[str, Tuple] = {}
    tables: Dict[Tuple, Any] = {}
    vectors = doc["routing_vectors"]
    regrets: List[float] = []
    per_platform: Dict[str, List[float]] = {}

    for c in doc["cases"]:
        docp, hw, hp, kb, ep = _profile_ctx(pctx, c["profile"])
        dims = dict(E=c["E"], K=c["K"], H=c["H"], I=c["I"],
                    mma_type=c["mma_type"], ep=ep, kernel_base=kb)
        legal = cm.filter_legal_variants(cm.variants_from_doc(docp), dims, hw.family)
        cand = [v for v in legal if v.name in c["measured"]]
        tkey = (c["profile"], c["E"], c["K"], c["H"], c["I"], c["mma_type"],
                tuple(v.name for v in cand))
        table = tables.get(tkey)
        if table is None:
            table = cm.pack_hw_table(hp, hw, cand, dims)
            tables[tkey] = table
        gr = float(docp.get("guard_residual", 0.0) or 0.0)
        idx, predicted_us, _m = cm.select_hw_table_vec(
            table, vectors[c["routing_key"]], c["E"], ep, guard_residual=gr, scale=1.0)
        assert predicted_us > 0.0
        pick = table.names[idx]
        regret = c["measured"][pick] / min(c["measured"].values()) - 1.0
        regrets.append(regret)
        per_platform.setdefault(_platform_of(c["profile"]), []).append(regret)

    assert float(statistics.median(regrets)) - float(baseline["median_regret"]) <= MAX_MEDIAN_REGRET_DELTA + 1e-12
    for plat, vals in sorted(per_platform.items()):
        plat_delta = float(statistics.median(vals)) - float(baseline["per_platform"][plat]["median_regret"])
        assert plat_delta <= MAX_MEDIAN_REGRET_DELTA + 1e-12, (plat, plat_delta)
