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


_FALLBACK_REASONS = {
    "hwmodel": "hwmodel_distrust: LOO-distrusted shape keeps compiled_default",
    "compiled_default": "no_hwmodel_plan: no deployed hwmodel plan or legal variants",
    "disabled": "costmodel_disabled: cost model disabled",
    "manual": "manual_override: manual arm selection without hwmodel plan",
}


def _maybe_write_holdout_manifest(
    fixture_schema: str, counts: Dict[str, int],
    per_platform: Dict[str, Dict[str, int]], per_profile: Dict[str, Dict[str, int]],
    unmeasured: List[Dict[str, Any]], fallbacks: List[Dict[str, Any]],
) -> None:
    """Write reproducible opt-in JSON manifest when WEAVE_HOLDOUT_REPORT is set."""
    import os

    report_env = os.environ.get("WEAVE_HOLDOUT_REPORT", "").strip()
    if not report_env:
        return
    manifest = {
        "schema": "weave_holdout_remeasurement_manifest/v1",
        "fixture": FIXTURE.relative_to(ROOT).as_posix(),
        "fixture_schema": fixture_schema,
        "breakdown": {
            "total": sum(counts.values()), **counts,
            "per_platform": {k: dict(per_platform[k]) for k in sorted(per_platform)},
            "per_profile": {k: dict(per_profile[k]) for k in sorted(per_profile)},
        },
        "unmeasured": unmeasured,
        "fallbacks": fallbacks,
    }
    out_path = Path(report_env).expanduser()
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


def test_holdout_full_production_selection_classifies_measured_unmeasured_fallback(
        capsys, tmp_path):
    """Classify picks from the production selector across all legal variants.

    Let the runtime choose before checking for a matching latency in the fixture.
    Set WEAVE_HOLDOUT_REPORT to a JSON file path to export the measurement gaps
    and the shapes for which the selector retained the compiled default.
    """
    import types
    import warnings

    from weave_moe.costmodel import explain as explain_mod, model as cm, selector as selector_mod
    from weave_moe.mega import config as cfgmod, periodic as pe
    from weave_moe.mega.fingerprint import HardwareFingerprint

    doc = _load_fixture()
    pctx: Dict[str, Tuple] = {}
    vectors = doc["routing_vectors"]
    counts = {"measured": 0, "unmeasured": 0, "fallback": 0}
    per_platform: Dict[str, Dict[str, int]] = {}
    per_profile: Dict[str, Dict[str, int]] = {}
    unmeasured_records: List[Dict[str, Any]] = []
    fallback_groups: Dict[Tuple[Any, ...], List[str]] = {}
    empty_dir = str(tmp_path / "empty_costmodel")
    (tmp_path / "empty_costmodel").mkdir()
    env = cfgmod.StartupEnv(costmodel_enabled=True, costmodel_file=None,
                            costmodel_dir=empty_dir, costmodel_lag=1, costmodel_sync=False)
    selectors: Dict[str, Any] = {}

    def _selector_for(profile: str):
        if profile not in selectors:
            docp, _hw, _hp, _kb, ep = _profile_ctx(pctx, profile)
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
        prof_bucket = per_profile.setdefault(
            c["profile"], {"measured": 0, "unmeasured": 0, "fallback": 0})
        vec = vectors[c["routing_key"]]
        E, K, H, I = int(c["E"]), int(c["K"]), int(c["H"]), int(c["I"])
        global_tokens = float(sum(vec[:E]) // max(1, K))
        buf = types.SimpleNamespace(
            num_experts=E, num_topk=K, hidden=H, intermediate_hidden=I,
            num_shared_experts=0, mma_type=c["mma_type"], kernel_base=kb,
            group=types.SimpleNamespace(size=lambda ep=ep: ep),
            topk_idx=types.SimpleNamespace(is_cuda=False, device=None),
            num_max_tokens_per_rank=4096)
        sel = _selector_for(c["profile"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            source, _digest, loaded = sel._plan(buf, c["mma_type"])
        # LOO-distrusted shape (source="hwmodel") or missing/empty plan keeps compiled_default.
        if loaded is None:
            assert source in _FALLBACK_REASONS, source
            for b in (counts, bucket, prof_bucket):
                b["fallback"] += 1
            fkey = (c["profile"], plat, E, K, H, I, c["mma_type"], kb, int(ep), source)
            fallback_groups.setdefault(fkey, []).append(c["routing_key"])
            continue
        idx, _pred, name = pe._select_vec(loaded, vec, E, ep, global_tokens, 0, scale=1.0)
        kind = "measured" if name in c["measured"] else "unmeasured"
        for b in (counts, bucket, prof_bucket):
            b[kind] += 1
        if kind == "unmeasured":
            # The runtime can choose a versioned deployment file even when
            # the historical fixture uses an unversioned profile alias.
            variant = loaded.hwmodel["variants"][idx]
            assert variant.name == name
            assert len(vec) == E + 2 * ep and sum(vec[:E]) == c["S"] * K
            unmeasured_records.append({
                "profile": c["profile"], "platform": plat, "model": c["model"],
                "hw_id": c["hw_id"], "tokens": c["S"],
                "shape": {"E": E, "K": K, "H": H, "I": I},
                "precision": c["mma_type"], "base": kb, "ep": int(ep),
                "routing_key": c["routing_key"], "selected_variant": name,
                "profile_file": Path(loaded.path).name, "env": dict(variant.env),
                "routing": c["routing"], "hist": vec[:E],
                "r_in": vec[E:E + ep], "u_in": vec[E + ep:],
            })

    unmeasured_records.sort(key=lambda r: (
        r["profile"], r["shape"]["E"], r["shape"]["K"], r["shape"]["H"], r["shape"]["I"],
        r["precision"], r["base"], r["ep"], r["tokens"], r["routing_key"], r["selected_variant"]))
    fallback_records = [
        {"profile": prof, "platform": plat, "shape": {"E": e, "K": k, "H": h, "I": i},
         "precision": prec, "base": f_kb, "ep": f_ep, "source": src,
         "why": _FALLBACK_REASONS[src], "cases": len(rkeys), "routing_keys": sorted(rkeys)}
        for (prof, plat, e, k, h, i, prec, f_kb, f_ep, src), rkeys
        in sorted(fallback_groups.items())
    ]
    _maybe_write_holdout_manifest(
        doc["schema"], counts, per_platform, per_profile, unmeasured_records, fallback_records)

    total = sum(counts.values())
    lines = ["holdout full-production selection report (measured / unmeasured / fallback):",
             f"  total cases              : {total}",
             f"  measured picks           : {counts['measured']}",
             f"  unmeasured picks         : {counts['unmeasured']}",
             f"  fallback (compiled_def)  : {counts['fallback']}"]
    for plat, b in sorted(per_platform.items()):
        lines.append(f"  {plat:<8s} measured={b['measured']:4d} unmeasured={b['unmeasured']:4d} "
                     f"fallback={b['fallback']:4d}")
    if unmeasured_records:
        lines.append("  unmeasured picks (require re-measurement before a performance GO):")
        for rec in unmeasured_records[:20]:
            lines.append(f"    {rec['profile']} {rec['model']} [{rec['routing_key']}]: {rec['selected_variant']}")
    if fallback_records:
        lines.append("  fallback shapes (kept compiled_default):")
        for r in fallback_records:
            s = r["shape"]
            lines.append(f"    {r['profile']} ({s['E']},{s['K']},{s['H']},{s['I']} "
                         f"{r['precision']} {r['base']} ep{r['ep']}) x{r['cases']}: {r['why']}")
    with capsys.disabled():
        print("\n".join(lines))

    assert total == len(doc["cases"]) == 588
    assert len(unmeasured_records) == counts["unmeasured"]
    for rec in unmeasured_records:
        assert rec["hist"] + rec["r_in"] + rec["u_in"] == vectors[rec["routing_key"]]
        path = ROOT / "weave_moe" / "costmodel" / "profiles" / rec["profile_file"]
        shipped = json.loads(path.read_text(encoding="utf-8"))
        matching = [v["env"] for v in shipped["variants"] if v["name"] == rec["selected_variant"]]
        assert matching == [rec["env"]], rec["selected_variant"]
    assert sum(rec["cases"] for rec in fallback_records) == counts["fallback"]
    # Exact production gate: 0 unmeasured on B300 EP2 and MI308X; 9 rp1536/rp3072 cells on
    # B300 EP4 v2 (256,8,3072,1024); 1 cell (h32+comm) on H20 EP8.
    assert counts == {"measured": 560, "unmeasured": 10, "fallback": 18}, counts
    assert per_platform == {
        "B300": {"measured": 309, "unmeasured": 9, "fallback": 18},
        "H20": {"measured": 197, "unmeasured": 1, "fallback": 0},
        "MI308X": {"measured": 54, "unmeasured": 0, "fallback": 0},
    }, per_platform

    # Different models share routing keys. A change in shape must be visible
    # even if the same number of picks still lack a measured latency.
    assert {(r["profile"], r["model"], r["shape"]["H"], r["shape"]["I"])
            for r in unmeasured_records} == {
        ("b300_ep4_fp8_v2", "qwen3.5-122b-a10b", 3072, 1024),
        ("h20_ep8", "qwen3.5-397b", 4096, 1024),
    }
    assert [(r["profile"], r["source"], r["shape"], r["cases"]) for r in fallback_records] == [
        ("b300_ep4_fp8_v1", "hwmodel", {"E": 128, "K": 4, "H": 6144, "I": 3072}, 9),
        ("b300_ep4_fp8_v1", "hwmodel", {"E": 512, "K": 10, "H": 4096, "I": 1024}, 9),
    ]

    def missing_picks(profile):
        return sorted((r["routing_key"], r["selected_variant"])
                      for r in unmeasured_records if r["profile"] == profile)

    ep4_unmeas = missing_picks("b300_ep4_fp8_v2")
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
    h20_unmeas = missing_picks("h20_ep8")
    assert h20_unmeas == [("r:512:10:8:1024:concentrated:20261126", "h32+comm")], h20_unmeas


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
