"""Bit-for-bit parity: packed hardware-model table (C++ / Python fallback) vs the reference
pure-Python ``hwmodel.select_from_vec`` (predict_rank_us / rank_cost_us).

Runs on the host with no compiled extension (exercises the Python fallback).  When ``_C`` is
compiled (remote GPU hosts) it additionally forces the C++ path and checks exact double equality.
Also checks the residual guard against the host-heuristic dynamic BLOCK_M reference.
"""
import random
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from weave_moe.mega import costmodel as cm, hwmodel as hm  # noqa: E402
from weave_moe.mega.features import reduce_routing_vec  # noqa: E402

MODELS = [
    (128, 4, 6144, 3072),
    (512, 10, 8192, 2048),
    (256, 6, 4096, 2048),
    (256, 8, 2048, 512),
    (256, 8, 3072, 1024),
    (512, 10, 4096, 1024),
]
PLATFORMS = [
    ("sm100_nvidia_b200_152sm_ep4", "fp8xfp4", 4, None),
    ("sm103_nvidia_b300_148sm_ep4", "fp8xfp4", 4, None),
    ("sm103_nvidia_b300_148sm_ep4", "fp8xfp4", 4, "v2"),
    ("sm103_nvidia_b300_148sm_ep4", "fp4xfp4", 4, None),
    ("sm103_nvidia_b300_148sm_ep4", "bf16", 4, None),
    ("sm90_nvidia_h20_78sm_ep8", "fp8xfp8", 8, None),
    ("gfx942_amd_instinct_mi308x_80cu_ep8", "fp8xfp8", 8, None),
]


def _bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def _hw_profile(hw_id):
    hw = cm.find_hw_profile(hw_id)
    if hw is None:
        p = REPO / "results" / "costmodel" / "hwmodel" / "data" / f"hw__{hw_id}.json"
        if p.is_file():
            hw = cm.load_hw_profile(p)
    assert hw is not None, f"no L0 hw profile for {hw_id}"
    return hw


def _rand_vec(rng, E, W):
    mode = rng.randrange(5)
    hist = []
    for _ in range(E):
        if mode == 0:
            m = rng.randrange(0, 128)
        elif mode == 1:
            m = rng.randrange(0, 16)
        elif mode == 2:
            m = rng.randrange(0, 1024) if rng.random() < 0.08 else rng.randrange(0, 8)
        elif mode == 3:
            m = 0 if rng.random() < 0.5 else rng.randrange(1, 64)
        else:
            m = rng.randrange(0, 256)
        hist.append(m)
    r_in = [rng.randrange(0, 4000) for _ in range(W)]
    u_in = [rng.randrange(0, r + 1) for r in r_in]
    return hist + r_in + u_in


def test_packed_parity_all_platforms():
    rng = random.Random(20261203)
    n_checked = 0
    for hw_id, prec, W, kb in PLATFORMS:
        doc = hm.load_deploy_doc(hw_id, prec, kernel_base=kb)
        assert doc is not None, f"missing deploy doc {hw_id}/{prec}/{kb}"
        hp = hm.HwParams.from_dict(doc)
        hw = _hw_profile(hw_id)
        variants = hm.variants_from_doc(doc)
        g = float(doc.get("guard_residual", 0.0))
        for (E, K, H, I) in MODELS:
            dims = dict(E=E, K=K, H=H, I=I, mma_type=prec, ep=W)
            table = hm.pack_hw_table(hp, hw, variants, dims)
            for _ in range(30):
                vec = _rand_vec(rng, E, W)
                scale = rng.choice([1.0, 1.0, 1.0, 0.5, 2.0, 0.25, 1.7])
                ref = hm.select_from_vec(vec, E, W, hp, hw, variants, dims,
                                         guard_residual=g, scale=scale)
                # Python fallback (always, even when _C is compiled)
                vals = vec if scale == 1.0 else [int(v * scale + 0.5) for v in vec]
                rows = reduce_routing_vec(vals, E, W, table.bms)
                py = hm._select_hw_rows_py(table, rows, -1, g, hists=vals[:E], epr=E // W)
                assert py[0] == ref[0], (hw_id, prec, E, "py idx", py[0], ref[0])
                assert _bits(py[1]) == _bits(ref[1]), (hw_id, prec, E, "py us", py[1], ref[1])
                # select_hw_table_vec: C++ when compiled (list is converted), else Python
                got = hm.select_hw_table_vec(table, vec, E, W, default_block_m=None,
                                             guard_residual=g, scale=scale)
                assert got[0] == ref[0], (hw_id, prec, E, "vec idx", got[0], ref[0])
                assert _bits(got[1]) == _bits(ref[1]), (hw_id, prec, E, "vec us", got[1], ref[1])
                n_checked += 1
    print(f"parity checked {n_checked} routings across {len(PLATFORMS)} platforms; "
          f"cpp={'yes' if hm.has_cpp_hw_selector() else 'no (python fallback)'}")


def test_zero_routing_parity():
    for hw_id, prec, W, kb in PLATFORMS:
        doc = hm.load_deploy_doc(hw_id, prec, kernel_base=kb)
        hp = hm.HwParams.from_dict(doc)
        hw = _hw_profile(hw_id)
        variants = hm.variants_from_doc(doc)
        E, K, H, I = 256, 8, 3072, 1024
        dims = dict(E=E, K=K, H=H, I=I, mma_type=prec, ep=W)
        table = hm.pack_hw_table(hp, hw, variants, dims)
        vec = [0] * (E + 2 * W)
        ref = hm.select_from_vec(vec, E, W, hp, hw, variants, dims, guard_residual=0.0)
        got = hm.select_hw_table_vec(table, vec, E, W, guard_residual=0.0)
        assert got[0] == ref[0] and _bits(got[1]) == _bits(ref[1])


def test_dynamic_bm_guard_keeps_reference():
    # B200 has no empty-env default; a 99% residual must force the default-BM reference.
    hw_id, prec, W = "sm100_nvidia_b200_152sm_ep4", "fp8xfp4", 4
    doc = hm.load_deploy_doc(hw_id, prec)
    hp = hm.HwParams.from_dict(doc)
    hw = _hw_profile(hw_id)
    variants = hm.variants_from_doc(doc)
    E, K, H, I = 512, 10, 4096, 1024
    dims = dict(E=E, K=K, H=H, I=I, mma_type=prec, ep=W)
    table = hm.pack_hw_table(hp, hw, variants, dims)
    assert table.default_idx < 0
    rng = random.Random(7)
    vec = _rand_vec(rng, E, W)
    def_bm = 128
    free = hm.select_hw_table_vec(table, vec, E, W, default_block_m=def_bm, guard_residual=0.0)
    guarded = hm.select_hw_table_vec(table, vec, E, W, default_block_m=def_bm, guard_residual=0.99)
    assert variants[guarded[0]].block_m == def_bm
    assert free[1] <= guarded[1] + 1e-9


def test_filter_legal_variants():
    # rp4096 is illegal on a 2048-byte token row (H=2048 fp8xfp4); rp2048 illegal on H=3072.
    hw_id, prec = "sm100_nvidia_b200_152sm_ep4", "fp8xfp4"
    doc = hm.load_deploy_doc(hw_id, prec)
    variants = hm.variants_from_doc(doc)
    for H, bad in ((2048, "bm128+rp4096"), (3072, "bm128+rp2048"), (4096, None)):
        dims = dict(E=256, K=8, H=H, I=1024, mma_type=prec, ep=4)
        kept = hm.filter_legal_variants(variants, dims, "blackwell")
        names = {v.name for v in kept}
        assert all(v.env.get("WEAVE_REG_PULL_BYTES", "0") in ("0",) or
                   (H % int(v.env["WEAVE_REG_PULL_BYTES"]) == 0) for v in kept)
        if bad is not None:
            assert bad not in names, (H, bad)
        else:
            assert "bm128+rp4096" in names and "bm128+rp2048" in names
    print("PASS test_filter_legal_variants")


def test_tile_overlap_nonzero_parity():
    hw_id, prec, W = "sm103_nvidia_b300_148sm_ep2", "fp8xfp4", 2
    doc = hm.load_deploy_doc(hw_id, prec, kernel_base="v2")
    hw = _hw_profile(hw_id)
    rng = random.Random(99)
    for E, K, H, I in ((512, 10, 8192, 2048), (896, 16, 7168, 3072)):
        dims = dict(E=E, K=K, H=H, I=I, mma_type=prec, ep=W, kernel_base="v2")
        variants = hm.filter_legal_variants(hm.variants_from_doc(doc), dims, "blackwell")
        variants.append(cm.Variant(name="adaptive-test", env={"WEAVE_GEMM1_CONFIG": "64:16:128"},
                                   block_m=64, adaptive_plan=True))
        for overlap, schedule_model in ((0.37, 0.0), (1.0, 1.0)):
            hp = hm.HwParams.from_dict({**doc, "tile_overlap": overlap,
                                        "schedule_model": schedule_model,
                                        "weight_latency_us": 1.8,
                                        "store_exposure_us": 0.02})
            table = hm.pack_hw_table(hp, hw, variants, dims)
            vec = _rand_vec(rng, E, W)
            for variant in variants:
                single = hm.pack_hw_table(hp, hw, [variant], dims)
                got = hm.select_hw_table_vec(single, vec, E, W)
                bms = hm._distinct_bms([variant])
                hist = vec[:E]
                epr = E // W
                feats = cm.features_from_hists(
                    [hist[r * epr:(r + 1) * epr] for r in range(W)], bms)
                for r, feat in enumerate(feats):
                    feat["r_in"] = vec[E + r]
                    feat["u_in"] = vec[E + W + r]
                expected = hm.predict_features(variant, feats, dims, hp, hw)
                assert _bits(got[1]) == _bits(expected), (variant.name, overlap, got[1], expected)
            ref = hm.select_from_vec(vec, E, W, hp, hw, variants, dims)
            got = hm.select_hw_table_vec(table, vec, E, W)
            assert got[0] == ref[0] and _bits(got[1]) == _bits(ref[1])


if __name__ == "__main__":
    test_packed_parity_all_platforms()
    print("PASS test_packed_parity_all_platforms")
    test_zero_routing_parity()
    print("PASS test_zero_routing_parity")
    test_dynamic_bm_guard_keeps_reference()
    print("PASS test_dynamic_bm_guard_keeps_reference")
    test_filter_legal_variants()
    test_tile_overlap_nonzero_parity()
    print("PASS test_tile_overlap_nonzero_parity")
