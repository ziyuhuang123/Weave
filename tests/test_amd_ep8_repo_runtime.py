from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EP8 = ROOT / "weave_moe" / "include" / "amd" / "gfx942" / "ep8"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


RESEARCH_SCRIPTS = ("ep8/bench_ep8.py", "ep8/bench_race_ep8.py", "ep8/soak_race_ep8.py",
                    "ep8/make_real_routes.py", "ep16/host/run_turbo512_vs_rccl.py")


def test_runtime_sources_are_built_from_repo() -> None:
    assert (ROOT / "csrc" / "amd" / "host_launcher.cpp").is_file()
    assert (ROOT / "csrc" / "amd" / "ipc_driver.cpp").is_file()
    build = (EP8 / "build_one.sh").read_text(encoding="utf-8")
    assert 'bash "$WORK/build_runtime.sh"' in build
    route = (EP8 / "make_route.py").read_text(encoding="utf-8")
    assert "weave_moe.backends.amd.ep8_runtime" in route
    assert not re.search(r'["\']/(?:home|root)/', route)
    gfx = EP8.parent
    for rel in RESEARCH_SCRIPTS:
        assert not (gfx / rel).exists(), f"legacy research script still shipped: {rel}"


def test_balanced_route_and_cosine_gate(tmp_path: Path, monkeypatch) -> None:
    if os.name == "nt":
        pytest.skip("the Windows host torch/MKL installation aborts during import")
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(EP8))
    monkeypatch.setitem(sys.modules, "ep8_reference", None)
    rt = _load("ep8_runtime_repo_test", ROOT / "weave_moe" / "backends" / "amd" / "ep8_runtime.py")
    routes = _load("make_route", EP8 / "make_route.py")

    first = routes.make_balanced_route("qwen38max", 1024, tmp_path / "a")
    second = routes.make_balanced_route("qwen38max", 1024, tmp_path / "b")
    assert rt.file_sha256(first) == rt.file_sha256(second)
    payload = torch.load(first, map_location="cpu", weights_only=True)
    ids = payload["topk_idx"]
    assert ids.shape == (1024, 10)
    assert ids.dtype == torch.int32
    assert int(ids.min()) == 0 and int(ids.max()) == 511
    assert bool((ids.sort(dim=1).values[:, 1:] != ids.sort(dim=1).values[:, :-1]).all())
    assert torch.allclose(payload["topk_weights"].sum(dim=1), torch.ones(1024))

    expected = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    result = rt.full_compare_f64(expected.clone(), expected, 0, None, None)
    assert result["correct"] is True
    assert result["cosine"] == pytest.approx(1.0)
    wrong = rt.full_compare_f64(-expected, expected, 0, None, None)
    assert wrong["correct"] is False
    assert wrong["cosine"] == pytest.approx(-1.0)


def _make_views(ep8_ipc, rank: int, world: int, driver):
    views = object.__new__(ep8_ipc.Ep8IpcViews)
    views.rank = rank
    views.world_size = world
    views.driver = driver
    views.aliases = {
        name: {peer: (1000 + peer if peer != rank else 0) for peer in range(world)}
        for name in ep8_ipc.Ep8IpcViews.NAMES
    }
    return views


def test_ipc_close_reaches_barrier_and_releases_every_alias_on_failure(monkeypatch) -> None:
    pytest.importorskip("torch")
    ep8_ipc = _load("ep8_ipc_under_test", EP8 / "support" / "ep8_ipc.py")

    closed: list[int] = []
    barriers: list[int] = []

    class Driver:
        def close_view(self, alias: int) -> None:
            closed.append(alias)
            if alias == 1001:
                raise RuntimeError("hipIpcCloseMemHandle: invalid argument")

    monkeypatch.setattr(ep8_ipc, "dist", type("D", (), {"barrier": staticmethod(lambda: barriers.append(1))}))
    views = _make_views(ep8_ipc, rank=0, world=3, driver=Driver())

    with pytest.raises(RuntimeError, match="close_view failed"):
        views.close()

    # Every remote alias was attempted, the failure did not leak the rest, and the peers'
    # barrier was still reached -- otherwise the other ranks hang in dist.barrier().
    assert sorted(closed) == sorted([1001, 1002] * len(ep8_ipc.Ep8IpcViews.NAMES))
    assert barriers == [1]
    assert all(not aliases for aliases in views.aliases.values())

    views.close()
    assert sorted(closed) == sorted([1001, 1002] * len(ep8_ipc.Ep8IpcViews.NAMES))
    assert barriers == [1, 1]


def test_ipc_close_succeeds_without_error(monkeypatch) -> None:
    pytest.importorskip("torch")
    ep8_ipc = _load("ep8_ipc_ok", EP8 / "support" / "ep8_ipc.py")
    closed: list[int] = []
    barriers: list[int] = []

    class Driver:
        def close_view(self, alias: int) -> None:
            closed.append(alias)

    monkeypatch.setattr(ep8_ipc, "dist", type("D", (), {"barrier": staticmethod(lambda: barriers.append(1))}))
    views = _make_views(ep8_ipc, rank=1, world=2, driver=Driver())
    views.close()
    assert sorted(closed) == [1000] * len(ep8_ipc.Ep8IpcViews.NAMES)
    assert barriers == [1]


def test_ipc_open_failure_still_barriers_and_rolls_back(monkeypatch) -> None:
    pytest.importorskip("torch")
    ep8_ipc = _load("ep8_ipc_open", EP8 / "support" / "ep8_ipc.py")
    opened: list[int] = []
    closed: list[int] = []
    barriers: list[int] = []
    world = 3

    class Driver:
        def get_view(self, tensor):
            return dict(handle=b"h" * ep8_ipc.HANDLE_BYTES, base_addr=0, base_offset=0,
                        range_bytes=64, tensor_bytes=64, storage_bytes=64, handle_source=1)

        def open_view(self, handle):
            alias = 2000 + len(opened)
            opened.append(alias)
            if len(opened) == 2:
                raise RuntimeError("hipIpcOpenMemHandle: invalid device pointer")
            return alias

        def close_view(self, alias):
            closed.append(alias)

    def all_gather_object(out, local):
        for i in range(world):
            out[i] = {k: dict(v) for k, v in local.items()}

    monkeypatch.setattr(ep8_ipc, "get_driver", lambda: Driver())
    monkeypatch.setattr(ep8_ipc, "dist", type("D", (), {
        "all_gather_object": staticmethod(all_gather_object),
        "barrier": staticmethod(lambda: barriers.append(1)),
    }))

    with pytest.raises(RuntimeError, match="open_view failed"):
        ep8_ipc.Ep8IpcViews({n: object() for n in ep8_ipc.Ep8IpcViews.NAMES},
                            rank=0, world_size=world)

    assert barriers == [1], "peers would hang if the failing rank skipped the barrier"
    assert opened == [2000, 2001]
    assert closed == [2000], "the alias opened before the failure must be rolled back"


def test_maxrow_gate_policy_only_relaxes_official_code_arms() -> None:
    """The soft/hard split must never apply to Weave's own pull arm or an unknown arm."""
    sys.path.insert(0, str(EP8 / "support"))
    ref = _load("ep8_reference_gates", EP8 / "support" / "ep8_reference.py")
    classify, arm_of = ref._classify_per_rank, ref._arm_of_out_dir

    assert ref.REL_L2_GATE == 0.02
    assert ref.MAX_ROW_SOFT_GATE == 0.05
    assert ref.MAX_ROW_HARD_GATE == 0.10

    def entry(mr, rl=0.01, **kw):
        base = dict(rank=0, rel_l2=rl, max_row_rel_l2=mr, finite=True,
                    all_elements_checked=1, correct=True)
        base.update(kw)
        return base

    # Between the soft and hard gate: diagnostic for official arms, hard for everything else.
    for policy, expect_hard in (("hard", True), ("official_code_arm_maxrow_diagnostic", False)):
        hard, soft = classify([entry(0.06)], policy)
        assert bool(hard) is expect_hard, (policy, hard, soft)
        assert bool(soft) is not expect_hard

    # Above the hard gate, non-finite, errored, over rel_l2, NaN/Inf/negative, missing fields,
    # non-True finite, or duplicate/missing ranks: always fail closed (Astra R31.12 #107).
    for bad in (
        entry(0.11), entry(0.01, rl=0.03), entry(0.01, finite=False),
        entry(0.01, finite=None), entry(0.01, finite=1), entry(0.01, error="boom"),
        {"rank": 0, "finite": True, "rel_l2": float("nan"), "max_row_rel_l2": None},
        entry(float("nan")), entry(float("inf")), entry(-0.01),
        entry(None), entry(0.01, rl=float("nan")), entry(0.01, rl=float("inf")),
        entry(0.01, rl=-0.001), entry(0.01, rl=True), entry(True),
        entry(0.01, rank=-1), entry(0.01, rank="0"), {}, None,
    ):
        for policy in ("hard", "official_code_arm_maxrow_diagnostic"):
            hard, soft = classify([bad], policy)
            assert hard and not soft, (policy, bad, hard, soft)

    # Duplicate rank and incomplete world coverage must fail closed; unknown policy raises.
    hard_dup, _ = classify([entry(0.01, rank=0), entry(0.01, rank=0)], "hard")
    assert any(v["why"] == "duplicate_rank_entry" for v in hard_dup)
    hard_cov, _ = classify([entry(0.01, rank=0)], "hard", expected_world=2)
    assert any(v["why"] == "missing_rank_coverage" and v["rank"] == 1 for v in hard_cov)
    # Substituted out-of-range rank [0,1,2,3,4,5,6,8] must fail closed when expected_world=8 (Astra R31.13 #107).
    sub_entries = [entry(0.01, rank=r) for r in (0, 1, 2, 3, 4, 5, 6, 8)]
    hard_sub, soft_sub = classify(sub_entries, "hard", expected_world=8)
    assert not soft_sub and any(v["why"] == "missing_rank_coverage" and v["rank"] == 7 for v in hard_sub)
    hard_ok2, soft_ok2 = classify([entry(0.01, rank=0), entry(0.01, rank=1)], "hard", expected_world=2)
    assert not hard_ok2 and not soft_ok2
    with pytest.raises(ValueError, match="maxrow_policy"):
        classify([entry(0.01)], "relaxed")

    # A clean rank passes under both policies.
    for policy in ("hard", "official_code_arm_maxrow_diagnostic"):
        hard, soft = classify([entry(0.04)], policy)
        assert not hard and not soft

    # Arm detection decides the policy: only three/official/home are relaxed.
    for name, expected in (("correctness_pull", "pull"), ("correctness_three", "three"),
                           ("post_correctness_official", "official"),
                           ("correctness_home", "home"), ("correctness_unknown", None),
                           ("whatever", None)):
        assert arm_of(name) == expected, name
        relaxed = expected in ref.OFFICIAL_CODE_ARMS
        assert relaxed is (expected in ("three", "official", "home"))


def test_cpu_generation_with_cuda_default_device() -> None:
    if os.name == "nt":
        pytest.skip("the Windows host torch/MKL installation aborts during import")
    torch = pytest.importorskip("torch")
    rt = _load("ep8_runtime_cpu_gen", ROOT / "weave_moe" / "backends" / "amd" / "ep8_runtime.py")
    spec = rt.ModelSpec(name="cpu_generation_test", hidden=128, intermediate=128,
                        experts=8, topk=1, route_file="unused.pt")
    torch.set_default_device("cuda")
    try:
        activation = rt.make_activation_cpu(2, 0, 128, 20261126, torch)
        generated = rt.generate_model_weights(spec, 0, 8, 20261126, torch, weight_device="cpu")
    finally:
        torch.set_default_device(None)
    assert activation.device.type == "cpu"
    assert all(value.device.type == "cpu" for value in generated.values() if torch.is_tensor(value))


def test_audit_isa_requires_exact_symbol_and_lds_metadata(monkeypatch) -> None:
    """Astra R31.11 #104: reject substring symbol hits and missing LDS metadata."""
    import subprocess
    import types

    mod = _load("audit_isa_r31_11", ROOT / "weave_moe" / "include" / "amd" / "tools" / "audit_isa.py")
    assert "Astra" not in (mod.__doc__ or "") and "GPT" not in (mod.__doc__ or "")

    # ASM missing .group_segment_fixed_size must fail has_metadata and report -1.
    # Flat ASM without positive single-kernel declaration must also fail closed (Astra R31.14).
    asm_no_decl = ".vgpr_spill_count: 0\n.private_segment_fixed_size: 0\n.group_segment_fixed_size: 65536\ns_barrier\n"
    assert mod.audit_asm_text(asm_no_decl)["has_metadata"] is False
    asm_no_lds = (
        ".amdhsa_kernel k1\n.type k1,@function\n"
        ".vgpr_spill_count: 0\n.private_segment_fixed_size: 0\ns_barrier\n"
    )
    rep_no_lds = mod.audit_asm_text(asm_no_lds)
    assert rep_no_lds["has_metadata"] is False and rep_no_lds["group_segment_fixed_size_max"] == -1
    rep_ok = mod.audit_asm_text(asm_no_lds + ".group_segment_fixed_size: 65536\n")
    assert rep_ok["has_metadata"] is True and rep_ok["group_segment_fixed_size_max"] == 65536

    def _run_co(readobj_out: str, objdump_out: str) -> dict:
        def _fake_run(cmd, **_kw):
            out = readobj_out if "llvm-readobj" in cmd[0] else objdump_out
            return types.SimpleNamespace(stdout=out, returncode=0)

        monkeypatch.setattr(subprocess, "run", _fake_run)
        return mod.audit_co_elf("/fake/P.co", llvm_bin="/fake/bin", symbol="v1864_ov1_runtime_roles")

    good_notes = ".private_segment_fixed_size: 0\n.vgpr_spill_count: 0\n.group_segment_fixed_size: 65536\n"
    good_dis = "0000000000001000 <v1864_ov1_runtime_roles>:\n\ts_barrier\n"
    ok = _run_co(good_notes, good_dis)
    assert ok["entry_symbol_present"] is True and ok["co_has_metadata"] is True and ok["co_passed"] is True

    # Substring symbol match must fail closed.
    sub = _run_co(good_notes, "0000000000001000 <prefix_v1864_ov1_runtime_roles_suffix>:\n\ts_barrier\n")
    assert sub["entry_symbol_present"] is False and sub["co_passed"] is False

    # Missing LDS metadata in ELF notes must fail closed (not default to 0).
    no_lds = _run_co(".private_segment_fixed_size: 0\n.vgpr_spill_count: 0\n", good_dis)
    assert no_lds["co_has_metadata"] is False and no_lds["co_lds_bytes_max"] == -1 and no_lds["co_passed"] is False

    # Astra R31.12 #104: multi-kernel ELF notes must associate metadata per kernel so
    # another kernel cannot mask missing metadata on the target entry symbol.
    two_dis = (
        "0000000000001000 <v1864_ov1_runtime_roles>:\n\ts_barrier\n"
        "0000000000002000 <helper_kernel>:\n\ts_nop 0\n"
    )
    two_ok_notes = (
        "  amdhsa.kernels:\n"
        "    - .args:\n"
        "        - .offset: 0\n"
        "          .size: 8\n"
        "      .name: v1864_ov1_runtime_roles\n"
        "      .symbol: v1864_ov1_runtime_roles.kd\n"
        "      .private_segment_fixed_size: 0\n"
        "      .vgpr_spill_count: 0\n"
        "      .group_segment_fixed_size: 65536\n"
        "    - .args:\n"
        "        - .offset: 0\n"
        "      .name: helper_kernel\n"
        "      .symbol: helper_kernel.kd\n"
        "      .private_segment_fixed_size: 0\n"
        "      .vgpr_spill_count: 0\n"
        "      .group_segment_fixed_size: 0\n"
        "  amdhsa.version:\n"
        "    - 1\n"
        "    - 2\n"
    )
    rep_two_ok = _run_co(two_ok_notes, two_dis)
    assert (
        rep_two_ok["entry_symbol_present"] is True
        and rep_two_ok["co_has_metadata"] is True
        and rep_two_ok["co_passed"] is True
    )

    two_missing_target_lds = (
        "amdhsa.kernels:\n"
        "  - .name: v1864_ov1_runtime_roles\n"
        "    .symbol: v1864_ov1_runtime_roles.kd\n"
        "    .private_segment_fixed_size: 0\n"
        "    .vgpr_spill_count: 0\n"
        "  - .name: helper_kernel\n"
        "    .symbol: helper_kernel.kd\n"
        "    .private_segment_fixed_size: 0\n"
        "    .vgpr_spill_count: 0\n"
        "    .group_segment_fixed_size: 65536\n"
    )
    rep_two_bad = _run_co(two_missing_target_lds, two_dis)
    assert (
        rep_two_bad["co_has_metadata"] is False
        and rep_two_bad["co_lds_bytes_max"] == -1
        and rep_two_bad["co_passed"] is False
    )

    # Multi-kernel disassembly with flat unstructured notes must fail closed.
    rep_flat_multi = _run_co(good_notes, two_dis)
    assert rep_flat_multi["co_has_metadata"] is False and rep_flat_multi["co_passed"] is False

    # Astra R31.13 #104: nested .args .name must NEVER hijack kernel identity.
    arg_spoof_notes = (
        "amdhsa.kernels:\n"
        "  - .args:\n"
        "      - .name: v1864_ov1_runtime_roles\n"
        "    .name: other\n"
        "    .symbol: other.kd\n"
        "    .private_segment_fixed_size: 0\n"
        "    .vgpr_spill_count: 0\n"
        "    .group_segment_fixed_size: 0\n"
    )
    rep_spoof = _run_co(arg_spoof_notes, two_dis)
    assert rep_spoof["co_has_metadata"] is False and rep_spoof["co_passed"] is False

    # Conflicting kernel-level .name vs .symbol must fail closed.
    conflict_notes = (
        "amdhsa.kernels:\n"
        "  - .name: v1864_ov1_runtime_roles\n"
        "    .symbol: other.kd\n"
        "    .private_segment_fixed_size: 0\n"
        "    .vgpr_spill_count: 0\n"
        "    .group_segment_fixed_size: 0\n"
    )
    rep_conf = _run_co(conflict_notes, good_dis)
    assert rep_conf["co_has_metadata"] is False and rep_conf["co_passed"] is False

    # Astra R31.14 #104 Blocker A: trailing YAML comment on conflicting .symbol or unparseable identity.
    conflict_comment = (
        "amdhsa.kernels:\n"
        "  - .name: v1864_ov1_runtime_roles\n"
        "    .symbol: other.kd # descriptor\n"
        "    .private_segment_fixed_size: 0\n"
        "    .vgpr_spill_count: 0\n"
        "    .group_segment_fixed_size: 0\n"
    )
    rep_cc = _run_co(conflict_comment, good_dis)
    assert rep_cc["co_has_metadata"] is False and rep_cc["co_passed"] is False
    bad_sym = conflict_comment.replace("other.kd # descriptor", "bad extra tokens")
    rep_bs = _run_co(bad_sym, good_dis)
    assert rep_bs["co_has_metadata"] is False and rep_bs["co_passed"] is False

    # Astra R31.15 #104 Blocker A: `#` without preceding whitespace must NOT be stripped as comment.
    hash_joined = conflict_comment.replace("other.kd # descriptor", "v1864_ov1_runtime_roles.kd#other")
    rep_hj = _run_co(hash_joined, good_dis)
    assert rep_hj["co_has_metadata"] is False and rep_hj["co_passed"] is False

    # Astra R31.14/R31.15 #104 Blocker B: inconsistent or empty/malformed ASM kernel declarations.
    inconsistent_asm = (
        ".amdhsa_kernel k1\n.type k2,@function\n"
        ".vgpr_spill_count: 0\n.private_segment_fixed_size: 0\n.group_segment_fixed_size: 0\n"
    )
    assert mod.audit_asm_text(inconsistent_asm)["has_metadata"] is False
    empty_decl_asm = (
        ".amdhsa_kernel\n"
        ".vgpr_spill_count: 0\n.private_segment_fixed_size: 0\n.group_segment_fixed_size: 65536\n"
    )
    assert mod.audit_asm_text(empty_decl_asm)["has_metadata"] is False
    malformed_decl_asm = (
        ".amdhsa_kernel k1 extra\n"
        ".vgpr_spill_count: 0\n.private_segment_fixed_size: 0\n.group_segment_fixed_size: 65536\n"
    )
    assert mod.audit_asm_text(malformed_decl_asm)["has_metadata"] is False

    # Unparseable structured amdhsa.kernels header must NOT fall back to flat regex.
    unparseable_struct = (
        "amdhsa.kernels:\n"
        "  .private_segment_fixed_size: 0\n"
        "  .vgpr_spill_count: 0\n"
        "  .group_segment_fixed_size: 0\n"
    )
    rep_unp = _run_co(unparseable_struct, good_dis)
    assert rep_unp["co_has_metadata"] is False and rep_unp["co_passed"] is False
    assert mod.audit_asm_text(unparseable_struct)["has_metadata"] is False

    # Pooled incomplete multi-kernel ASM (2 kernels, only 1 LDS) must fail closed.
    pooled_asm = (
        ".amdhsa_kernel k1\n.amdhsa_kernel k2\n"
        ".vgpr_spill_count: 0\n.private_segment_fixed_size: 0\n.group_segment_fixed_size: 0\n"
    )
    assert mod.audit_asm_text(pooled_asm)["has_metadata"] is False
    pooled_dup = (
        ".vgpr_spill_count: 0\n.vgpr_spill_count: 0\n"
        ".private_segment_fixed_size: 0\n.group_segment_fixed_size: 0\n"
    )
    assert mod.audit_asm_text(pooled_dup)["has_metadata"] is False


def test_ov1_abi_consolidated_general_contract_and_tf32_restore() -> None:
    """Astra R31.11 #105/#106: consolidated OV1 ABI, safe build_one guard, and TF32 try/finally."""
    abi_mod = _load("ep8_overlap_abi_r31_11", EP8 / "support" / "ep8_overlap_abi.py")
    assert not hasattr(abi_mod, "RUNTIME_M_POLICY")
    assert not hasattr(abi_mod, "select_runtime_geometry")

    ptr_vals = {
        f.name: 0x10000 + 8 * i for i, f in enumerate(abi_mod.Ov1Extension.__dataclass_fields__.values())
        if f.name not in {"gemm_width", "hidden", "intermediate", "n1_blocks", "n2_blocks",
                          "mode", "block_m", "comm_chunk_rows", "role_config"}
    }
    ext = abi_mod.Ov1Extension(
        **ptr_vals, gemm_width=128, hidden=2048, intermediate=512,
        n1_blocks=4, n2_blocks=16, mode=0, block_m=16, comm_chunk_rows=32, role_config=0,
    )
    assert len(ext.pack()) == 272
    with pytest.raises(ValueError, match="n1_blocks"):
        abi_mod.Ov1Extension(
            **ptr_vals, gemm_width=128, hidden=2048, intermediate=512,
            n1_blocks=16, n2_blocks=16, mode=0, block_m=16, comm_chunk_rows=32, role_config=0,
        ).pack()

    build_src = (EP8 / "build_one.sh").read_text(encoding="utf-8")
    assert 'Unsafe output name' in build_src and 'rm -rf -- "$OUT"' in build_src

    ref_src = (EP8 / "support" / "actual_input_reference.py").read_text(encoding="utf-8")
    assert "prev_allow_tf32 = torch.backends.cuda.matmul.allow_tf32" in ref_src
    assert "finally:\n        torch.backends.cuda.matmul.allow_tf32 = prev_allow_tf32" in ref_src

    ep8_ref_src = (EP8 / "support" / "ep8_reference.py").read_text(encoding="utf-8")
    for forbidden in ("v1178", "MAXROW_POLICY_EVIDENCE", "runs/", "ep8_common"):
        assert forbidden not in ep8_ref_src, f"leaked/dead symbol {forbidden!r} in ep8_reference.py"
