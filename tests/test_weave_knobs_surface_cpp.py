"""C++ behavioural suite and SM90 spec CLI contracts for tests/test_weave_knobs_surface.py."""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _weave_knobs_surface_helpers import (  # noqa: E402
    check,
    last_json,
    run_entry,
    section,
    show_failure,
    sm90_resolved,
    sm90_spec,
)


# ---------------------------------------------------------------------------
# 1. The exhaustive C++ behavioural suite
# ---------------------------------------------------------------------------
def run_cpp_suite(binary: Path) -> None:
    section("C++ behavioural suite")
    proc = run_entry(binary, [])
    if proc.returncode != 0:
        show_failure(proc)
        check(False, f"C++ suite exited with {proc.returncode}")
        return
    match = re.search(r"CHECKS=(\d+) FAILURES=(\d+)", proc.stdout)
    if match is None:
        show_failure(proc)
        check(False, "C++ suite did not print a CHECKS/FAILURES summary")
        return
    checks, failures = int(match.group(1)), int(match.group(2))
    check(failures == 0, f"C++ suite reported {failures} failures")
    check(checks >= 1000, f"C++ suite executed {checks} checks (expected >= 1000)")
    check("ALL 14-KNOB HOST SURFACE CHECKS PASS" in proc.stdout,
          "C++ suite printed its final pass banner")
    print(f"[PASS] C++ suite: CHECKS={checks} FAILURES={failures}")


SM90_MAPPINGS = [
    ("WEAVE_DISPATCH_ACTIVE_SMS", "16", "dispatch_sms", "16"),
    ("WEAVE_SCATTER_ACTIVE_SMS", "8", "scatter_sms", "8"),
    ("WEAVE_SM0_STREAM_SCHED", "1", "sm0_sched", "1"),
    ("WEAVE_DISPATCH_WARPS", "8", "dispatch_warps", "8"),
    ("WEAVE_SCATTER_WARPS", "4", "scatter_warps", "4"),
    ("WEAVE_REDUCE_WARPS", "4", "comb_warps", "4"),
    ("WEAVE_REG_BALANCE", "1", "reg_balance", "1"),
    ("WEAVE_V_HEAD", "64", "v_head", "64"),
    ("WEAVE_READY_GROUP_SIZE", "2", "meta_g", "2"),
    ("WEAVE_READY_QUEUE", "sm0_fifo", "ready_queue", "1"),
    ("WEAVE_SCATTER_OWNER", "comm_only", "scatter_owner", "1"),
    ("WEAVE_COMBINE_SYNC_CHUNK", "32", "comb_sync_chunk", "32"),
    ("WEAVE_ADAPT_BM", "1", "adapt_bm", "1"),
    ("WEAVE_BLOCK_M_L1", "32", "l1_bm", "32"),
    ("WEAVE_BLOCK_M_L2", "64", "l2_bm", "64"),
    ("WEAVE_ADAPT_GEMM_CONFIG", "1", "adapt_bm", "1"),
    ("WEAVE_GEMM1_CONFIG", "32", "l1_bm", "32"),
    ("WEAVE_GEMM2_CONFIG", "64", "l2_bm", "64"),
    ("WEAVE_DEDUP_MODE", "1", "dedup_disp", "1"),
    ("WEAVE_SCATTER_STAGING", "hbm_dedup", "scatter_staging", "2"),
    ("WEAVE_LOCAL_SCATTER_DEDUP", "1", "local_dedup", "1"),
]

SM90_BAD_SPECS = [
    "foo", "a=", "=1", "scatter_warps=6", "scatter_warps=2",
    "dispatch_warps=6", "meta_g=-1", "comb_sync_chunk=7", "comb_warps=3",
    "l1_bm=100", "l2_bm=257", "adapt_bm=2", "reg_balance=2",
    "local_dedup=2", "dedup_disp=2", "scatter_owner=2", "scatter_staging=3",
    "ready_queue=2", "v_head=-1", "dispatch_sms=-1", "scatter_sms=-1",
]


def run_sm90_cli(binary: Path) -> None:
    section("CLI --sm90-spec public knob mapping")
    proc = sm90_spec(binary, [])
    check(proc.returncode == 0 and last_json(proc.stdout).get("enabled") is False,
          "an empty environment leaves the unified SM90 spec disabled")

    for env, value, key, code in SM90_MAPPINGS:
        proc = sm90_spec(binary, [(env, value)])
        if proc.returncode != 0:
            show_failure(proc)
            check(False, f"{env}={value} rejected by the SM90 spec parser")
            continue
        data = last_json(proc.stdout)
        check(data.get("enabled") is True, f"{env}={value} enables the SM90 spec")
        check(str(data.get("kv", {}).get(key)) == code,
              f"{env}={value} -> {key}={data.get('kv', {}).get(key)}, expected {code}")
        check("fast_host=1" in data.get("raw", "") and "fused=1" in data.get("raw", ""),
              f"{env}={value} preserves the neutral SM90 skeleton")
    print(f"[PASS] SM90 spec mapping: {len(SM90_MAPPINGS)} env spellings "
          "(14 public knobs, 3 legacy aliases incl. WEAVE_ADAPT_BM, WEAVE_ADAPT_GEMM_CONFIG compat, 6 retired internal pins)")

    for env, value, key, code in [
        ("WEAVE_READY_QUEUE", "1", "ready_queue", "1"),
        ("WEAVE_READY_QUEUE", "formula", "ready_queue", "0"),
        ("WEAVE_SCATTER_OWNER", "1", "scatter_owner", "1"),
        ("WEAVE_SCATTER_OWNER", "epilogue_only", "scatter_owner", "0"),
        ("WEAVE_SCATTER_STAGING", "2", "scatter_staging", "2"),
        ("WEAVE_SCATTER_STAGING", "reg_2stage", "scatter_staging", "0"),
    ]:
        proc = sm90_spec(binary, [(env, value)])
        if proc.returncode != 0:
            show_failure(proc)
            check(False, f"{env}={value} rejected (code form)")
            continue
        data = last_json(proc.stdout)
        check(str(data.get("kv", {}).get(key)) == code,
              f"{env}={value} -> {key}={data.get('kv', {}).get(key)}, expected {code}")

    proc = sm90_spec(binary, [("WEAVE_READY_QUEUE", "formula")])
    data = last_json(proc.stdout)
    check(str(data.get("kv", {}).get("ready_queue_formula")) == "1",
          "READY_QUEUE=formula publishes ready_queue_formula=1")

    proc = sm90_spec(binary, [("WEAVE_SCATTER_ACTIVE_SMS", "0")])
    data = last_json(proc.stdout)
    check(proc.returncode == 0 and data.get("enabled") is True and
          "scatter_sms" not in data.get("kv", {}),
          "an explicit zero selects the unified SM90 path without a numeric override")

    proc = sm90_spec(binary, [("WEAVE_READY_QUEUE", "sm0_fifo"),
                              ("WEAVE_FORCE_OFFICIAL", "1")])
    check(proc.returncode == 0 and last_json(proc.stdout).get("enabled") is False,
          "WEAVE_FORCE_OFFICIAL=1 disables the SM90 spec")

    proc = sm90_spec(binary, [("WEAVE_H20_CONFIG", "bm=64,bn=128,dedup=1")])
    data = last_json(proc.stdout)
    check(proc.returncode == 0 and data.get("enabled") is True and
          data.get("kv", {}).get("bm") == "64" and
          data.get("kv", {}).get("dedup_disp") == "1",
          "WEAVE_H20_CONFIG parses bm and aliases dedup -> dedup_disp")

    for bad in SM90_BAD_SPECS:
        proc = sm90_spec(binary, [("WEAVE_H20_CONFIG", bad)])
        if proc.returncode != 3:
            show_failure(proc)
        check(proc.returncode == 3,
              f"SM90 spec {bad!r} must fail closed (exit 3)")
    print(f"[PASS] SM90 spec fail-closed strings: {len(SM90_BAD_SPECS)}")

    section("CLI --sm90-resolved staging / ownership coupling")
    for pairs in [
        [("WEAVE_SCATTER_OWNER", "epilogue_only"), ("WEAVE_SCATTER_STAGING", "smem")],
        [("WEAVE_LOCAL_SCATTER_DEDUP", "1"), ("WEAVE_SCATTER_STAGING", "smem")],
        [("WEAVE_SCATTER_ACTIVE_SMS", "8"), ("WEAVE_SCATTER_STAGING", "reg_2stage")],
    ]:
        label = " + ".join(f"{k}={v}" for k, v in pairs)
        proc = sm90_resolved(binary, pairs)
        check(proc.returncode == 3, f"SM90 {label} must be rejected")

    for pairs, expected in [
        ([("WEAVE_SCATTER_ACTIVE_SMS", "8")], {"staging": 2, "owner": 1}),
        ([("WEAVE_LOCAL_SCATTER_DEDUP", "1")], {"staging": 2, "owner": 1}),
        ([("WEAVE_SCATTER_STAGING", "hbm_dedup")], {"staging": 2, "owner": 1}),
    ]:
        label = " + ".join(f"{k}={v}" for k, v in pairs)
        proc = sm90_resolved(binary, pairs)
        if proc.returncode != 0:
            show_failure(proc)
            check(False, f"SM90 {label} must resolve")
            continue
        data = last_json(proc.stdout)
        for field, value in expected.items():
            check(data.get(field) == value,
                  f"SM90 {label} -> {field}={data.get(field)}, expected {value}")
