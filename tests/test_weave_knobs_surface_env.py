"""CLI --resolve environment matrix contracts for tests/test_weave_knobs_surface.py."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _weave_knobs_surface_helpers import (  # noqa: E402
    AUTO,
    INTERNAL_COMPAT,
    LEGACY_ALIASES,
    PUBLIC_KNOBS,
    RETIRED_INTERNAL,
    check,
    last_json,
    resolve,
    section,
    show_failure,
)


# ---------------------------------------------------------------------------
# 2. CLI contract for each of the 14 public knobs, the 3 legacy aliases and the
#    internal pins of the 6 retired knobs
# ---------------------------------------------------------------------------
ALL_KNOB_CASES: Dict[str, Dict] = {
    "WEAVE_DISPATCH_ACTIVE_SMS": {
        "field": "dispatch_active_sms",
        "values": [(v, {"dispatch_active_sms": int(v)})
                   for v in ("0", "1", "2", "16", "148", "1024")],
        "invalid": ["1025", "2048", "-1"],
    },
    "WEAVE_SCATTER_ACTIVE_SMS": {
        "field": "scatter_active_sms",
        "values": [(v, {"scatter_active_sms": int(v)})
                   for v in ("0", "1", "8", "78", "1024")],
        "invalid": ["1025", "2048", "-1"],
    },
    "WEAVE_SM0_STREAM_SCHED": {
        "field": "sm0_stream_sched",
        "values": [("0", {"sm0_stream_sched": 0}),
                   ("1", {"sm0_stream_sched": 1})],
        "invalid": ["2", "3", "-1"],
    },
    "WEAVE_DISPATCH_WARPS": {
        "field": "dispatch_warps",
        "values": [(v, {"dispatch_warps": int(v)}) for v in ("0", "4", "8")],
        "invalid": ["1", "2", "5", "16", "-1"],
    },
    "WEAVE_SCATTER_WARPS": {
        "field": None,
        "values": [(v, {}) for v in ("0", "4", "8")],
        "invalid": ["1", "2", "6", "9", "-1"],
    },
    "WEAVE_REDUCE_WARPS": {
        "field": "reduce_warps",
        "values": [(v, {"reduce_warps": int(v)}) for v in ("0", "1", "2", "4", "8")],
        "invalid": ["3", "5", "16", "-1"],
    },
    "WEAVE_CU_WAVE_SPLIT": {
        "field": "cu_wave_split",
        "values": [("auto", {"cu_wave_split": 0}), ("0-8", {"cu_wave_split": 1}),
                   ("4-4", {"cu_wave_split": 2}), ("8-0", {"cu_wave_split": 3}),
                   ("0", {"cu_wave_split": 0}), ("1", {"cu_wave_split": 1}),
                   ("2", {"cu_wave_split": 2}), ("3", {"cu_wave_split": 3})],
        "invalid": ["4", "2-6", "8-8", "AUTO", "-1"],
    },
    "WEAVE_REG_BALANCE": {
        "field": "reg_balance",
        "values": [("0", {"reg_balance": 0}), ("1", {"reg_balance": 1})],
        "invalid": ["2", "3", "-1"],
    },
    "WEAVE_V_HEAD": {
        "field": "override_v_head",
        "values": [("0", {"override_v_head": AUTO}),
                   ("-1", {"override_v_head": AUTO}),
                   ("1", {"override_v_head": 1}),
                   ("64", {"override_v_head": 64}),
                   ("65536", {"override_v_head": 65536})],
        "invalid": ["-2", "65537", "100000"],
    },
    "WEAVE_READY_GROUP_SIZE": {
        "field": None,
        "values": [(v, {}) for v in ("0", "1", "2", "4", "16", "256")],
        "invalid": ["-1", "-64", "2147483648", "99999999999999999999"],
    },
    "WEAVE_READY_QUEUE": {
        "field": "sm0_stream_sched",
        "values": [("formula", {"sm0_stream_sched": 0}),
                   ("sm0_fifo", {"sm0_stream_sched": 1}),
                   ("0", {"sm0_stream_sched": 0}),
                   ("1", {"sm0_stream_sched": 1})],
        "invalid": ["2", "FORMULA", "Sm0_Fifo"],
    },
    "WEAVE_SCATTER_OWNER": {
        "field": "scatter_owner",
        "values": [("epilogue_only", {"scatter_owner": 0}),
                   ("comm_only", {"scatter_owner": 1}),
                   ("0", {"scatter_owner": 0}),
                   ("1", {"scatter_owner": 1})],
        "invalid": ["2", "epilogue", "comm"],
    },
    "WEAVE_COMBINE_SYNC_CHUNK": {
        "field": "combine_sync_chunk",
        "values": [(v, {"combine_sync_chunk": int(v)})
                   for v in ("0", "16", "32", "64", "128")],
        "invalid": ["1", "7", "15", "129", "256", "-1"],
    },
    # The env value is the Python dispatcher's backend selector
    # (weave_moe/mega/precision.py, aliases accepted).  The host only fails
    # closed on unknown spellings and always resolves the precision of the
    # backend being launched (the CLI PREC argument, fp8xfp4 = 0 here); the
    # per-backend matrix is run_precision_backend_matrix().
    "WEAVE_PRECISION_MODE": {
        "field": "precision_mode",
        "values": [(v, {"precision_mode": 0})
                   for v in ("fp8xfp4", "fp4xfp4", "nvfp4", "fp8xfp8", "fp8",
                             "bf16", "bf16xbf16", "0", "1", "2", "3", "auto")],
        "invalid": ["fp4", "nfp4", "fp16", "4", "-1"],
    },
    "WEAVE_ADAPT_BM": {
        "field": "adapt_bm",
        "values": [("0", {"adapt_bm": 0}), ("1", {"adapt_bm": 1})],
        "invalid": ["2", "3", "-1"],
    },
    "WEAVE_BLOCK_M_L1": {
        "field": "block_m_l1",
        "values": [(v, {"block_m_l1": int(v)})
                   for v in ("0", "16", "32", "64", "80", "96", "128",
                             "192", "240", "256")],
        "invalid": ["1", "15", "17", "100", "257", "-1"],
    },
    "WEAVE_BLOCK_M_L2": {
        "field": "block_m_l2",
        "values": [(v, {"block_m_l2": int(v)})
                   for v in ("0", "16", "32", "64", "80", "96", "128",
                             "192", "240", "256")],
        "invalid": ["1", "15", "17", "100", "257", "-1"],
    },
    "WEAVE_REG_PULL_BYTES": {
        "field": None,
        "values": [(v, {}) for v in ("0", "512", "1024", "1536", "2048",
                                     "2560", "3072", "3584", "4096")],
        "invalid": ["1", "1025", "3073", "8192", "-1"],
    },
    "WEAVE_DEDUP_MODE": {
        "field": None,
        "values": [("0", {}), ("1", {})],
        "invalid": ["2", "3", "-1"],
    },
    "WEAVE_SCATTER_STAGING": {
        "field": "scatter_staging",
        "values": [("reg", {"scatter_staging": 0, "scatter_owner": 0}),
                   ("smem", {"scatter_staging": 1, "scatter_owner": 1}),
                   ("hbm", {"scatter_staging": 2,
                            "scatter_owner": 1,
                            "local_scatter_dedup": 1}),
                   ("reg_2stage", {"scatter_staging": 0, "scatter_owner": 0}),
                   ("hbm_dedup", {"scatter_staging": 2,
                                  "scatter_owner": 1,
                                  "local_scatter_dedup": 1}),
                   ("0", {"scatter_staging": 0, "scatter_owner": 0}),
                   ("1", {"scatter_staging": 1, "scatter_owner": 1}),
                   ("2", {"scatter_staging": 2,
                          "scatter_owner": 1,
                          "local_scatter_dedup": 1})],
        "invalid": ["3", "REG", "HBM", "REG_2STAGE", "-1"],
    },
    "WEAVE_LOCAL_SCATTER_DEDUP": {
        "field": "local_scatter_dedup",
        "values": [("0", {"local_scatter_dedup": 0}),
                   ("1", {"local_scatter_dedup": 1,
                          "scatter_staging": 2,
                          "scatter_owner": 1})],
        "invalid": ["2", "3", "-1"],
    },
    # ---- internal compat name (not public) and the renamed GEMM1/GEMM2 knobs ----
    "WEAVE_ADAPT_GEMM_CONFIG": {
        "field": "adapt_bm",
        "values": [("0", {"adapt_bm": 0}), ("1", {"adapt_bm": 1})],
        "invalid": ["2", "3", "-1", "abc"],
    },
    # GEMM1 / GEMM2: a bare BM or the whole tuple BM[:STORE_BM[:BK[:STAGES[:EPI]]]]
    # (':' or ',' separated); store height / BK / stages / EPI are range-checked.
    "WEAVE_GEMM1_CONFIG": {
        "field": "block_m_l1",
        "values": [(v, {"block_m_l1": int(v)})
                   for v in ("0", "16", "32", "64", "80", "96", "128",
                             "192", "240", "256")]
                  + [("64:32:128:6:2", {"block_m_l1": 64, "store_block_m_l1": 32}),
                     ("64:16:128:6:3", {"block_m_l1": 64, "store_block_m_l1": 16}),
                     ("64:16:128:6:4", {"block_m_l1": 64, "store_block_m_l1": 16}),
                     ("64,32", {"block_m_l1": 64, "store_block_m_l1": 32}),
                     ("96:16:256:4:1", {"block_m_l1": 96, "store_block_m_l1": 16}),
                     ("128:32", {"block_m_l1": 128, "store_block_m_l1": 32})],
        "invalid": ["1", "15", "17", "100", "257", "-1", "abc", "64:100", "64:72",
                    "64:32:64", "64:32:128:1", "64:32:128:17", "64:32:128:6:5",
                    "64:32:128:6:2:1", "64:", ":32"],
    },
    "WEAVE_GEMM2_CONFIG": {
        "field": "block_m_l2",
        "values": [(v, {"block_m_l2": int(v)})
                   for v in ("0", "16", "32", "64", "80", "96", "128",
                             "192", "240", "256")]
                  + [("64:32:128:6:2", {"block_m_l2": 64, "store_block_m_l2": 32}),
                     ("64:16:128:6:3", {"block_m_l2": 64, "store_block_m_l2": 16}),
                     ("64:16:128:6:4", {"block_m_l2": 64, "store_block_m_l2": 16}),
                     ("64,32", {"block_m_l2": 64, "store_block_m_l2": 32}),
                     ("96:16:256:4:1", {"block_m_l2": 96, "store_block_m_l2": 16}),
                     ("128:32", {"block_m_l2": 128, "store_block_m_l2": 32})],
        "invalid": ["1", "15", "17", "100", "257", "-1", "abc", "64:100", "64:72",
                    "64:32:64", "64:32:128:1", "64:32:128:17", "64:32:128:6:5",
                    "64:32:128:6:2:1", "64:", ":32"],
    },
}

KNOB_CASES: Dict[str, Dict] = {k: v for k, v in ALL_KNOB_CASES.items() if k in PUBLIC_KNOBS}
INTERNAL_KNOB_CASES: Dict[str, Dict] = {k: v for k, v in ALL_KNOB_CASES.items() if k in RETIRED_INTERNAL}
INTERNAL_COMPAT_CASES: Dict[str, Dict] = {k: v for k, v in ALL_KNOB_CASES.items() if k in INTERNAL_COMPAT}
LEGACY_ALIAS_CASES: Dict[str, Dict] = {k: v for k, v in ALL_KNOB_CASES.items() if k in LEGACY_ALIASES}


def run_value_cases(binary: Path, env: str, case: Dict, tag: str) -> None:
    if True:  # (kept as a block so the original per-knob body is unchanged)
        for text, expected in case["values"]:
            proc = resolve(binary, [(env, text)])
            if proc.returncode != 0:
                show_failure(proc)
                check(False, f"{env}={text} was rejected (exit {proc.returncode})")
                continue
            try:
                data = last_json(proc.stdout)
            except AssertionError as exc:
                check(False, f"{env}={text}: {exc}")
                continue
            for field, value in expected.items():
                check(data.get(field) == value,
                      f"{env}={text} -> {field}={data.get(field)}, expected {value}")
        for text in case["invalid"]:
            proc = resolve(binary, [(env, text)])
            ok = proc.returncode == 3
            if ok:
                try:
                    ok = "error" in last_json(proc.stdout)
                except AssertionError:
                    ok = False
            if not ok:
                show_failure(proc)
            check(ok, f"{env}={text} must fail closed (exit 3 + JSON error)")
        print(f"[PASS] {tag} {env}: "
              f"{len(case['values'])} values, {len(case['invalid'])} rejections")


def run_knob_matrix(binary: Path) -> None:
    section("CLI --resolve matrix (14 public knobs)")
    check(len(PUBLIC_KNOBS) == 14 and len(set(PUBLIC_KNOBS)) == 14,
          "the public surface is exactly 14 distinct knobs")
    check(set(KNOB_CASES) == set(PUBLIC_KNOBS),
          "the Python matrix covers exactly the 14 public knobs")
    check(set(ALL_KNOB_CASES) == set(PUBLIC_KNOBS) | set(RETIRED_INTERNAL) | set(LEGACY_ALIASES) | set(INTERNAL_COMPAT),
          "every case belongs to a public knob, a legacy alias, an internal compat name or a retired internal pin")
    check(not (set(PUBLIC_KNOBS) & (set(RETIRED_INTERNAL) | set(LEGACY_ALIASES) | set(INTERNAL_COMPAT))),
          "no retired knob, legacy alias or internal compat name is public")
    for env in PUBLIC_KNOBS:
        run_value_cases(binary, env, KNOB_CASES[env], "public")

    section("CLI --resolve matrix (internal compat name WEAVE_ADAPT_GEMM_CONFIG, accepted but not public)")
    check(set(INTERNAL_COMPAT_CASES) == set(INTERNAL_COMPAT),
          "the Python matrix covers exactly the internal compat names")
    for env in INTERNAL_COMPAT:
        run_value_cases(binary, env, INTERNAL_COMPAT_CASES[env], "internal-compat")

    section("CLI --resolve matrix (3 legacy aliases, transparent)")
    for env, new in LEGACY_ALIASES.items():
        run_value_cases(binary, env, LEGACY_ALIAS_CASES[env], "legacy")
        # Every legacy value resolves exactly like the public spelling.
        for text, _ in LEGACY_ALIAS_CASES[env]["values"]:
            old_proc = resolve(binary, [(env, text)])
            new_proc = resolve(binary, [(new, text)])
            same = (old_proc.returncode == new_proc.returncode == 0 and
                    last_json(old_proc.stdout) == last_json(new_proc.stdout))
            check(same, f"{env}={text} resolves exactly like {new}={text}")
        # The public name outranks the legacy one when both are set.
        probe = {"WEAVE_ADAPT_BM": ("0", "1", "adapt_bm"),
                 "WEAVE_BLOCK_M_L1": ("64", "128", "block_m_l1"),
                 "WEAVE_BLOCK_M_L2": ("64", "128", "block_m_l2")}[env]
        both = resolve(binary, [(new, probe[0]), (env, probe[1])])
        check(both.returncode == 0 and last_json(both.stdout).get(probe[2]) == int(probe[0]),
              f"{new}={probe[0]} outranks {env}={probe[1]}")

    section("CLI --resolve matrix (6 retired knobs: internal pins still resolve)")
    check(set(INTERNAL_KNOB_CASES) == set(RETIRED_INTERNAL),
          "the Python matrix covers exactly the 6 retired internal pins")
    for env in RETIRED_INTERNAL:
        run_value_cases(binary, env, INTERNAL_KNOB_CASES[env], "internal")

    section("CLI --resolve cross-knob fail-closed combinations")
    rejected = [
        [("WEAVE_LOCAL_SCATTER_DEDUP", "1"), ("WEAVE_SCATTER_STAGING", "reg_2stage")],
        [("WEAVE_LOCAL_SCATTER_DEDUP", "1"), ("WEAVE_SCATTER_STAGING", "smem")],
        [("WEAVE_SCATTER_OWNER", "epilogue_only"), ("WEAVE_SCATTER_STAGING", "smem")],
        [("WEAVE_SCATTER_OWNER", "epilogue_only"), ("WEAVE_SCATTER_ACTIVE_SMS", "8")],
        [("WEAVE_TMEM_PIPELINE_MODE", "175")],
        # Epilogue-owned local dedup (D7 mode 2) excludes every D6 group.
        [("WEAVE_SCATTER_OWNER", "epilogue_only"), ("WEAVE_LOCAL_SCATTER_DEDUP", "1"),
         ("WEAVE_COMBINE_SYNC_CHUNK", "32")],
        [("WEAVE_SCATTER_OWNER", "epilogue_only"), ("WEAVE_LOCAL_SCATTER_DEDUP", "1"),
         ("WEAVE_EARLY_STREAM_REDUCE", "1")],
        [("WEAVE_SCATTER_OWNER", "epilogue_only"), ("WEAVE_LOCAL_SCATTER_DEDUP", "1"),
         ("WEAVE_REDUCE_WARPS", "4")],
        [("WEAVE_SCATTER_OWNER", "epilogue_only"), ("WEAVE_LOCAL_SCATTER_DEDUP", "1"),
         ("WEAVE_SCATTER_STAGING", "hbm_dedup")],
    ]
    for pairs in rejected:
        label = " + ".join(f"{k}={v}" for k, v in pairs)
        proc = resolve(binary, pairs, arch="h20" if pairs[-1][0] == "WEAVE_TMEM_PIPELINE_MODE" else "sm103")
        check(proc.returncode == 3, f"{label} must be rejected")
        if proc.returncode != 3:
            show_failure(proc)
    # D7 mode 2 is implemented by the B300/SM100 FP8xFP4 kernel only.
    for arch in ("h20", "mi308x"):
        pairs = [("WEAVE_SCATTER_OWNER", "epilogue_only"), ("WEAVE_LOCAL_SCATTER_DEDUP", "1")]
        proc = resolve(binary, pairs, arch=arch)
        check(proc.returncode == 3,
              f"SCATTER_OWNER=epilogue_only + LOCAL_SCATTER_DEDUP=1 must be rejected on {arch}")
        if proc.returncode != 3:
            show_failure(proc)

    accepted = [
        ([("WEAVE_LOCAL_SCATTER_DEDUP", "1"), ("WEAVE_SCATTER_STAGING", "hbm_dedup")],
         "sm103", {"local_scatter_dedup": 1, "scatter_staging": 2, "scatter_owner": 1}),
        ([("WEAVE_COMBINE_SYNC_CHUNK", "32"), ("WEAVE_LOCAL_SCATTER_DEDUP", "1")],
         "sm103", {"combine_sync_chunk": 32, "local_scatter_dedup": 1,
                   "scatter_staging": 2, "scatter_owner": 1}),
        ([("WEAVE_COMBINE_SYNC_CHUNK", "32"), ("WEAVE_LOCAL_SCATTER_DEDUP", "1")],
         "h20", {"combine_sync_chunk": 32, "local_scatter_dedup": 1,
                 "scatter_staging": 2, "scatter_owner": 1}),
        ([("WEAVE_SCATTER_STAGING", "smem")],
         "sm103", {"scatter_staging": 1, "scatter_owner": 1}),
        ([("WEAVE_SCATTER_OWNER", "epilogue_only"), ("WEAVE_LOCAL_SCATTER_DEDUP", "1")],
         "sm103", {"local_scatter_dedup": 1, "scatter_staging": 0, "scatter_owner": 0}),
        ([("WEAVE_SCATTER_OWNER", "epilogue_only"), ("WEAVE_LOCAL_SCATTER_DEDUP", "1"),
          ("WEAVE_SCATTER_STAGING", "reg_2stage")],
         "sm103", {"local_scatter_dedup": 1, "scatter_staging": 0, "scatter_owner": 0}),
        ([("WEAVE_SCATTER_OWNER", "comm_only"), ("WEAVE_LOCAL_SCATTER_DEDUP", "1")],
         "sm103", {"local_scatter_dedup": 1, "scatter_staging": 2, "scatter_owner": 1}),
    ]
    for pairs, arch, expected in accepted:
        label = " + ".join(f"{k}={v}" for k, v in pairs) + f" [{arch}]"
        proc = resolve(binary, pairs, arch=arch)
        if proc.returncode != 0:
            show_failure(proc)
            check(False, f"{label} must be accepted")
            continue
        data = last_json(proc.stdout)
        for field, value in expected.items():
            check(data.get(field) == value,
                  f"{label} -> {field}={data.get(field)}, expected {value}")

    proc = resolve(binary, [("WEAVE_COMBINE_SYNC_CHUNK", "32")], arch="h20")
    check(proc.returncode == 3,
          "COMBINE_SYNC_CHUNK=32 without LOCAL_SCATTER_DEDUP must be rejected on H20")


def run_precision_backend_matrix(binary: Path) -> None:
    """A valid WEAVE_PRECISION_MODE never overrides the launched backend."""
    section("CLI --resolve WEAVE_PRECISION_MODE x launched backend")
    backends = {"fp8xfp4": 0, "fp4xfp4": 1, "fp8xfp8": 2, "bf16": 3}
    selectors = ("fp8xfp4", "nvfp4", "fp8", "bf16xbf16", "0", "3", "auto")
    for arch in ("sm103", "h20", "mi308x"):
        for prec, code in backends.items():
            for text in selectors:
                proc = resolve(binary, [("WEAVE_PRECISION_MODE", text)],
                               arch=arch, prec=prec)
                if proc.returncode != 0:
                    show_failure(proc)
                    check(False, f"{arch}/{prec}: WEAVE_PRECISION_MODE={text} rejected")
                    continue
                data = last_json(proc.stdout)
                check(data.get("precision_mode") == code,
                      f"{arch}/{prec}: WEAVE_PRECISION_MODE={text} -> "
                      f"precision_mode={data.get('precision_mode')}, expected {code}")
    print(f"[PASS] WEAVE_PRECISION_MODE backend matrix: "
          f"3 arches x {len(backends)} backends x {len(selectors)} selectors")
