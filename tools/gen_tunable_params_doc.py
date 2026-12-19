#!/usr/bin/env python3
"""Generate the machine-verified tunable-parameter reference.

The schema lives in weave_moe/mega/knobs.py. Each entry names a host parse
needle and a kernel consumption needle; this generator resolves both to the
current line numbers and writes:

  * docs/TUNABLE_PARAMETERS.md
  * the compact parameter section of README.md and README_zh.md

Run from the repository root:

    python tools/gen_tunable_params_doc.py           # regenerate the three files
    python tools/gen_tunable_params_doc.py --check   # exit 1 if any file is stale
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "weave_moe" / "mega" / "knobs.py"

CATEGORY_ZH = {"Spatial": "空间", "Temporal": "时间", "Implementation": "实现"}

HEADERS_FULL_EN = [
    "Parameter", "Category", "Accepted values",
    "Default", "Mechanism", "Host parse", "Kernel consumption",
]

HEADERS_COMPACT_EN = [
    "Parameter", "Category", "Values (`0` = auto)", "Mechanism",
    "Code (`host` / `kernel`)",
]
HEADERS_COMPACT_ZH = [
    "参数", "分类", "取值（`0` = 自动）", "作用机制",
    "代码位置（`Host` / `Kernel`）",
]


def load_schema():
    spec = importlib.util.spec_from_file_location("weave_knob_schema", SCHEMA_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def resolve(rel: str, needle: str) -> str:
    path = ROOT / rel
    if not path.exists():
        raise SystemExit(f"missing file: {rel}")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for idx, line in enumerate(lines, 1):
        if needle in line:
            return f"{rel}:{idx}"
    raise SystemExit(f"needle not found in {rel}: {needle!r}")


def row_full(knob) -> str:
    host = resolve(knob.host_file, knob.host_needle)
    kernel = resolve(knob.kernel_file, knob.kernel_needle)
    cells = [
        f"`{knob.name}`", knob.category, knob.values, knob.default,
        knob.mechanism, f"`{host}`", f"`{kernel}`",
    ]
    return "| " + " | ".join(cells) + " |"


def row_compact(knob, lang: str) -> str:
    host = resolve(knob.host_file, knob.host_needle)
    kernel = resolve(knob.kernel_file, knob.kernel_needle)
    if lang == "zh":
        cells = [
            f"`{knob.name}`", CATEGORY_ZH[knob.category], knob.compact_values_zh,
            knob.compact_mech_zh, f"`{host}` / `{kernel}`",
        ]
    else:
        cells = [
            f"`{knob.name}`", knob.category, knob.compact_values_en,
            knob.compact_mech_en, f"`{host}` / `{kernel}`",
        ]
    return "| " + " | ".join(cells) + " |"


def table_full(knobs) -> str:
    out = [
        "| " + " | ".join(HEADERS_FULL_EN) + " |",
        "|" + "|".join(["---"] * len(HEADERS_FULL_EN)) + "|",
    ]
    for knob in knobs:
        out.append(row_full(knob))
    return "\n".join(out)


def table_compact(knobs, lang: str) -> str:
    headers = HEADERS_COMPACT_ZH if lang == "zh" else HEADERS_COMPACT_EN
    out = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for knob in knobs:
        out.append(row_compact(knob, lang))
    return "\n".join(out)


def parameter_section(schema, lang: str) -> str:
    groups = {c: [k for k in schema.KNOBS if k.category == c] for c in schema.CATEGORIES}
    if lang == "zh":
        intro = (
            "Weave 通过统一的 **14 个参数（空间 5 / 时间 3 / 实现 6）** 控制跨卡、跨 SM/CU、单 SM/CU 内配比，以及时间角色切换与四算子独立实现。"
            "未设置任何 `WEAVE_*` 调参变量且未显式传入 `WeaveConfig` 时，`RuntimeSelector` 会依据内置或本机标定 profile 与周期批量提取的路由特征，为 `fp8xfp4`、`fp4xfp4`、`fp8xfp8` 与 `bf16` 自动确定参数；"
            "启动前设置任何 `WEAVE_*` 调参变量或传入 `config=WeaveConfig(...)` 都会切换到显式配置。"
            "完整说明见 [docs/TUNABLE_PARAMETERS.md](docs/TUNABLE_PARAMETERS.md) 与 [docs/cost-model.md](docs/cost-model.md)。\n"
        )
        headings = {
            "Spatial": "### 空间维度（Spatial）",
            "Temporal": "### 时间维度（Temporal）",
            "Implementation": "### 单算子实现维度（Implementation）",
        }
    else:
        intro = (
            "Weave exposes **14 unified parameters across 3 axes** (Spatial 5 / Temporal 3 / Implementation 6) covering cross-SM/CU and intra-SM/CU partitioning, dynamic temporal role transitions, and independent per-operator configurations. "
            "With no startup `WEAVE_*` tuning override and no explicit `config=WeaveConfig(...)`, `RuntimeSelector` resolves unset parameters (`0` / `auto`) from the bundled or calibrated profile and periodically batched routing features across `fp8xfp4`, `fp4xfp4`, `fp8xfp8`, and `bf16`. "
            "See [docs/TUNABLE_PARAMETERS.md](docs/TUNABLE_PARAMETERS.md) and [docs/cost-model.md](docs/cost-model.md).\n"
        )
        headings = {
            "Spatial": "### Spatial",
            "Temporal": "### Temporal",
            "Implementation": "### Implementation",
        }
    parts = [intro]
    for category in schema.CATEGORIES:
        parts.append(headings[category] + "\n")
        parts.append(table_compact(groups[category], lang))
        parts.append("")
    return "\n".join(parts)


def render_sm103_effects() -> str:
    """Measured per-knob effects on SM103 (`B300`, EP4, fp8xfp4), from the full-knob
    offline sweep (3 models x S{1024,16384} x {uniform, concentrated, zipf:1.5},
    3-round palindromic windows, cos>0.99 gate). Rows use short knob names so the
    14-row parameter contract above is unchanged."""
    rows = [
        ("DISPATCH_ACTIVE_SMS",
         "D in {32..128} vs all 148 SMs: best -6.4% (minimax-m3, S=16384, zipf:1.5, D=128), -3.8% (qwen3.8-2.4t, D=96/128); never helps qwen3.5-35b (best +0.06%); small D is catastrophic (+911% at D=32).",
         "L1 variants (D=96/128 on large tiles); the L0 ingress curve B_in(D) plateaus above ~96 SMs."),
        ("SCATTER_ACTIVE_SMS",
         "Only consumed under comm_only + hbm staging; that staging itself is +87%..+787% slower, so throttling it never recovers the loss (best -3.4% vs the hbm base, still far above the reg default).",
         "Fixed at default (measured never beneficial)."),
        ("DISPATCH_WARPS",
         "8 warps deadlocks the SM103 fp8xfp4 kernel (4 independent isolated probes, rc=124); 4 warps is the only working value.",
         "Architecture-fixed at 4 (L0)."),
        ("SCATTER_WARPS",
         "On SM103 the comm warps are shared with dispatch: setting both knobs to different values asserts; 8 warps deadlocks like DISPATCH_WARPS.",
         "Architecture-fixed at default (L0)."),
        ("CU_WAVE_SPLIT",
         "Parsed by the host but never consumed by any SM103 kernel (0 references): a pure no-op on this platform.",
         "None on SM103 (cleanup candidate)."),
        ("V_HEAD",
         "Best -0.71% (qwen3.8-2.4t, S=16384, zipf:1.5, V=1); all other cells neutral-to-worse (up to +74.5% at V=32). Below the 2% significance bar everywhere.",
         "Runtime default 0; not a cost-model variant."),
        ("READY_GROUP_SIZE",
         "SM103 token-drop correctness bug when >0: excluded from the candidate set; sweep data taken before the exclusion is invalid.",
         "Blocked until the kernel fix lands."),
        ("SCATTER_OWNER",
         "comm_only is always slower on SM103: +0.7%..+49% with smem staging, +41%..+787% with hbm staging, across all 18 cells.",
         "Fixed epilogue_only (measured)."),
        ("PRECISION_MODE",
         "Backend dispatch switch (fp8xfp4 / fp4xfp4 / bf16), not a performance tuning knob within one backend.",
         "Caller/backend choice."),
        ("GEMM1_CONFIG / GEMM2_CONFIG",
         "BM ladder dominates. STORE_BM / BK / EPI / STAGES subfields give up to -5.7% on bm192/bm240 "
         "(qwen3.8-2.4t / minimax-m3, S=16384). Decoupled BM1!=BM2 measured -7%..-14% on qwen3.5-35b "
         "S=16384 but is EXCLUDED from the candidate set pending a correctness fix (it deadlocks / "
         "loses accuracy on minimax-m3); that data is retained separately, marked pending-fix.",
         "L1 variants (BM ladder + store/subfield combos); decoupled blocked until fixed."),
        ("REG_PULL_BYTES",
         "q in {1024,2048,4096} (must divide the token row): -2.0%..-9.5% at S=16384 (qwen3.8-2.4t / minimax-m3), -2.4% on qwen3.5-35b S=1024 zipf:1.5, but +2.7%..+4.1% on qwen3.5-35b S=1024 uniform/concentrated.",
         "L1 variants; L0 derives the legal chunk from the per-warp pull bandwidth curve."),
        ("DEDUP_MODE",
         "Strong routing dependence: qwen3.5-35b S=16384 concentrated -13.5%, uniform -3.5%, zipf:1.5 +0.8%; "
         "S=1024 +19%..+24% worse; qwen3.8-2.4t / minimax-m3 always worse (+3%..+26%). "
         "The 24-cell validation isolates the driver: the gain needs the rank's rows spread evenly "
         "over its experts (hottest-expert share <=0.06 -> 0.82x at S=16384 concentrated) and turns "
         "into a 10-27% loss once one expert dominates (share >=0.17: 1.12x at S=16384 zipf:1.0, "
         "1.27x at S=8192 zipf:1.5). Rank imbalance alone is not the driver - synthetic hot-rank "
         "points at 2x/3x mean load with even expert spread still show dedup winning (0.74-0.92x).",
         "Measured, held at default 0: the runtime feature matrix has no hottest-expert column on SM103, so "
         "no non-negative coefficient on (experts, k_tiles, rows, r_in, u_in) separates the two "
         "regimes; shipping it gave 30.3% max regret. Evidence and the follow-up feature are in "
         "results/costmodel/knobs_b300/README.md."),
        ("SCATTER_STAGING",
         "reg (default) is fastest everywhere; smem +0.7%..+49%, hbm +41%..+787% (see SCATTER_OWNER).",
         "Fixed reg (measured)."),
    ]
    out = [
        "\n## 8. SM103 measured knob effects (`B300`, EP4)\n",
        "Full-knob offline sweep on `B300` (SM103, 148 SMs, EP4, fp8xfp4): "
        "qwen3.8-2.4t / qwen3.5-35b / minimax-m3, S in {1024, 16384}, routing in "
        "{uniform, concentrated, zipf:1.5}; each knob swept over all legal values against the "
        "cell's best BM baseline in same-window palindromic 3-round medians with a cos>0.99 gate. "
        "Delta ranges below are (best, worst) over the 18 cells; negative = faster. "
        "Activation locations are the Host parse / Kernel consumption columns above. "
        "Summary table: `results/costmodel/knobs_b300/knob_delta_summary.txt`.\n",
        "| Knob (short name) | Measured effect (18 cells) | Decided by |",
        "|---|---|---|",
    ]
    for name, effect, owner in rows:
        out.append(f"| {name} | {effect} | {owner} |")
    out.append("")
    return "\n".join(out)


def render_sm103_validation() -> str:
    """Section 9: the shipped B300 variant set and its measured validation on two disjoint grids."""
    path = ROOT / "results" / "costmodel" / "knobs_b300" / "validation_summary.json"
    out = ["## 9. SM103 cost-model variant set and validation (`B300`, EP4)\n"]
    if not path.is_file():
        out.append("Validation pending: run `tools/analyze_val_knobs_b300.py --json "
                   "results/costmodel/knobs_b300/validation_summary.json` after the bench.\n")
        return "\n".join(out)
    doc = json.loads(path.read_text(encoding="utf-8"))
    out.append(
        "The candidate set is the BM ladder (`bm16..bm256`) plus the L0-derived register-pull rungs "
        "and the measured extended-oracle knob combinations (`BLACKWELL_KNOB_COMBOS` in "
        "`weave_moe/mega/costmodel_calibrate.py`). Decoupled tiles (`BM1 != BM2`), 8-warp dispatch/"
        "scatter and `READY_GROUP_SIZE > 0` are excluded platform-wide until the correctness fixes "
        "land; `SCATTER_OWNER/STAGING/ACTIVE_SMS`, `V_HEAD` and `CU_WAVE_SPLIT` stay at their "
        "defaults because the sweep measured them neutral or worse (section 8). `DEDUP_MODE=1` is "
        "measured but held at 0: its win/loss regimes are separated by hottest-expert concentration, "
        "which the SM103 calibration design does not isolate (section 8 and "
        "`results/costmodel/knobs_b300/README.md`).\n")
    out.append(
        "Calibration uses synthetic roofline points only (`method.points[].kind` in "
        "{grid, comm, concentrated, hotrank}). The `hotrank` points are constructed directly "
        "(`costmodel.grid_topk_hotrank`): every token sends `k_hot` of its K slots to one rank, so "
        "that rank carries 2x and ~3x the mean row count while each token's K experts stay distinct. "
        "Without them every calibration point sits at exactly 1.0x mean load and the fit never sees "
        "the imbalanced regime a skewed routing produces. The cost form carries a non-negative "
        "`imbal_us * max(0, rows - mean_rows)` term for knobs whose exposure grows with rank "
        "imbalance; it is fitted, not assumed, and is 0 for variants that do not need it. "
        "Validation runs on two disjoint grids; the holdout grid is the pass/fail criterion and "
        "none of its routings appear in calibration.\n")
    out.append("| Model | holdout 9 cells: geomean / max regret / vs compiled default / vs W3 | "
               "reference 24 cells: geomean / max regret / vs compiled default / vs W3 |")
    out.append("|---|---|---|")
    for m, d in (doc.get("grids", {}).get("hold9", {}).get("per_model", {}) or {}).items():
        h = d.get("summary", {})
        r = (doc.get("grids", {}).get("ref24", {}).get("per_model", {}) or {}).get(m, {}).get("summary", {})

        def fmt(s):
            if not s.get("n"):
                return "pending"
            return (f"{s['geomean_model_over_oracle']:.5f} / {s['max_regret_pct']:.2f}% / "
                    f"{s['geomean_model_over_cd']:.5f} / {s['w3_speedup']:.4f}x")
        out.append(f"| {m} | {fmt(h)} | {fmt(r)} |")
    for grid, label in (("hold9", "Holdout (9 cells/model)"), ("ref24", "Reference (24 cells/model)")):
        o = doc.get("grids", {}).get(grid, {}).get("overall", {})
        if o.get("n"):
            out.append(f"\n{label} overall: n={o['n']}, geomean={o['geomean_model_over_oracle']:.5f}, "
                       f"max regret={o['max_regret_pct']:.2f}%, geomean vs compiled default="
                       f"{o['geomean_model_over_cd']:.5f} (cells slower than default: "
                       f"{o['n_slower_than_cd']}), speedup vs W3 selection={o['w3_speedup']:.4f}x, "
                       f"oracle-pick fraction={o['oracle_pick_frac']:.3f}, min cos={o['min_cos']:.6f}.")
    out.append("\nSummary metrics: `results/costmodel/knobs_b300/validation_summary.json` "
               "(recomputed independently of the bench by `tools/analyze_val_knobs_b300.py`); "
               "bundled L1 operator profiles live in `weave_moe/mega/profiles/`.\n")
    return "\n".join(out)


def render_h20_effects() -> str:
    """Section 10: H20 (SM90, fp8xfp8, EP8) measured knob effects and cost-model integration."""
    rows = [
        ("DISPATCH_ACTIVE_SMS", "`sm90_mega_moe.hpp`", "`sm90_fp8_mega_moe.cuh`",
         "`0`=all 78 SM, `1..78`", "99.4%",
         "L0 rule `HwProfile.dispatch_active_sms` + L1 variants (`d16`/`d48`/`d64`) + runtime pick"),
        ("SCATTER_ACTIVE_SMS", "`sm90_mega_moe.hpp`", "`sm90_fp8_mega_moe.cuh`",
         "`0`=all, `1..78` (only `comm_only`+`hbm`)", "23.4%",
         "L1 variant (`k64`) + runtime pick"),
        ("DISPATCH_WARPS", "`sm90_mega_moe.hpp`", "`sm90_fp8_mega_moe.cuh`",
         "`0`=auto, `4`, `8`", "12.6%",
         "L1 variant (`dw8`) + runtime pick"),
        ("SCATTER_WARPS", "`sm90_mega_moe.hpp`", "`sm90_fp8_mega_moe.cuh`",
         "`0`=auto, `4`, `8` (`comm_only`+`smem`)", "13.7%",
         "L1 variant (`sw8`) + runtime pick"),
        ("CU_WAVE_SPLIT", "`sm90_mega_moe.hpp`", "`sm90_fp8_mega_moe.cuh`",
         "`0`=auto, `7-W`/`5-E`/`6-E` (fused `GEMM1==GEMM2` only)", "72.3%",
         "L1 variants (`ws6_16`/`ws7_8`/`ws7_16`/`ws7_32`) + runtime pick"),
        ("V_HEAD", "`sm90_mega_moe.hpp`", "`sm90_fp8_mega_moe.cuh`",
         "`0`=auto, `1..65536`", "19.9%",
         "L1 variants (`vh1`/`64`/`256`/`512`/`780`/`1559`/`4096`) + runtime pick"),
        ("SCATTER_OWNER", "`sm90_mega_moe.hpp`", "`sm90_fp8_mega_moe.cuh`",
         "`epilogue_only`, `comm_only`", "(with staging)",
         "L1 variants (`comm`/`hbm`/`epi`) + runtime pick"),
        ("SCATTER_STAGING", "`sm90_mega_moe.hpp`", "`sm90_fp8_mega_moe.cuh`",
         "`reg`, `smem`, `hbm`", "834%",
         "L1 variants + runtime pick"),
        ("GEMM1_CONFIG / GEMM2_CONFIG", "`sm90_mega_moe.hpp`", "`sm90_fp8_mega_moe.cuh`",
         "host-legal bare `BM` in `{8,16,32,64,96,128,192}` (`l1_bm`/`l2_bm` `one_of`); "
         "calibrated ladder is the subset `{16,32,64,128}`", "(BM ladder)",
         "L1 BM ladder (`h32`/`h32x64`/`h64`/`h128`/`h_split`) + runtime pick"),
        ("REG_PULL_BYTES", "`sm90_mega_moe.hpp`", "`sm90_fp8_mega_moe.cuh`",
         "unset/`0`/`1024`/`2048`/`4096` (must divide token row)", "5.8%",
         "L0 rule `HwProfile.reg_pull_bytes` + L1 variants (`rp0`/`rp2048`/`rp4096`)"),
        ("DEDUP_MODE", "`sm90_mega_moe.hpp`", "`sm90_fp8_mega_moe.cuh`",
         "`0`, `1`", "3.7%",
         "L1 variants (`dd0`); routing dependence captured by `dup_us`"),
        ("READY_GROUP_SIZE", "emitted in `sm90_mega_moe.hpp`", "**0 reads** in `sm90_fp8_mega_moe.cuh`",
         "`0/1/2/4/8/16` (host)", "<=0.2% (no-op)",
         "Not consumed on H20 — excluded from candidate set"),
        ("PRECISION_MODE", "`weave_knob_config.hpp`", "`weave_cost_model.cuh`",
         "hardware-fixed `fp8xfp8` on H20", "n/a",
         "Fixed by hardware (not tunable on H20)"),
    ]
    out = [
        "## 10. H20 (SM90, `fp8xfp8`, EP8) — measured knob effects and cost-model integration\n",
        "On H20 the fused MegaMoE kernel is `weave_moe/include/deep_gemm/impls/sm90_fp8_mega_moe.cuh` "
        "and the host heuristic is `csrc/jit_kernels/heuristics/sm90_mega_moe.hpp`. The table below "
        "summarizes the largest single-knob `|delta|` measured by the EP8 sweep "
        "(`scripts/h20_knobs_sweep.py`, 3 models x {S=1024,16384} x {uniform,concentrated,zipf:1.5}, "
        "palindromic 3-round medians, `min_cos >= 0.9996`, summary `results/costmodel/knobs_h20/knob_delta_summary.txt`) "
        "and who decides each value at run time.\n",
        "| Knob (short name) | H20 host | H20 kernel | Legal values | max |delta| EP8 | Decided by |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    out.append(
        "\n**Cost-model integration.** All consumed knobs above enter the L1 candidate set "
        "`costmodel_calibrate.py:variants_roofline(family=\"hopper\", ep>1)` — `h_split`, the 5-rung BM "
        "ladder (`h16`, `h32`, `h32x64`, `h64`, `h128`) and 17 measured extended-oracle knob combinations, "
        "23 candidates. The shipped manifest `results/costmodel/knobs_h20/variants_h20_ep8.json` holds "
        "the 22 measured variants: `h16` is enumerated and passes the static legality gate but has no "
        "measured receipt, so no bundled profile can select it until a recalibration measures it. "
        "The non-negative roofline fit "
        "(`costmodel.py:fit_roofline_group`) fits per-routing coefficients (`tau`, `gamma`, `psi`, `dup`, "
        "`hot`, `overlap_inv_p`); `selector.RuntimeSelector` picks the predicted-argmin variant per step. "
        "`h_split` (`env={}`) stays in the set as the compiled-default fallback. `READY_GROUP_SIZE` is "
        "excluded (no-op on H20).\n"
    )
    return "\n".join(out)


def render_mi308x_effects() -> str:
    """Section 11: MI308X (CDNA3, fp8xfp8, EP8) measured knob surface and cost-model integration."""
    rows = [
        ("ADAPT_BM", "`direct_gather_and_greedy_tiles.hpp`", "`0` (fixed BM64), `1` (greedy adaptive)", "11.52%", "-8.93%",
         "L1 variant (`f64*` = 0, `auto*` = 1)"),
        ("GEMM1_CONFIG", "`megamoe_amd_ep8.hip`", "`0,16,32,64,128` (upper cap)", "98.04%", "-10.99%",
         "L1 variant (`a16`/`a32`/`a64`)"),
        ("GEMM2_CONFIG", "`megamoe_amd_ep8.hip`", "`0,16,32,64,128` (non-zero disables `bn256`)", "72.23%", "-10.10%",
         "L1 variant (`f64*`/`auto*` keep `0`)"),
        ("BN2_MODE", "`megamoe_amd_ep8.hip`", "`0` (auto), `64`, `128`", "154.53%", "-10.81%",
         "L1 variant (`+sm0`, `+bn2` force `128`)"),
        ("S2_NGROUP_MODE", "`megamoe_amd_ep8.hip`", "`0` (auto), `1`, `2`, `4`", "28.67%", "-10.87%",
         "L1 variant (`+sm0`, `+bn2` force `4`)"),
        ("CU_WAVE_SPLIT", "`megamoe_amd_ep8.hip`", "`0/auto`, `0-8`, `4-4`, `8-0`", "36.29%", "-16.07%",
         "L1 variant (`auto+bn2`, `auto+w0-8`, `f64+w0-8` use `0-8`)"),
        ("SM0_STREAM_SCHED", "`megamoe_amd_ep8.hip`", "`0`, `1`", "13.14%", "-13.14%",
         "L1 variant (`f64+sm0*`, `auto+sm0`)"),
        ("DISPATCH_ACTIVE_SMS", "`megamoe_amd_ep8.hip`", "`0` (all 80 CUs) or `1..80`", "205.22%", "-19.60%",
         "L0 rule `HwProfile.dispatch_active_sms(4)` = 16 CUs; `48` in `auto+bn2`/`auto+w0-8`/`f64+w0-8`"),
        ("SCATTER_ACTIVE_SMS", "`megamoe_amd_ep8.hip`", "`0` (all 80 CUs) or `1..80`", "635.76%", "-20.67%",
         "L0/L1 rule `sm_fraction(0.8, hw)` = 64 CUs in `f64+sm0+d16` and `auto+sm0`"),
        ("V_HEAD", "`weave_comm_4wave.hpp`", "`0/auto` (=64) or `1..63`", "29.88%", "-19.92%",
         "L1 variant (`auto+bn2` uses `8`)"),
        ("SCATTER_OWNER", "`megamoe_amd_ep8.hip`", "unset (8-wave mixed), `epilogue_only`, `comm_only`", "8.42%", "-8.07%",
         "L1 variant (`auto+bn2` uses `epilogue_only`)"),
        ("DEDUP_MODE", "`weave_comm_4wave.hpp`", "`0`, `1`", "22.78%", "-3.15%",
         "Static L0 rule: always `1`"),
    ]
    out = [
        "## 11. MI308X (CDNA3, `fp8xfp8`, EP8) — measured knob surface and cost-model integration\n",
        "Measured on 8x MI308X (`gfx942`, ROCm 7.2), EP8, `fp8xfp8`, over 3 models "
        "(`qwen3.8-2.4t`, `minimax-m3`, `qwen3.5-35b`) x `S in {1024, 16384}` x "
        "`{uniform, concentrated, zipf:1.5}` (18 cells): 630 representative-ladder points plus "
        "3978 full-domain points across `DISPATCH_ACTIVE_SMS` (`1..79`), `SCATTER_ACTIVE_SMS` (`1..79`), "
        "and `V_HEAD` (`1..63`), with `min cos = 0.999998` and 0 device errors. Summary reports: "
        "`results/costmodel/knobs_amd/{knob_delta_summary.txt,step9_hold_report.json,step9_val_report.json}`.\n",
        "| Knob (short name) | Kernel site | Legal values | max |delta| | best delta | Decided by |",
        "|---|---|---|---:|---:|---|",
    ]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    out.append(
        "\n`DISPATCH_WARPS`, `SCATTER_WARPS`, `READY_GROUP_SIZE`, `REG_PULL_BYTES`, and "
        "`SCATTER_STAGING` are forwarded by `build_one.sh` but have zero reads in the EP8 kernel "
        "(they apply to the EP16 kernel only); `PRECISION_MODE` is fixed at `fp8xfp8` on EP8.\n\n"
        "**Cost-model integration.** Coordinate descent yielded a 10-variant candidate "
        "set (`a16`, `a32`, `a64`, `f64`, `f64+sm0`, `f64+sm0+d16`, `auto`, `auto+sm0`, `auto+bn2`, "
        "`auto+w0-8`) in `costmodel_calibrate.py:variants_roofline(family=\"cdna3\", ep=8)`. "
        "A real-route pinned ablation on 8x MI308X (`qwen3.8-2.4t`, `S in {16, 128, 1024}`, "
        "8 arms, FP64 `cos >= 0.999997` on all 24) then added an eleventh, `f64+w0-8` "
        "(`ADAPT_BM=0` + `CU_WAVE_SPLIT=0-8` + `DISPATCH_ACTIVE_SMS=48`): it measured "
        "537.4 / 998.8 / 1718.2 us against `auto`'s 587.7 / 1022.7 / 1806.5 us, i.e. the "
        "fixed-BM=64 tile shape paired with all eight compute waves wins at small and mid S "
        "where `t_local < 8` otherwise keeps waves 4..7 out of the GEMM. "
        "Re-running coordinate descent over the complete integer domains of the three integer "
        "knobs (9 passes, `min cos = 0.999998`, 0 device errors) adds only **0.63%** over the "
        "representative-ladder oracle (`1.07559x` vs `1.06671x` over BM-only, `1.02428x` vs "
        "`1.01131x` over `compiled_default`), while the descent incumbent itself (`0.99804x`) is "
        "not reliably faster than `compiled_default` due to local optima; hence the deployed "
        "candidate set remains this curated set (10 descent variants + `f64+w0-8`). "
        "**Receipt coverage:** `1.06671x` and `1.01131x` are the geomeans of "
        "`speedup_vs_w3_oracle` / `speedup_vs_compiled_default` over the 18 descent cells "
        "projected verbatim into `results/costmodel/knobs_amd/knob_surface_summary.json` "
        "(`coord_descent.cells`; the raw `coord_descent.json` is not shipped and its sha256 is "
        "recorded in that file's `sources`), and are checked by "
        "`scripts/verify_docs_numbers.py`. The full-domain figures `1.07559x`, `1.02428x`, "
        "`0.99804x` and the `0.63%` difference have **no shipped receipt**; they are recorded "
        "from that run and cannot be recomputed from a clean clone. "
        "**Validation outcome:** the shipped `step9_hold_report.json` / `step9_val_report.json` "
        "both record `all_pass: false` for all 6 models -- the Spearman gate fails everywhere and "
        "single-cell regret reaches 9.35% (holdout) / 17.69% (reference). No model is slower than "
        "`compiled_default` on geomean. See "
        "[benchmarks.md](benchmarks.md#mi308x-ep8-cost-model-validation-does-not-pass-the-published-gates). "
        "Adaptive candidates (`adaptive_plan=True`) are scored on the kernel's exact greedy tile plan "
        "(`costmodel.greedy_plan_counts` -> `plan_tiles`, `plan_pad`), fixed-BM candidates optionally "
        "bill last-wave quantization (`Variant.tile_workers`), and `costmodel.calibrate_switch_margins` "
        "+ `guarded_order` enforce the calibration-derived comparison-uncertainty switching guard "
        "against compiled default `auto`.\n"
    )
    return "\n".join(out)


def render_docs(schema) -> str:
    groups = {c: [k for k in schema.KNOBS if k.category == c] for c in schema.CATEGORIES}
    parts = [
        "# Weave Tunable Parameters Reference\n",
        "Weave exposes one unified **14-knob surface across 3 orthogonal axes** "
        "(Spatial 5, Temporal 3, Implementation 6) shared across NVIDIA SM100/SM103, NVIDIA H20, and AMD MI308X. "
        "When left at `0` (`auto`), parameters are chosen automatically by the offline hardware profile and online routing-adaptive cost model "
        "(see [AUTOTUNE_AND_TUNING_GUIDE.md](AUTOTUNE_AND_TUNING_GUIDE.md)).\n",
    ]
    for title, category in (
        ("1. Spatial scheduling (5 knobs)", "Spatial"),
        ("2. Temporal scheduling (3 knobs)", "Temporal"),
        ("3. Independent operator implementation (6 knobs)", "Implementation"),
    ):
        parts.append(f"## {title}\n")
        parts.append(table_full(groups[category]))
        parts.append("")
    parts.append("## 4. Coupled per-operator pipelines and built-in handoffs\n")
    parts.append(
        "Selecting `WEAVE_GEMM1_CONFIG` or `WEAVE_GEMM2_CONFIG` (either automatically from `(M_expected, N, K)` at `0`, "
        "or via an explicit tuple `BM[:STORE_BM[:BK[:STAGES[:EPI]]]]`) locks the paired `(blockM, blockN, blockK, mainloop_stages)` "
        "and multi-stage epilogue register pipeline (`EPI = 0..4`) for each GEMM independently. "
        "Cross-stage tile arrival counters (`Dispatch -> GEMM1`), intermediate tile-ready bitmaps/rings (`GEMM1 -> GEMM2`), "
        "multi-stage `reg` / `smem` / `hbm` scatter handoffs, and per-token (`k/k`) acquire-ready all-warp Combine reduction "
        "are always enabled.\n"
    )
    parts.append("## 5. Hardware support summary\n")
    parts.append(
        "| Parameter group | SM103 (`fp8xfp4`) | SM103 (`fp4xfp4` / `bf16`) | H20 (`fp8`) | MI308X (`fp8` EP8) | MI308X (`fp8` EP16) |\n"
        "|---|---|---|---|---|---|\n"
        "| Spatial: `DISPATCH_ACTIVE_SMS` | yes | yes | yes | yes | yes |\n"
        "| Spatial: `SCATTER_ACTIVE_SMS` | yes (`hbm` mode) | no | yes | yes | yes |\n"
        "| Spatial: `DISPATCH_WARPS` | yes | yes | yes | no | yes (Path-B) |\n"
        "| Spatial: `SCATTER_WARPS` | yes | no | yes | no | yes (Path-B) |\n"
        "| Spatial: `CU_WAVE_SPLIT` | no (parsed no-op) | no (parsed no-op) | yes (task-queue lag) | yes (`0-8` / `4-4` / `8-0`) | yes (`0-8` / `4-4` / `8-0`) |\n"
        "| Temporal: `V_HEAD` | yes (rounds, `0`=off) | yes (tokens, `0`=auto) | yes (tokens, `0`=auto) | yes (claim batch) | yes (Pass-0 pct) |\n"
        "| Temporal: `READY_GROUP_SIZE` | yes (`shared=0`) | no | yes (`group_m` swizzle) | no | yes (Path-B claim) |\n"
        "| Temporal: `SCATTER_OWNER` | yes | no | yes | yes | yes |\n"
        "| Implementation: `PRECISION_MODE` | yes (`0`) | yes (`1` / `3`) | validated (`2`) | validated (`2`) | validated (`2`) |\n"
        "| Implementation: `GEMM1_CONFIG`, `GEMM2_CONFIG` | yes (full tuple, `EPI=0..4`) | yes (envelope `BM`) | yes (integer `BM`) | yes (integer `BM`) | yes (integer `BM` / preset) |\n"
        "| Implementation: `REG_PULL_BYTES` | yes (`0..4096`, divides row) | no | yes (`0..4096`) | yes (`0..4096`; `8192` rejected) | yes (`0..8192`) |\n"
        "| Implementation: `DEDUP_MODE` | yes (topology-gated) | no | yes | yes (default `1`) | yes |\n"
        "| Implementation: `SCATTER_STAGING` | yes (`reg` / `smem` / `hbm`) | no | yes (`reg` / `smem` / `hbm`) | no | yes (Path-B) |\n"
    )
    parts.append("\n## 6. Effective precedence order (`BLOCK_M` and all `WEAVE_*` knobs)\n")
    parts.append(
        "All legacy heuristic threshold rules, bucket searches and unmeasured analytical tables are removed. "
        "`BLOCK_M` and runtime knobs converge onto one path: `weave_moe/mega/selector.py` (`RuntimeSelector.select`) "
        "returns an immutable `WeaveConfig` (`weave_moe/mega/config.py`), which is passed explicitly to C++ as a "
        "`WeaveLaunchConfig` and hashed into the JIT kernel cache key -> `csrc/jit_kernels/heuristics/` "
        "(or MI308X build scripts) -> compile-time macros. The process environment is read **once** at import "
        "(`config.capture_startup_env`) and is never written or monkeypatched at launch time.\n\n"
        "1. **Explicit per-call `config=`** (`source=\"explicit\"`): a `WeaveConfig` handed to `weave_mega_moe` / "
        "`fp8_fp4_mega_moe` / `fp8_mega_moe` bypasses selection entirely.\n"
        "2. **Startup `WEAVE_*` overrides** (`source=\"manual\"`): any non-empty tuning variable present in the "
        "environment at process start (such as `WEAVE_GEMM1_CONFIG` / `WEAVE_GEMM2_CONFIG`) overrides automatic "
        "selection for the whole process.\n"
        "3. **`WEAVE_COSTMODEL=0`** (`source=\"disabled\"`): disables automatic selection; compiled host shape "
        "defaults are used.\n"
        "4. **Measured L0/L1 cost model** (`WEAVE_COSTMODEL=1`, default; `source=\"costmodel\"`): loads the "
        "calibrated `OpProfile` (`weave_moe/mega/costmodel.py`) for `(hw_id, E, K, H, I, shared, mma_type, ep)`, "
        "scores every verified variant with the single cost formula `costmodel.rank_cost_us` on the all-reduced "
        "integer routing-feature matrix of step `n - WEAVE_COSTMODEL_LAG`, and returns the winning variant's "
        "`WeaveConfig`.\n"
        "   - **Measured kernel-time tables are consulted first** (`source=\"measured\"`, `\"measured_decode\"` on "
        "the decode fixed-config path, `\"measured_nosample\"` before the first sample when a global-token hint is "
        "given, `\"measured_default\"` when the table keeps the compiled default): when `weave_moe/mega/measured/` "
        "ships a table for the resolved plan, the raw per-variant kernel timings at the queried token level decide "
        "before any fitted ranking, so no formula extrapolation is involved. The fitted `costmodel` / `hwmodel` "
        "ranking runs only when no measured table applies.\n"
        "   - **Decode-sized steps use a fixed config**: a globally consistent `num_global_tokens <= 128` "
        "(`DECODE_GLOBAL_TOKENS`) selects one cached config per token bucket with zero feature extraction, zero "
        "collective and zero pipeline allocation, and does not advance the recompute step counter "
        "(`source=\"decode_fixed\"`, or `\"measured_decode\"` when a measured table decides). A decode histogram "
        "with no rows at all keeps the compiled default instead of extrapolating a fitted ranking.\n"
        "5. **Paper-style hardware model** (`source=\"hwmodel\"`): when no per-model calibration exists for the "
        "shape, `weave_moe/mega/hwmodel.py` predicts every legal candidate from hardware quantities alone "
        "(fitted leave-one-model-out, never per-model) behind the same residual-derived compiled-default guard. "
        "A shape whose leave-one-model-out holdout verdict loses to compiled_default is distrusted: it keeps the "
        "default with no routing sampling at all. The deploy document is chosen by the buffer's kernel base.\n"
        "6. **Compiled defaults** (`source=\"compiled_default\"`): when no matching `OpProfile` exists, or during "
        "the first `WEAVE_COSTMODEL_LAG` steps of a `(sym_buffer, site)` pair. There is no bucket table and no "
        "cold-start rule table.\n"
        "7. **CUDA graph capture** (`source=\"graph_pinned\"`): selection and collectives are skipped; the config "
        "pinned for that `(sym_buffer, site)` before capture is reused, else the startup manual config, else "
        "compiled defaults.\n"
    )
    parts.append("\n## 7. Runtime control and platform-internal `WEAVE_*` variables read in code\n")
    parts.append(
        "Every non-public `WEAVE_*` environment variable read across the three hardware backends and Python runtime is "
        "listed below (1-to-1 with source lookups; legacy compat aliases in `weave_moe/mega/knobs.py` remain accepted "
        "by host parsers):\n\n"
        "| Scope / Platform | Variables read in code |\n"
        "|---|---|\n"
        "| On-device dispatch policy (coefficients the cost model injects at JIT time; not set by hand) | `WEAVE_CTA0_ENABLE`, `WEAVE_CTA0_B_HBM_GBPS`, `WEAVE_CTA0_B_COPY_GBPS`, `WEAVE_CTA0_B_IN_FULL_GBPS`, `WEAVE_CTA0_B_IN_MID_GBPS`, `WEAVE_CTA0_MID_WARPS`, `WEAVE_CTA0_L_PEER_US`, `WEAVE_CTA0_L_FLAG_US`, `WEAVE_CTA0_TAU_US`, `WEAVE_CTA0_TAU_EXTRA_US`, `WEAVE_CTA0_GAMMA_US`, `WEAVE_CTA0_T0_US` |\n"
        "| Python runtime & tools | `WEAVE_ABLATION_PRESET`, `WEAVE_COSTMODEL`, `WEAVE_COSTMODEL_DIR`, `WEAVE_COSTMODEL_FILE`, `WEAVE_COSTMODEL_FORCE_HWMODEL`, `WEAVE_COSTMODEL_LAG`, `WEAVE_COSTMODEL_SYNC`, `WEAVE_KERNEL_BASE`, `WEAVE_KNOB_PRECISION_MODE`, `WEAVE_MI308X_BENCH_RUNNER`, `WEAVE_PROFILER_LEVEL`, `WEAVE_REPO_ROOT`, `WEAVE_VALIDATE_ROUTING` |\n"
        "| SM10x (CUDA host & JIT) | `WEAVE_ACCUM_STAGES`, `WEAVE_BLOCK_K`, `WEAVE_BLOCK_M`, `WEAVE_BLOCK_N`, `WEAVE_COMBINE_GROUP_TILES`, `WEAVE_COMBINE_REDUCE_WARPS`, `WEAVE_COMBINE_SYNC_CHUNK`, `WEAVE_DISPATCH_THREADS`, `WEAVE_DYN_EPILOGUE`, `WEAVE_DYN_TMA_A`, `WEAVE_EARLY_STREAM_REDUCE`, `WEAVE_ENABLE_BLOCK_TUNING`, `WEAVE_EPILOGUE_WARPGROUPS`, `WEAVE_EPI_REG_STAGES`, `WEAVE_EXPERTS_PER_WAVE`, `WEAVE_EXPERT_STEP_MODE`, `WEAVE_GEMM_STAGES`, `WEAVE_HEAD_PULL_CHUNK`, `WEAVE_L2_KBLOCK_DEP`, `WEAVE_LOCALITY_DOMAINS`, `WEAVE_LOCAL_SCATTER_DEDUP`, `WEAVE_NON_EPILOGUE_THREADS`, `WEAVE_NUM_BYTES_PER_PULL`, `WEAVE_OVERLAP_EXPERT_SMEM`, `WEAVE_PULL_CHAIN`, `WEAVE_PULL_EARLY_WEIGHT`, `WEAVE_PULL_LOCATE`, `WEAVE_READY_QUEUE`, `WEAVE_REDUCE_WARPS`, `WEAVE_REG_BALANCE`, `WEAVE_RING_BLOCKS`, `WEAVE_SCATTER_HANDOFF_WAIT`, `WEAVE_SCATTER_SMEM_ALIAS`, `WEAVE_SCHED_L2_RATIO`, `WEAVE_SCHED_SCAN_MODE`, `WEAVE_SCHED_STAGES`, `WEAVE_SM0_STREAM_SCHED`, `WEAVE_SPIN_BACKOFF_NS`, `WEAVE_STATIC_EXPERT_ORDER`, `WEAVE_STORE_BLOCK_M`, `WEAVE_STORE_BLOCK_M_L1`, `WEAVE_STORE_BLOCK_M_L2`, `WEAVE_TMA_STORE_STAGES`, `WEAVE_TMEM_PIPELINE_MODE`, `WEAVE_WARP_SPLIT_MODE`, `WEAVE_WEIGHT_L2_HINT` |\n"
        "| H20 SM90 (CUDA host & JIT) | `WEAVE_ALL_IDLE_COMBINE`, `WEAVE_BLOCK_K`, `WEAVE_BLOCK_N_L1`, `WEAVE_BLOCK_N_L2`, `WEAVE_COMBINE_SYNC_CHUNK`, `WEAVE_DBG_DEFINES`, `WEAVE_DEDUP_DISPATCH`, `WEAVE_DEDUP_SCATTER`, `WEAVE_DYN_SCHED`, `WEAVE_EARLY_STREAM_REDUCE`, `WEAVE_EPI_REG_STAGES`, `WEAVE_FAST_PULL`, `WEAVE_FORCE_OFFICIAL`, `WEAVE_H20_CONFIG`, `WEAVE_HBM_SCATTER_QUEUE`, `WEAVE_HEAD_PULL_CHUNK`, `WEAVE_HETERO_MASK_MODE`, `WEAVE_HOT_COLD`, `WEAVE_INLINE_ROLES`, `WEAVE_INTERLEAVE_L1_L2`, `WEAVE_L2_KBLOCK_DEP`, `WEAVE_LOCAL_SCATTER_DEDUP`, `WEAVE_MCAST`, `WEAVE_PIPE_WGMMA`, `WEAVE_PROFILER_DUMP_DIR`, `WEAVE_PROFILER_LEVEL`, `WEAVE_PROFILER_SKIP_AUTO_CLEAR`, `WEAVE_PROFILER_TAG`, `WEAVE_READY_QUEUE`, `WEAVE_REDUCE_WARPS`, `WEAVE_REG_BALANCE`, `WEAVE_REG_COMBINE`, `WEAVE_RING_BLOCKS`, `WEAVE_SCATTER_ROLE_DISP`, `WEAVE_SM0_STREAM_SCHED`, `WEAVE_SWAPAB_AUTO`, `WEAVE_SWAPAB_EPI_WG`, `WEAVE_SWAPAB_MAX_LOAD`, `WEAVE_SWAPAB_MIN_LOAD`, `WEAVE_SWAPAB_PAD_PCT`, `WEAVE_SWAP_PIPE`, `WEAVE_SWIZZLE_TILES`, `WEAVE_WAGS_L1`, `WEAVE_WAGS_L2` |\n"
        "| MI308X (HIP build & runner) | `WEAVE_ABLATION_PRESET`, `WEAVE_AITER_SITE`, `WEAVE_ALL_WAVE_COMBINE`, `WEAVE_AMD_8WAVE_MIN_TOK`, `WEAVE_AMD_CO_CACHE`, `WEAVE_AMD_RUNTIME_DIR`, `WEAVE_BN2_MODE`, `WEAVE_BUILD_DIR`, `WEAVE_CLANG`, `WEAVE_COMBINE_SYNC_CHUNK`, `WEAVE_CO_PROFILE`, `WEAVE_DRY_RUN`, `WEAVE_DUALGROUP_MIN_TOKENS`, `WEAVE_EARLY_STREAM_REDUCE`, `WEAVE_EP8_IPC_LIB`, `WEAVE_EP8_LAUNCHER`, `WEAVE_HIPCC`, `WEAVE_L2_KBLOCK_DEP`, `WEAVE_LLD`, `WEAVE_LOCALITY_DOMAINS`, `WEAVE_LOCAL_SCATTER_DEDUP`, `WEAVE_META_CHUNK_SLOTS`, `WEAVE_OVERLAP_PIPELINE`, `WEAVE_PARALLEL_ROUTE_PLAN`, `WEAVE_PROFILER_LEVEL`, `WEAVE_PY`, `WEAVE_PY_SITE`, `WEAVE_READY_GROUP_SIZE`, `WEAVE_REDUCE_WARPS`, `WEAVE_RET_CHUNK`, `WEAVE_RING_BLOCKS`, `WEAVE_S2_NGROUP_MODE`, `WEAVE_SAVE`, `WEAVE_SCATTER_ENV`, `WEAVE_SLOT_CHUNK`, `WEAVE_SM0_STREAM_SCHED`, `WEAVE_SNAP_DIR`, `WEAVE_TH_BM128`, `WEAVE_TH_BM64`, `WEAVE_TURBO_MODES`, `WEAVE_V3225_DIR`, `WEAVE_WORK_DIR` |\n"
    )
    parts.append(
        "\n`WEAVE_COSTMODEL_FORCE_HWMODEL` is a selection-path switch, not a schedule knob: set to `1` it skips "
        "the per-model calibration lookup (precedence step 4) so the hardware-model path can be exercised on a "
        "shape that does have a calibration. It changes which document selects, never a kernel macro, and it "
        "is off by default. The hardware model itself needs no per-model calibration: run `weave-moe hwprobe "
        "--ep <N>` once on a machine to measure its L0 hardware profile.\n"
    )
    parts.append(
        "\n`WEAVE_VALIDATE_ROUTING` is a debug-only check, not a schedule knob: set to `1` it verifies at the "
        "SM90 `fp8_mega_moe` / `weave_mega_moe` entry that each token's top-k expert ids are distinct and in "
        "range, and raises `ValueError` otherwise. It is off by default because it adds a device-to-host sync, "
        "and it never changes kernel behaviour or output. On more than one rank the verdict is exchanged once "
        "so every rank raises the same error naming the offending ranks and none launches; without that "
        "exchange only the offending rank would raise while the others waited inside the collective kernel. "
        "The check is eager-only: it is skipped during CUDA-graph capture, where no collective is possible. "
        "See `docs/scaling-factor-format.md` section 6.5 for "
        "the routing contract it enforces and why duplicate ids silently corrupt combine.\n"
    )
    parts.append(
        "\nFour SM10x v2-inference items are read directly by the CUDA host "
        "(`csrc/apis/mega_moe_v2.cpp`) and passed to the kernel as template arguments, so they are "
        "not in the Python knob schema and are not set by hand in normal operation. They arrived "
        "with the B3V2 decode/scheduler work (cherry-picked from `B3V2_q4` `2dad28b`); each is a "
        "named item, not a private bitmask:\n\n"
        "| Item | Variable | Values | Default | What it changes |\n"
        "|---|---|---|---|---|\n"
        "| Pull locate | `WEAVE_PULL_LOCATE` | 0 walk expert slots, 1 prefix locate, 2 auto | 2 | How a dispatch warp finds the slot owning a token: linear walk vs prefix + binary locate. Auto enables locate only when the recv count is within the global warp budget. |\n"
        "| Pull chain | `WEAVE_PULL_CHAIN` | 0 serialized chunk chain, 1 all chunks in flight, 2 auto | 2 | Single-token pulls only: one SMEM slot per chunk so a token's chunks share one load round trip and one store drain. Auto disables it when the extra SMEM would cost a TMA stage. |\n"
        "| Weight L2 hint | `WEAVE_WEIGHT_L2_HINT` | 0 `EVICT_NORMAL`, 1 `EVICT_FIRST` on decode tiles | 1 | L2 eviction hint for the expert weight stream, so a small-batch decode does not evict the flushed L2 lines the next window needs. |\n"
        "| Scheduler scan | `WEAVE_SCHED_SCAN_MODE` | 0..4 scheduler owner-scan / pool-offset caching | unset: 3 for <=256 experts/rank, else 4 | Cache the scheduler pool offsets in registers for narrow tables and SMEM for wide tables, removing the per-round warp prefix sum from `create_task`. |\n"
        "| Spin backoff | `WEAVE_SPIN_BACKOFF_NS` | 0..1000000 ns | 0 | Optional `__nanosleep` in global-arrival polling loops; zero keeps the native tight spin and makes no performance claim. |\n\n"
        "The host gates the combinations the kernel cannot support; an illegal value is rejected "
        "before launch rather than silently ignored. "
        "`tests/compile_sm100_fp8_fp4_v2_instantiate.cu` instantiates the value matrix at compile "
        "time so each value provably produces a different CUBIN (non-no-op).\n"
    )
    parts.append(render_sm103_effects())
    parts.append(render_sm103_validation())
    parts.append(render_h20_effects())
    parts.append(render_mi308x_effects())
    return "\n".join(parts)


def render_readme(path: pathlib.Path, lang: str, body: str) -> str:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    start = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if (stripped.startswith("## ") and "WEAVE_*" in stripped
                and "SM103" not in stripped and "H20" not in stripped
                and "AMD" not in stripped):
            start = i
            break
    if start is None:
        raise SystemExit(f"unified parameter heading not found in {path}")
    end = None
    for j in range(start + 1, len(lines)):
        stripped = lines[j].strip()
        if stripped.startswith("## ") and "WEAVE_*" not in stripped:
            end = j
            break
    if end is None:
        raise SystemExit(f"next section not found in {path}")
    heading_line = lines[start].rstrip("\n")
    return "".join(lines[:start]) + heading_line + "\n\n" + body.strip() + "\n\n" + "".join(lines[end:])


def render_all(schema) -> dict:
    """Return {path: text} for every generated file (nothing is written here)."""
    return {
        ROOT / "docs" / "TUNABLE_PARAMETERS.md": render_docs(schema),
        ROOT / "README.md": render_readme(
            ROOT / "README.md", "en", parameter_section(schema, "en")),
        ROOT / "README_zh.md": render_readme(
            ROOT / "README_zh.md", "zh", parameter_section(schema, "zh")),
    }


def _normalized(text: str) -> str:
    return text.replace("\r\n", "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="do not write; exit 1 when a generated file is stale")
    args = parser.parse_args(argv)
    schema = load_schema()
    outputs = render_all(schema)
    if args.check:
        stale = []
        for path, text in outputs.items():
            on_disk = _normalized(path.read_bytes().decode("utf-8")) if path.exists() else None
            if on_disk != _normalized(text):
                stale.append(path.relative_to(ROOT).as_posix())
        if stale:
            print("STALE generated file(s), run `python tools/gen_tunable_params_doc.py`: "
                  + ", ".join(stale))
            return 1
        print(f"generated files are up to date: {len(schema.KNOBS)} parameter rows "
              f"in {len(schema.CATEGORIES)} categories")
        return 0
    for path, text in outputs.items():
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    print(f"generated {len(schema.KNOBS)} parameter rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
