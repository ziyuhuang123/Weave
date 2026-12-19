#!/usr/bin/env python3
"""Static gate verifying MI308X AMD kernels do not carry dead CTA-0 policy code.

MI308X EP16 previously pulled in ``weave_policy_runtime.cuh`` and
``weave_cost_model.cuh`` solely to publish an unused ``PolicyControl`` decision
and recompute ``g_weave_amd_scatter_mode`` (which was 1 for every real model
shape).  EP16 now sets ``weave_scatter_dual = dual`` directly and removes the
unused runtime policy plumbing.

This host-only check ensures none of the removed policy headers, globals, or
CTA-0 publication helpers are reintroduced into ``weave_moe/include/deep_gemm/impls/amd``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AMD = ROOT / "weave_moe/include/deep_gemm/impls/amd"
BODY = AMD / "megamoe_amd.hip"

FORBIDDEN_TOKENS = (
    "weave_policy_runtime.cuh",
    "weave_cost_model.cuh",
    "g_weave_policy_control",
    "g_weave_amd_scatter_mode",
    "weave_amd_candidate_scatter",
    "weave_amd_select_scatter_mode",
    "cta0_select_and_publish",
    "load_published_policy",
)


def amd_sources() -> list[Path]:
    return sorted(p for p in AMD.rglob("*")
                  if p.suffix in {".hip", ".hpp", ".cuh"} and p.is_file())


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def audit() -> dict:
    report = {
        "schema": "weave-kernel-policy-wiring/v6",
        "pass": True,
        "checks": {},
    }

    def check(label: str, ok: bool, detail=None) -> None:
        report["checks"][label] = {"ok": bool(ok), "detail": detail}
        if not ok:
            report["pass"] = False

    hits: dict[str, list[str]] = {}
    for p in amd_sources():
        code = strip_comments(p.read_text(encoding="utf-8", errors="replace"))
        for tok in FORBIDDEN_TOKENS:
            if tok in code:
                hits.setdefault(tok, []).append(str(p.relative_to(ROOT)))

    for tok in FORBIDDEN_TOKENS:
        check(f"no_{tok}", tok not in hits, hits.get(tok, []))

    body = strip_comments(BODY.read_text(encoding="utf-8", errors="replace"))
    check("ep16_scatter_dual_is_dual",
          re.search(r"\bconst\s+bool\s+weave_scatter_dual\s*=\s*dual\s*;", body) is not None)

    return report


def main() -> None:
    report = audit()
    for label, row in report["checks"].items():
        print(f"{'PASS' if row['ok'] else 'FAIL'} {label}")
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
