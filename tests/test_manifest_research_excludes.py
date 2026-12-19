"""Regression test ensuring MANIFEST.in excludes research scripts without dropping *_trace.hpp."""
from __future__ import annotations

import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_TRACE_HEADERS = (
    "v1194_runat_trace.hpp",
    "v1195_wave_trace.hpp",
    "v1196_guard_trace.hpp",
    "v1198_site_trace.hpp",
)
FORBIDDEN_RESEARCH_SCRIPTS = ("bench_ep8.py", "bench_race_ep8.py", "soak_race_ep8.py")


def test_manifest_excludes_exact_research_scripts_and_keeps_trace_headers():
    lines = (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    patterns = []
    for line in lines:
        s = line.strip()
        if s.startswith("global-exclude "):
            patterns.extend(s.split()[1:])

    for script in FORBIDDEN_RESEARCH_SCRIPTS:
        assert any(fnmatch.fnmatch(script, pat) for pat in patterns), (
            f"MANIFEST.in must exclude research script {script}"
        )
    for hdr in REQUIRED_TRACE_HEADERS:
        assert not any(fnmatch.fnmatch(hdr, pat) for pat in patterns), (
            f"MANIFEST.in global-exclude pattern must NOT drop production header {hdr}"
        )
