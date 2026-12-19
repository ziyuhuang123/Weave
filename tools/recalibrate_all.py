#!/usr/bin/env python3
"""One-command resumable recalibration, holdout validation, reporting, and bundling CLI.

Thin wrapper around ``weave_moe.mega.recalibrate`` (also available as ``weave-moe recalibrate``).

Examples:
    # Dry-run the full 12-model plan for B300 EP4 / H20 EP8 / MI308X EP8:
    python tools/recalibrate_all.py --family blackwell --ep 4 --models all --dry-run
    python tools/recalibrate_all.py --family hopper    --ep 8 --models all --dry-run
    python tools/recalibrate_all.py --family cdna3     --ep 8 --models all --dry-run

    # Live GPU run with per-segment <=20 min cap and shared GPU lock release between segments:
    python tools/recalibrate_all.py --models all --work-dir results/recalib_b300 \\
        --max-segment-s 1200 --gpu-lock-cmd "flock /tmp/weave_gpu.lock"
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from weave_moe.mega.recalibrate import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
