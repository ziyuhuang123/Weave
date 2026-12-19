#!/usr/bin/env python3
"""Merge directly-measured hwprobe constants (stream/hbm_write/launch/gridsync/xsync) into a
machine's L0 hardware profile, keeping the existing measured comm curves untouched.  Only the new
optional fields are added; b_hbm/b_copy/b_in/b_out/b_w/l_peer/l_flag are preserved so the LOO
comm terms are unchanged.  Public device name only (rule 7).

Defaults to the B200 EP4 profile and the B200 probe receipt.  For another machine pass --hw-id
(e.g. sm103_nvidia_b300_148sm_ep4) and --meas pointing at that machine's reduced hwprobe output.
Both the study snapshot (data/) and the shipping profile (weave_moe/mega/profiles/) are updated.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NEW = ("b_stream_gbps", "b_write_gbps", "t_launch_us", "t_gridsync_us", "t_xsync_us")
DEFAULT_MEAS = HERE / "data" / "hw_measured_b200.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hw-id", default="sm100_nvidia_b200_152sm_ep4")
    ap.add_argument("--meas", default=str(DEFAULT_MEAS))
    args = ap.parse_args()

    meas = json.loads(Path(args.meas).read_text(encoding="utf-8"))
    missing = [k for k in NEW if k not in meas]
    if missing:
        raise SystemExit(f"measured receipt {args.meas} lacks fields: {missing}")
    name = f"hw__{args.hw_id}.json"
    for p in (HERE / "data" / name, REPO / "weave_moe" / "mega" / "profiles" / name):
        if not p.is_file():
            raise SystemExit(f"no such hardware profile: {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        for k in NEW:
            d[k] = meas[k]
        p.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
        print("MERGED", p.relative_to(REPO), {k: d[k] for k in NEW})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
