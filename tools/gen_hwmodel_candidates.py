#!/usr/bin/env python3
"""Regenerate a hardware-model deploy doc's candidate set for one (hw_id, precision, base).

The candidate set is a property of the kernel and the shape, not of a calibration run:
it is the union, over the target shapes, of

  * ``costmodel_calibrate.variants_roofline`` -- the shape-aware roofline ladder (the
    register-pull width is chosen from the L0 ingress curve and must divide the token
    row, so H=7168 gets rp3584 where H=8192 gets rp4096/rp2048), and
  * the legal variants of an existing deploy doc (``--union-from``), which is how a
    sibling task's newly admitted knob combination enters this platform's set.

Every candidate passes the same host-side ``static_legal`` mirror the runtime uses, so
the doc can never offer an illegal launch.  Hardware coefficients are carried over from
``--params-from`` (or the L0 profile's measured B_mem / B_epi / T0) and are *provisional*
until ``hwmodel.fit_hwparams`` refits them on this platform's measured points; the doc
records that state in ``params_state`` so a reader never mistakes a carry-over for a fit.

    python tools/gen_hwmodel_candidates.py --ep 2 --mma fp8xfp4 --kernel-base v2 \
        --l0 work/hw__sm103_nvidia_b300_148sm_ep2.json \
        --shapes 512,10,8192,2048 896,16,7168,3072 \
        --union-from weave_moe/mega/profiles/hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json \
        --params-from weave_moe/mega/profiles/hwmodel__sm103_nvidia_b300_148sm_ep4__fp8xfp4__v2.json \
        --out work/hwmodel__sm103_nvidia_b300_148sm_ep2__fp8xfp4__v2.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def shape_variants(hw, hwp, ep, mma, shape, union_doc):
    from weave_moe.mega import costmodel_calibrate as cc
    from weave_moe.mega import hwmodel as hm
    from weave_moe.mega.config import act_row_bytes
    E, K, H, I = shape
    rb = act_row_bytes(H, mma)
    dims = dict(E=E, K=K, H=H, I=I, shared=0, mma_type=mma, ep=ep)
    out = cc.variants_roofline(hw.family, hw=hw, hwp=hwp, ep=ep, row_bytes=rb,
                               mma_type=mma, model_dims=dims)
    if union_doc is not None:
        out = out + hm.variants_from_doc(union_doc)
    return hm.filter_legal_variants(out, dims, hw.family)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ep", type=int, required=True)
    ap.add_argument("--mma", default="fp8xfp4")
    ap.add_argument("--kernel-base", default="v2")
    ap.add_argument("--l0", required=True, help="measured HwProfile JSON for this hw_id")
    ap.add_argument("--shapes", nargs="+", required=True, help="E,K,H,I per target shape")
    ap.add_argument("--union-from", default="", help="existing deploy doc to union candidates from")
    ap.add_argument("--params-from", default="", help="deploy doc to carry coefficients from")
    ap.add_argument("--hw-id", default="", help="override the L0 profile's hw_id")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from weave_moe.mega import costmodel as cm
    from weave_moe.mega import hwmodel as hm

    hw = cm.load_hw_profile(Path(args.l0))
    hw_id = args.hw_id or hw.hw_id
    union_doc = (json.loads(Path(args.union_from).read_text(encoding="utf-8"))
                 if args.union_from else None)
    shapes = [tuple(int(x) for x in s.split(",")) for s in args.shapes]
    for s in shapes:
        if len(s) != 4:
            raise SystemExit(f"--shapes wants E,K,H,I (got {s})")

    seen, variants = {}, []
    per_shape = {}
    for shape in shapes:
        legal = shape_variants(hw, hw, args.ep, args.mma, shape, union_doc)
        per_shape[",".join(map(str, shape))] = [v.name for v in legal]
        for v in legal:
            key = json.dumps(v.env, sort_keys=True)
            if key in seen:
                continue
            seen[key] = v.name
            variants.append(dict(name=v.name, env=dict(v.env), block_m=int(v.block_m),
                                 block_m2=int(v.bm2()), adaptive_plan=bool(v.adaptive_plan)))

    if args.params_from:
        src = json.loads(Path(args.params_from).read_text(encoding="utf-8"))
        hp = hm.HwParams.from_dict(src)
        params_state = f"provisional: carried from {Path(args.params_from).name}, refit on this platform pending"
        guard = float(src.get("guard_residual", 0.0))
    else:
        hp = hm.HwParams(hw_id=hw_id, precision=args.mma, family=hw.family,
                         num_sms=hw.num_sms, b_mem=hw.b_stream_gbps or hw.b_hbm_gbps,
                         b_epi=hw.b_write_gbps or hw.b_hbm_gbps, t_hoff=0.0,
                         t0=hw.t_launch_us + hw.t_gridsync_us + hw.t_xsync_us)
        params_state = "provisional: L0 measured B_mem/B_epi/T0 only, no fit yet"
        guard = 0.0
    hp.hw_id = hw_id
    hp.precision = args.mma
    hp.num_sms = hw.num_sms

    doc = hp.to_dict()
    doc.update(hw_id=hw_id, precision=args.mma, family=hw.family, num_sms=hw.num_sms,
               kernel_base=args.kernel_base, guard_residual=guard,
               params_state=params_state, fit_models=[], fit_rms_rel=None,
               variants=variants, distrust_shapes=[],
               candidate_shapes=per_shape,
               provenance=dict(l0=str(Path(args.l0).name), ep=args.ep,
                               union_from=Path(args.union_from).name if args.union_from else "",
                               generator="tools/gen_hwmodel_candidates.py"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"{out}: {len(variants)} candidates for {len(shapes)} shapes")
    for k, v in per_shape.items():
        print(f"  E,K,H,I={k}: {len(v)} legal")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
