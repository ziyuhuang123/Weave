#!/usr/bin/env bash
# Calibrate the Weave cost model on this machine, then preview a selection.
#
#   L0  weave-moe hwprobe    measure hardware constants (once per machine x EP)
#   L1  weave-moe calibrate  measure every compiled variant for one model shape
#   L2  weave-moe select     evaluate the cost model on a routing (offline, no GPU)
#
# Usage:
#   examples/calibrate_costmodel.sh --ep 8 --model qwen3.8-2.4t
#   examples/calibrate_costmodel.sh --ep 4 --num-experts 128 --top-k 4 \
#       --hidden-size 6144 --intermediate-size 3072 --precision fp8xfp4
#   examples/calibrate_costmodel.sh --offline-demo     # no GPU needed
#
# L0/L1 need at least 2 visible GPUs and take a few minutes. Profiles are written
# to ~/.cache/weave_moe/costmodel/ and are found automatically by weave_mega_moe.
set -euo pipefail

EP=4
MODEL=""
PRECISION="auto"
E="" K="" H="" I=""
OFFLINE_DEMO=0

while [ $# -gt 0 ]; do
  case "$1" in
    --ep) EP="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --num-experts) E="$2"; shift 2 ;;
    --top-k) K="$2"; shift 2 ;;
    --hidden-size) H="$2"; shift 2 ;;
    --intermediate-size) I="$2"; shift 2 ;;
    --offline-demo) OFFLINE_DEMO=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# Prefer the installed console script, but fall back to the module so this also works from
# a git checkout that has not been pip-installed (the offline demo needs no GPU and no build).
if command -v weave-moe >/dev/null 2>&1; then
  WEAVE_CLI=(weave-moe)
else
  WEAVE_CLI=(python -m weave_moe.cli)
fi

# --- L2 only: evaluate a bundled profile with no GPU at all -------------------
if [ "$OFFLINE_DEMO" = 1 ]; then
  PROFILE=$(python - <<'PY'
import pathlib, weave_moe
root = pathlib.Path(weave_moe.__file__).parent / "mega" / "profiles"
p = root / "op__sm103_nvidia_b300_148sm_ep4__E512_K10_H8192_I2048_S0_fp8xfp4.json"
print(p)
PY
)
  echo "== L2 offline selection preview (bundled SM103 EP4 profile) =="
  "${WEAVE_CLI[@]}" select --profile "$PROFILE" --tokens 1024 --routing uniform
  echo
  echo "== same shape, concentrated routing =="
  "${WEAVE_CLI[@]}" select --profile "$PROFILE" --tokens 1024 --routing concentrated
  exit 0
fi

# --- L0: hardware constants ---------------------------------------------------
echo "== L0: weave-moe hwprobe --ep ${EP} =="
"${WEAVE_CLI[@]}" hwprobe --ep "$EP"

HW_PROFILE=$(python - "$EP" <<'PY'
import sys, pathlib
from weave_moe.mega import costmodel as cm
ep = int(sys.argv[1])
root = cm.default_cache_root() / "costmodel"
hits = sorted(root.glob(f"hw__*_ep{ep}.json"), key=lambda p: p.stat().st_mtime)
if not hits:
    raise SystemExit(f"no hw profile for ep={ep} under {root}")
print(hits[-1])
PY
)
echo "L0 profile: ${HW_PROFILE}"

# --- L1: per-variant calibration for one model shape --------------------------
SHAPE_ARGS=()
if [ -n "$MODEL" ]; then
  SHAPE_ARGS+=(--model "$MODEL")
else
  : "${E:?pass --model or --num-experts/--top-k/--hidden-size/--intermediate-size}"
  : "${K:?}" "${H:?}" "${I:?}"
  SHAPE_ARGS+=(--num-experts "$E" --top-k "$K" --hidden-size "$H" --intermediate-size "$I")
fi

echo "== L1: weave-moe calibrate --ep ${EP} --precision ${PRECISION} =="
"${WEAVE_CLI[@]}" calibrate "${SHAPE_ARGS[@]}" --ep "$EP" --precision "$PRECISION" \
    --hw-profile "$HW_PROFILE"

# --- L2: preview the selection on the freshly written profile -----------------
OP_PROFILE=$(python - "$EP" <<'PY'
import sys, pathlib
from weave_moe.mega import costmodel as cm
ep = int(sys.argv[1])
root = cm.default_cache_root() / "costmodel"
hits = sorted(root.glob(f"op__*_ep{ep}__*.json"), key=lambda p: p.stat().st_mtime)
if not hits:
    raise SystemExit(f"no op profile for ep={ep} under {root}")
print(hits[-1])
PY
)
echo "== L2: weave-moe select --profile ${OP_PROFILE} =="
"${WEAVE_CLI[@]}" select --profile "$OP_PROFILE" --tokens 1024 --routing uniform

echo
echo "Done. weave_mega_moe now finds these profiles automatically."
echo "Inspect them with: weave-moe info --ep ${EP}"
