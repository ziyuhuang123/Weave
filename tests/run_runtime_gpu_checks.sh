#!/bin/bash
# Run every GPU-side GOAL_RUNTIME check in ONE GPU-lock window.
#
#   tests/run_runtime_gpu_checks.sh <op_profile.json> <model> <out_dir> [ep]
#
# The op profile must match the machine it runs on (hw_id + model + ep); make one with
#   python -m weave_moe.mega.costmodel_calibrate --model <model> --num-processes <ep> \
#       --buffer-s 8192 --out <op_profile.json>
#
# Covers: verification 4 (rank divergence: agree / bm / scatter, each in its own process
# with a watchdog), verification 5 (selection overhead, fixed S and random S, vs. no
# selection, plus paired end-to-end), and the GPU half of verification 2/3 (device memory
# and cache growth over random per-rank token counts, two sites on one buffer).
set -u
OP=${1:?op profile}
MODEL=${2:?model}
OUT=${3:?out dir}
EP=${4:-4}
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO" || exit 1
mkdir -p "$OUT" "$OUT/logs"
OP=$(realpath "$OP")
export WEAVE_COSTMODEL_FILE="$OP"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

echo "=== host: $(uname -m)  ep=$EP  model=$MODEL  profile=$OP ==="
python - <<'PY'
import torch
p = torch.cuda.get_device_properties(0)
print(f"device cc={p.major}.{p.minor} sms={p.multi_processor_count} "
      f"mem={p.total_memory >> 20}MiB torch={torch.__version__}")
PY

rc_all=0
step() {  # step <name> <timeout_s> <cmd...>
  local name=$1 to=$2; shift 2
  echo "--- $name ---"
  timeout "$to" "$@" > "$OUT/logs/$name.log" 2>&1
  local rc=$?
  echo "$name rc=$rc"
  tail -n 6 "$OUT/logs/$name.log"
  [ $rc -ne 0 ] && rc_all=1
  return 0
}

# Verification 4: what happens when one rank picks a different variant.
for arm in agree bm scatter; do
  step "divergence_$arm" 420 python tests/bench_rank_divergence.py \
    --arm "$arm" --num-processes "$EP" --model "$MODEL" --op-profile "$OP" \
    --s 4096 --timeout-s 240 --out-dir "$OUT/divergence"
done

# Verification 5: selection overhead, fixed S vs random S vs no selection, end-to-end.
step overhead_fixed_random 900 python tests/bench_selector_overhead.py \
  --model "$MODEL" --num-processes "$EP" --op-profile "$OP" \
  --s 4096 --random-s 256,512,1024,2048,3072,4096,6144,8192 \
  --calls 200 --warmup 20 --e2e 1 --rounds 3 --e2e-iters 5 \
  --out "$OUT/overhead.json"

# Verification 2/3, GPU half: device memory + cache growth, two sites on one buffer.
step gpu_growth 900 python tests/test_runtime_gpu_growth.py \
  --model "$MODEL" --num-processes "$EP" --op-profile "$OP" \
  --buffer-s 8192 --steps 2000 --site-steps 200 --timeout-s 600 \
  --out "$OUT/growth.json"

echo "=== ALL_CHECKS_RC=$rc_all ==="
exit $rc_all
