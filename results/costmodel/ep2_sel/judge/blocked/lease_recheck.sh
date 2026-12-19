#!/usr/bin/env bash
# Fresh this-round attempt of the 18th cell (kimik3 prefill 16K) with the UNMODIFIED
# shared judge, full existing out-of-timing trim + opt-in raw-on-CPU. Produces a raw
# OOM/measurement receipt as direct evidence. Single attempt; no protocol shrinking.
set -u
W=<bench-root>/SEL/SEL_q4/work
echo "=== granted CVD=${CUDA_VISIBLE_DEVICES:-} $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits
RAWCPU_EXTRA_TRIM=1 bash "$W/run_judge_guarded.sh" 41000 5 \
  bash "$W/retry_rawcpu.sh" "$W/judge_kimi_16k_recheck.jsonl" 1 kimik3 prefill 16384 262144
