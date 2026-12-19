#!/usr/bin/env bash
# lease_card7.sh — runs under gpu2.sh (BOARD 2026-12-08 02:20Z plan).
# If the granted pair contains physical card 7, reorder CUDA_VISIBLE_DEVICES so 7 is
# first => rank0=physical7. rank0's card carries the judge keepalive peer context
# (~682 MiB, judge_worker.py::_keepalive missing set_device), so only card 7's extra
# free memory can clear the finite gate there. Same two granted physical cards, same
# locks; the judge protocol is rank-symmetric (equal splits for even S, slower-card
# median) and physical_ids is recorded truthfully in the JSONL.
# If 7 is not in the granted pair: exit 99 WITHOUT measuring (release, re-poll).
set -u
W=<bench-root>/SEL/SEL_q4/work
IFS=, read -ra CARDS <<< "${CUDA_VISIBLE_DEVICES:-}"
echo "$(date -u +%FT%TZ) granted CVD=${CUDA_VISIBLE_DEVICES:-}"
if [[ " ${CARDS[*]} " != *" 7 "* ]]; then
  echo "card 7 not in granted pair; exiting without measurement"
  exit 99
fi
OTHER=""
for g in "${CARDS[@]}"; do [ "$g" != 7 ] && OTHER=$g; done
export CUDA_VISIBLE_DEVICES="7,$OTHER"
echo "reordered CVD=$CUDA_VISIBLE_DEVICES (rank0=physical7, rank1=physical$OTHER)"
sleep 5
# Per-card free gate, read-only; wait briefly for foreign compute processes to leave
# (never kill anything). card7 needs >=42050 MiB (finite gate ~42037-42170), the other
# card >=41300 MiB as rank1 (no peer footprint there).
for i in $(seq 1 24); do
  F7=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 7 | tr -d ' ')
  FO=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$OTHER" | tr -d ' ')
  echo "$(date -u +%FT%TZ) free: card7=$F7 card$OTHER=$FO"
  [ "$F7" -ge 42050 ] && [ "$FO" -ge 41300 ] && break
  sleep 5
done
F7=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 7 | tr -d ' ')
FO=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$OTHER" | tr -d ' ')
if [ "$F7" -lt 42050 ] || [ "$FO" -lt 41300 ]; then
  echo "insufficient free (card7=$F7 need>=42050, card$OTHER=$FO need>=41300); exit 75"
  exit 75
fi
# Unmodified shared judge, kimi 16K main caliber, full existing trim + raw-on-CPU.
# <=2 attempts in this lease (independent C0 draws); stop condition per BOARD plan.
RAWCPU_EXTRA_TRIM=1 bash "$W/retry_rawcpu.sh" "$W/judge_kimi_16k_card7.jsonl" 2 kimik3 prefill 16384 262144
rc=$?
echo "=== lease_card7 rc=$rc $(date -u +%FT%TZ)"
exit $rc
