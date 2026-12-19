#!/usr/bin/env bash
# drive_card7.sh — bounded poll for the card-7 window, then ONE lease (<=2 judge
# attempts inside). Stop conditions per BOARD 2026-12-08 02:20Z:
#   exit 0 = kimi 16K measured (median_us in JSONL)
#   exit 3 = no window within the ~30 min budget
#   exit 4 = attempts were made and failed (stop; do not repeat)
#   exit 5 = too many empty grants (99/75 without any attempt)
# Between GPU segments the locks stay released >=60 s (RACE_COMMON rule 4).
set -u
W=<bench-root>/SEL/SEL_q4/work
cd "$W" || exit 1
DEADLINE=$((SECONDS + 1800))
leases=0
while [ "$SECONDS" -lt "$DEADLINE" ]; do
  remain=$((DEADLINE - SECONDS))
  [ "$remain" -gt 60 ] || break
  python3 poll_card7_window.py --budget "$remain" >> "$W/poll_card7.log" 2>&1
  prc=$?
  if [ "$prc" -ne 0 ]; then
    echo "$(date -u +%FT%TZ) no window within budget (poll rc=$prc)"
    exit 3
  fi
  leases=$((leases + 1))
  echo "$(date -u +%FT%TZ) window observed; invoking gpu2.sh (lease #$leases)"
  WVRACE_ME=SEL_q4 <bench-root>/bin/gpu2.sh 600 "$W/lease_card7.log" bash "$W/lease_card7.sh"
  rc=$?
  echo "$(date -u +%FT%TZ) lease rc=$rc"
  if tail -n 1 "$W/judge_kimi_16k_card7.jsonl" 2>/dev/null | grep -q '"median_us"'; then
    echo "SUCCESS: kimik3 prefill 16K measured by the unmodified shared judge"
    exit 0
  fi
  if grep -q "attempt 1/2" "$W/lease_card7.log" 2>/dev/null; then
    echo "judge attempts were made and failed; stopping per BOARD stop condition"
    exit 4
  fi
  [ "$leases" -ge 4 ] && { echo "too many empty grants"; exit 5; }
  sleep 65
done
echo "$(date -u +%FT%TZ) budget exhausted"
exit 3
