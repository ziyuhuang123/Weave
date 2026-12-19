#!/bin/bash
set -euo pipefail

EP8="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROCM_HOME="${ROCM_PATH:-/opt/rocm}"
HIPCC="${WEAVE_HIPCC:-$ROCM_HOME/bin/hipcc}"
if [ ! -x "$HIPCC" ]; then
  HIPCC="$(command -v hipcc)"
fi

if [ -n "${1:-}" ]; then
  OUT_ROOT="$1"
elif [ -w "$EP8" ] && { [ ! -d "$EP8/runtime" ] || [ -w "$EP8/runtime" ]; } && { [ ! -d "$EP8/support" ] || [ -w "$EP8/support" ]; }; then
  OUT_ROOT="$EP8"
else
  OUT_ROOT="${WEAVE_AMD_CO_CACHE:-$HOME/.weave_moe/weave_amd_co}/runtime_default"
fi

mkdir -p "$OUT_ROOT/runtime" "$OUT_ROOT/support"
LAUNCHER_TMP="$OUT_ROOT/runtime/frozen_host_launcher.so.$$.tmp"
IPC_TMP="$OUT_ROOT/support/libep8_ipc_driver.so.$$.tmp"
trap 'rm -f "$LAUNCHER_TMP" "$IPC_TMP"' EXIT
"$HIPCC" -O3 -std=c++17 -fPIC -shared \
  "$EP8/runtime/frozen_host_launcher.cpp" -o "$LAUNCHER_TMP"
mv -f "$LAUNCHER_TMP" "$OUT_ROOT/runtime/frozen_host_launcher.so"
"$HIPCC" -O3 -std=c++17 -fPIC -shared \
  "$EP8/support/ep8_ipc_driver.cpp" -o "$IPC_TMP"
mv -f "$IPC_TMP" "$OUT_ROOT/support/libep8_ipc_driver.so"
