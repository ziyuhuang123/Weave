#!/bin/bash
set -euo pipefail

EP8="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$EP8/../../../../.." && pwd)"
CSRC_AMD="$REPO/csrc/amd"
if [ ! -d "$CSRC_AMD" ]; then CSRC_AMD="$REPO/weave_moe/csrc/amd"; fi
ROCM_HOME="${ROCM_PATH:-/opt/rocm}"
HIPCC="${WEAVE_HIPCC:-$ROCM_HOME/bin/hipcc}"
if [ ! -x "$HIPCC" ]; then
  HIPCC="$(command -v hipcc)"
fi

# Build outputs always land in an explicit cache directory.  $EP8 may be inside
# an installed site-packages tree, which must stay read-only at runtime.
if [ -n "${1:-}" ]; then
  OUT_ROOT="$1"
else
  WEAVE_CACHE_ROOT="${XDG_CACHE_HOME:-$HOME/.cache}/weave_moe"
  OUT_ROOT="${WEAVE_AMD_RUNTIME_DIR:-${WEAVE_AMD_CO_CACHE:-$WEAVE_CACHE_ROOT/weave_amd_co}/runtime_default}"
fi

mkdir -p "$OUT_ROOT/runtime" "$OUT_ROOT/support"
LAUNCHER_TMP="$OUT_ROOT/runtime/frozen_host_launcher.so.$$.tmp"
IPC_TMP="$OUT_ROOT/support/libep8_ipc_driver.so.$$.tmp"
trap 'rm -f "$LAUNCHER_TMP" "$IPC_TMP"' EXIT
"$HIPCC" -O3 -std=c++17 -fPIC -shared -x hip --offload-arch=gfx942 \
  "$CSRC_AMD/host_launcher.cpp" -o "$LAUNCHER_TMP"
mv -f "$LAUNCHER_TMP" "$OUT_ROOT/runtime/frozen_host_launcher.so"
"$HIPCC" -O3 -std=c++17 -fPIC -shared \
  "$CSRC_AMD/ipc_driver.cpp" -o "$IPC_TMP"
mv -f "$IPC_TMP" "$OUT_ROOT/support/libep8_ipc_driver.so"
