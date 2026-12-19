#!/usr/bin/env bash
set -e
original_dir=$(pwd)
script_dir=$(realpath "$(dirname "$0")")
cd "$script_dir"

# Link CUTLASS includes for editable/in-tree JIT runs
if [ -d "$script_dir/third-party/cutlass/include/cutlass" ]; then
    ln -sfn "$script_dir/third-party/cutlass/include/cutlass" weave_moe/include/cutlass
    ln -sfn "$script_dir/third-party/cutlass/include/cute" weave_moe/include/cute
fi

rm -rf build dist *.egg-info
python setup.py build

so_file=$(find build -name "_C*.so" -type f | head -n 1)
if [ -n "$so_file" ]; then
    ln -sf "../$so_file" weave_moe/
else
    echo "Info: No CUDA _C .so built (ROCm/CPU build)"
fi

cd "$original_dir"
