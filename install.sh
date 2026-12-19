#!/usr/bin/env bash
set -e
original_dir=$(pwd)
script_dir=$(realpath "$(dirname "$0")")
cd "$script_dir"

rm -rf build dist *.egg-info
python -m build --wheel --no-isolation
pip install dist/weave_moe-*.whl --force-reinstall --no-deps

cd "$original_dir"
