"""Regression gate for fail-closed CUDA build targets and sanitized paths (Astra P0-05 & P0-16)."""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_setup(env_overrides: dict[str, str]):
    spec = importlib.util.spec_from_file_location("_weave_setup_under_test", REPO / "setup.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    clean_env = {k: v for k, v in os.environ.items() if k not in ("WEAVE_TARGET", "WEAVE_SKIP_CUDA_BUILD", "DG_SKIP_CUDA_BUILD")}
    clean_env.update(env_overrides)
    with mock.patch.dict(os.environ, clean_env, clear=True):
        spec.loader.exec_module(mod)
    return mod


def test_explicit_cuda_target_conflicts_with_skip_flags():
    for env in (
        {"WEAVE_TARGET": "cuda", "WEAVE_SKIP_CUDA_BUILD": "1"},
        {"WEAVE_TARGET": "cuda", "DG_SKIP_CUDA_BUILD": "1"},
        {"WEAVE_TARGET": "cuda", "WEAVE_SKIP_CUDA_BUILD": "0", "DG_SKIP_CUDA_BUILD": "1"},
    ):
        mod = _load_setup(env)
        with mock.patch.object(mod, "_torch_flavour", return_value="cuda"):
            with pytest.raises(RuntimeError, match="conflicting build configuration"):
                mod._should_build_cuda_ext()
        for cmd in ("sdist", "egg_info"):
            with mock.patch.object(sys, "argv", ["setup.py", cmd]):
                with pytest.raises(RuntimeError, match="conflicting build configuration"):
                    mod.get_ext_modules()


def test_explicit_cuda_target_fails_without_cuda_torch():
    mod = _load_setup({"WEAVE_TARGET": "cuda"})
    with mock.patch.object(mod, "_torch_flavour", return_value="cpu"):
        with pytest.raises(RuntimeError, match="Refusing to produce a wheel without _C"):
            mod._should_build_cuda_ext()


def test_setup_does_not_bake_build_host_jit_cache_dir():
    setup_text = (REPO / "setup.py").read_text(encoding="utf-8")
    idx = setup_text.index("def generate_default_envs")
    block = setup_text[idx:idx + 500]
    assert '"WEAVE_JIT_CACHE_DIR"' not in block
    assert "'WEAVE_JIT_CACHE_DIR'" not in block


def test_benchmark_scripts_contain_no_private_host_paths():
    sweep_text = (REPO / "tests" / "bench_measured_sweep.py").read_text(encoding="utf-8")
    host_text = (REPO / "tests" / "bench_host_path.py").read_text(encoding="utf-8")
    assert re.search(r"/root/[a-zA-Z0-9._-]+/", sweep_text) is None
    assert re.search(r"[A-Za-z]:[/\\]Users[/\\]", host_text) is None
