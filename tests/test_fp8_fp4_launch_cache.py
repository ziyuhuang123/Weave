"""Check the real Python dispatch and cache key with the device boundary stubbed."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import weave_moe.backends.nv as nv
from weave_moe.mega.config import WeaveConfig


@pytest.fixture
def launch(monkeypatch):
    buf = object.__new__(nv.SymmBuffer)
    buf.kernel_base = "v2"
    buf.mma_type = "fp8xfp4"
    buf.handle = SimpleNamespace(buffer_ptrs=[0, 1])
    buf.group = SimpleNamespace(rank=lambda: 0)
    buf.buffer = None
    buf.num_max_tokens_per_rank = 1024
    buf.num_experts = 256
    buf.num_topk = 8
    calls = []
    monkeypatch.setattr(nv, "_C", SimpleNamespace(
        fp8_fp4_mega_moe=lambda *a, **kw: calls.append(kw["config"])))
    monkeypatch.setattr(nv, "to_cpp_config", lambda cfg: cfg.to_env_dict())

    def call(cfg):
        nv.fp8_fp4_mega_moe(None, None, None, buf, config=cfg)
        return calls[-1]

    return buf, call


def test_hit_avoids_conversion_and_merge(launch):
    buf, call = launch
    cfg = WeaveConfig()
    first = call(cfg)
    assert first["WEAVE_KERNEL_BASE"] == "v2"
    with patch.object(WeaveConfig, "to_env_dict", side_effect=AssertionError("hit rebuilt")):
        assert call(cfg) is first
    buf.kernel_base = "v1"
    assert call(cfg)["WEAVE_KERNEL_BASE"] == "v1"


def test_explicit_base_takes_priority(launch):
    _, call = launch
    cfg = WeaveConfig.from_env({"WEAVE_KERNEL_BASE": "v1"}, allow_extra=True)
    first = call(cfg)
    assert first["WEAVE_KERNEL_BASE"] == "v1"
    assert call(cfg) is first


def test_precompile_never_probes_live_cache(launch, monkeypatch):
    buf, call = launch

    class Forbidden(dict):
        def get(self, *args):
            raise AssertionError("precompile read the hot cache")

    buf._weave_lc = Forbidden()
    monkeypatch.setattr(nv, "_precompile_active", lambda: True)
    assert call(WeaveConfig())["WEAVE_KERNEL_BASE"] == "v2"
    assert buf._weave_lc == {}


def test_limit_and_identity(launch):
    buf, call = launch
    a, b = WeaveConfig(), WeaveConfig()
    assert a == b and a is not b
    assert call(a) is not call(b)
    assert len(buf._weave_lc) == 2
    for _ in range(300):
        call(WeaveConfig())
    assert len(buf._weave_lc) == 256
    assert call(a) is call(a)
