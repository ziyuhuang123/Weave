"""Unit tests for tools/ci/guard.py strict denylist and fail-closed I/O."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest import mock

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "ci" / "guard.py"
_SPEC = importlib.util.spec_from_file_location("ci_guard_mod", _SCRIPT)
guard = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(guard)


@pytest.mark.parametrize(
    "missing_name",
    [
        "__missing_guard_rules__.txt",
        "__missing_guard_rules__.lst",
        "__missing_guard_rules__.cfg",
        "__missing_guard_rules__.yaml",
        "__absent_extensionless_rules__",
    ],
)
def test_denylist_env_always_fails_closed_for_missing_file(tmp_path: Path, monkeypatch, missing_name):
    (tmp_path / "clean.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv("WEAVE_GUARD_DENYLIST", missing_name)
    monkeypatch.delenv("WEAVE_GUARD_DENYLIST_FILE", raising=False)
    monkeypatch.delenv("WEAVE_GUARD_DENYLIST_INLINE", raising=False)
    guard.ERRORS.clear()
    guard.check_sanitization(root=tmp_path)
    assert any("missing or unreadable" in e for e in guard.ERRORS)


def test_inline_denylist_env_is_separate_and_detects_hits(tmp_path: Path, monkeypatch):
    (tmp_path / "sample.py").write_text("TOKEN = 'internal_secret_codename'\n", encoding="utf-8")
    monkeypatch.delenv("WEAVE_GUARD_DENYLIST", raising=False)
    monkeypatch.delenv("WEAVE_GUARD_DENYLIST_FILE", raising=False)
    monkeypatch.setenv("WEAVE_GUARD_DENYLIST_INLINE", "internal_secret_codename")
    guard.ERRORS.clear()
    guard.check_sanitization(root=tmp_path)
    assert any("denylisted private identity" in e for e in guard.ERRORS)


def test_guard_fails_closed_on_stat_and_read_oserror(tmp_path: Path, monkeypatch):
    f = tmp_path / "unreadable.py"
    f.write_text("ok = True\n", encoding="utf-8")
    monkeypatch.delenv("WEAVE_GUARD_DENYLIST", raising=False)
    monkeypatch.delenv("WEAVE_GUARD_DENYLIST_FILE", raising=False)
    monkeypatch.delenv("WEAVE_GUARD_DENYLIST_INLINE", raising=False)

    orig_stat = Path.stat

    def boom_stat(self, *a, **k):
        if self.name == "unreadable.py":
            raise PermissionError("stat blocked")
        return orig_stat(self, *a, **k)

    guard.ERRORS.clear()
    with mock.patch.object(Path, "stat", boom_stat):
        guard.check_sanitization(root=tmp_path)
    assert any("cannot stat scanned file" in e for e in guard.ERRORS)

    orig_read = Path.read_text

    def boom_read(self, *a, **k):
        if self.name == "unreadable.py":
            raise PermissionError("read blocked")
        return orig_read(self, *a, **k)

    guard.ERRORS.clear()
    with mock.patch.object(Path, "read_text", boom_read):
        guard.check_sanitization(root=tmp_path)
    assert any("cannot read scanned file" in e for e in guard.ERRORS)
