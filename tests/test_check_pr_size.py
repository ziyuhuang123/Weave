"""Unit tests for tools/ci/check_pr_size.py (<= 500-line PR & hygiene gate)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "ci"))
import check_pr_size  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=True,
    ).stdout


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "base")
    _git(repo, "config", "user.email", "ci@weave.local")
    _git(repo, "config", "user.name", "Weave CI")
    (repo / "big.txt").write_text("\n".join(f"line_{i}" for i in range(650)) + "\n", encoding="utf-8")
    _git(repo, "add", "big.txt")
    _git(repo, "commit", "-m", "base")
    _git(repo, "checkout", "-b", "feat")
    return repo


def test_small_pr_and_pure_rename_pass(tmp_path: Path):
    repo = _init_repo(tmp_path)
    _git(repo, "mv", "big.txt", "big_renamed.txt")
    (repo / "small.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "pure rename + 2 lines")

    ok, errors, summary = check_pr_size.check_repo_diff(repo, "base", "feat", max_lines=500)
    assert ok, errors
    assert summary["total"] == 2
    assert summary["added"] == 2 and summary["deleted"] == 0


def test_over_500_lines_fails_closed(tmp_path: Path):
    repo = _init_repo(tmp_path)
    (repo / "huge.py").write_text("\n".join(f"v_{i} = {i}" for i in range(501)) + "\n", encoding="utf-8")
    _git(repo, "add", "huge.py")
    _git(repo, "commit", "-m", "501 lines")

    ok, errors, summary = check_pr_size.check_repo_diff(repo, "base", "feat", max_lines=500)
    assert not ok
    assert summary["total"] == 501
    assert any("exceeds max_lines=500" in e for e in errors)


def test_private_paths_and_tex_edits_are_rejected(tmp_path: Path):
    repo = _init_repo(tmp_path)
    bad_home = "/home/" + "alice/secret.txt"
    bad_host = "gpu" + "-mail-1"
    (repo / "leak.py").write_text(f"P = '{bad_home}'\nH = '{bad_host}'\n", encoding="utf-8")
    (repo / "paper.tex").write_text("\\section{No}\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "bad")

    ok, errors, _ = check_pr_size.check_repo_diff(repo, "base", "feat", max_lines=500)
    assert not ok
    assert any("unix_home_path" in e for e in errors)
    assert any("internal_mail_host" in e for e in errors)
    assert any("LaTeX" in e for e in errors)


def test_oversized_blob_fails_closed(tmp_path: Path):
    repo = _init_repo(tmp_path)
    (repo / "blob.bin").write_bytes(b"\x00" * 2048)
    _git(repo, "add", "blob.bin")
    _git(repo, "commit", "-m", "blob")

    ok, errors, _ = check_pr_size.check_repo_diff(repo, "base", "feat", max_lines=500, max_blob_bytes=1024)
    assert not ok
    assert any("blob exceeds" in e for e in errors)
