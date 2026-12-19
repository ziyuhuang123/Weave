#!/usr/bin/env python3
"""Repository sanitization and fail-closed denylist guard for public CI.

Enforces:
  * No private host paths (/home/<user>/, /root/<dir>/, <drive>:\\Users\\<user>\\),
    RFC1918 IP literals, obvious secret tokens, or >5 MiB files in package trees.
  * Strict separation between file denylists (--denylist-file, WEAVE_GUARD_DENYLIST_FILE,
    WEAVE_GUARD_DENYLIST) and inline literals (WEAVE_GUARD_DENYLIST_INLINE): any missing
    or unreadable denylist file fails closed regardless of extension.
  * Fail-closed I/O: any OSError during stat(), binary probe, or read_text() fails the gate.
"""
from __future__ import annotations

import argparse
import os
import re
import stat as _stat
import subprocess
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
ERRORS: List[str] = []

PRIVATE_IP_RE = re.compile(
    r"(?<![\d.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3})(?![\d.])"
)
HOST_PATH_RE = re.compile(
    r"(?<![\w./-])(?:/home/(?!user\b)[A-Za-z0-9._-]+/|/root/[A-Za-z0-9._-]+/)"
)
WINDOWS_USER_PATH_RE = re.compile(
    r"(?<![\w./-])[A-Za-z]:[\\/]Users[\\/](?!Public\b)[A-Za-z0-9._-]+[\\/]"
)
SECRET_RE = re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})")
BINARY_SUFFIXES = {
    ".pyc", ".pyo", ".so", ".o", ".a", ".co", ".cubin", ".fatbin", ".ptx.bin",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".pdf", ".zip",
    ".gz", ".bz2", ".xz", ".tar", ".whl", ".egg", ".npy", ".npz", ".pt", ".bin",
}
MAX_BYTES = 5 * 1024 * 1024
SKIP_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "build", "dist", ".eggs", "node_modules", ".venv", "venv",
}
PACKAGE_ROOTS = ("weave_moe", "csrc", "integrations")


def fail(msg: str) -> None:
    ERRORS.append(msg)


def _tracked_files(root: Optional[Path] = None) -> List[Path]:
    base = ROOT if root is None else root
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=base,
            capture_output=True,
            timeout=60,
            check=True,
        ).stdout.decode("utf-8", "surrogateescape")
        names = [n for n in out.split("\0") if n]
    except (OSError, subprocess.SubprocessError):
        names = []
    if names:
        return [base / n for n in names]
    files: List[Path] = []
    for p in base.rglob("*"):
        if SKIP_DIRS & set(p.relative_to(base).parts):
            continue
        try:
            if p.is_dir():
                continue
        except OSError:
            pass
        files.append(p)
    return files


def _denylist(extra_file: str = "") -> List[re.Pattern]:
    """Load denylist patterns with strict file-vs-inline separation.

    File sources (--denylist-file, WEAVE_GUARD_DENYLIST_FILE, WEAVE_GUARD_DENYLIST)
    always require a readable file and fail closed if missing or unreadable (even
    when the path has no extension or an uncommon suffix). Explicit inline terms
    belong exclusively in WEAVE_GUARD_DENYLIST_INLINE (newline or ':' separated).
    """
    raw: List[str] = []

    def load_file(path: str, source: str) -> None:
        p = Path(path)
        try:
            raw.extend(p.read_text(encoding="utf-8").splitlines())
        except OSError as exc:
            fail(f"denylist file from {source} is missing or unreadable: {path} ({exc})")

    path = extra_file or os.environ.get("WEAVE_GUARD_DENYLIST_FILE", "")
    if path:
        load_file(path, "--denylist-file" if extra_file else "WEAVE_GUARD_DENYLIST_FILE")

    legacy_path = os.environ.get("WEAVE_GUARD_DENYLIST", "")
    if legacy_path:
        load_file(legacy_path, "WEAVE_GUARD_DENYLIST")

    explicit_inline = os.environ.get("WEAVE_GUARD_DENYLIST_INLINE", "")
    if explicit_inline:
        for line in explicit_inline.splitlines():
            raw.extend(line.split(":"))

    pats: List[re.Pattern] = []
    for line in raw:
        term = line.strip()
        if term and not term.startswith("#"):
            pats.append(re.compile(re.escape(term), re.IGNORECASE))
    return pats


def _is_binary(p: Path) -> bool:
    if p.suffix.lower() in BINARY_SUFFIXES:
        return True
    with p.open("rb") as fh:
        return b"\x00" in fh.read(8192)


def check_sanitization(denylist_file: str = "", *, root: Optional[Path] = None) -> int:
    base = ROOT if root is None else root
    patterns = _denylist(denylist_file)
    scanned = 0
    for p in _tracked_files(base):
        parts = p.relative_to(base).parts
        if SKIP_DIRS & set(parts):
            continue
        rel = p.relative_to(base).as_posix()
        try:
            st = p.stat()
        except OSError as exc:
            fail(f"cannot stat scanned file {rel}: {exc}")
            continue
        if not _stat.S_ISREG(st.st_mode):
            continue
        in_package = parts[0] in PACKAGE_ROOTS
        if in_package and st.st_size > MAX_BYTES:
            fail(f"package file exceeds 5 MiB: {rel} ({st.st_size} bytes)")
        try:
            is_bin = _is_binary(p)
        except OSError as exc:
            fail(f"cannot read scanned file {rel}: {exc}")
            continue
        if is_bin:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            fail(f"cannot read scanned file {rel}: {exc}")
            continue
        scanned += 1
        for pat in patterns:
            if pat.search(text):
                fail(f"denylisted private identity in {rel}")
        if HOST_PATH_RE.search(text):
            fail(f"hardcoded host home path in {rel}")
        if WINDOWS_USER_PATH_RE.search(text):
            fail(f"hardcoded Windows user path in {rel}")
        m = PRIVATE_IP_RE.search(text)
        if m:
            fail(f"private IP literal {m.group(0)!r} in {rel}")
        if SECRET_RE.search(text):
            fail(f"possible secret token in {rel}")
        if in_package and ".co" in rel and "\x7fELF" in text:
            fail(f"binary artifact in package tree: {rel}")
    return scanned


def main(argv: Optional[List[str]] = None) -> int:
    ERRORS.clear()
    ap = argparse.ArgumentParser(description="Weave public repository sanitization guard")
    ap.add_argument("--check", action="store_true", help="run sanitization checks (default)")
    ap.add_argument("--sanitize-only", action="store_true", help="run sanitization checks only")
    ap.add_argument(
        "--denylist-file",
        default="",
        help="file of private identity literals to reject (kept outside the public repo)",
    )
    args = ap.parse_args(argv)
    scanned = check_sanitization(args.denylist_file)
    if ERRORS:
        print(f"guard: FAIL ({len(ERRORS)} issue(s))")
        for e in ERRORS:
            print(f"  - {e}")
        return 1
    print(f"guard: PASS (sanitized {scanned} tracked text files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
