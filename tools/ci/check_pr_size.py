#!/usr/bin/env python3
"""PR size and hygiene gate: enforce <= 500 changed lines (excluding 100% renames)."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

MAX_BLOB_BYTES = 5 * 1024 * 1024
LEAK_PATTERNS = (
    ("unix_home_path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+")),
    ("internal_mail_host", re.compile(r"\b[a-z0-9]+-mail-\d+\b")),
)


def parse_numstat(text: str) -> Tuple[int, int, List[Dict[str, object]]]:
    added = 0
    deleted = 0
    entries: List[Dict[str, object]] = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        parts = raw.split("\t", 2)
        if len(parts) != 3:
            continue
        a_str, d_str, path = parts
        is_binary = (a_str == "-" or d_str == "-")
        a = 0 if is_binary else int(a_str)
        d = 0 if is_binary else int(d_str)
        added += a
        deleted += d
        entries.append({"path": path, "added": a, "deleted": d, "binary": is_binary})
    return added, deleted, entries


def scan_added_lines(diff_text: str) -> List[str]:
    errors: List[str] = []
    current_file = "<unknown>"
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:]
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        if current_file.endswith(("check_pr_size.py", "test_check_pr_size.py")):
            continue
        payload = line[1:]
        for label, pat in LEAK_PATTERNS:
            if pat.search(payload):
                errors.append(f"{current_file}: forbidden {label} match in added line")
                break
    return errors


def check_repo_diff(
    repo: Path,
    base: str,
    head: str = "HEAD",
    *,
    max_lines: int = 500,
    max_blob_bytes: int = MAX_BLOB_BYTES,
) -> Tuple[bool, List[str], Dict[str, object]]:
    diff_range = f"{base}...{head}"
    numstat = subprocess.run(
        ["git", "-C", str(repo), "diff", "--numstat", "--find-renames=100%", diff_range],
        capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    added, deleted, entries = parse_numstat(numstat)
    total = added + deleted
    errors: List[str] = []

    if total > max_lines:
        errors.append(f"diff size {total} (+{added}/-{deleted}) exceeds max_lines={max_lines}")

    name_status = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-status", "--find-renames=100%", diff_range],
        capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout
    for raw in name_status.splitlines():
        cols = raw.split("\t")
        if len(cols) < 2:
            continue
        status = cols[0]
        target = cols[-1]
        if target.endswith(".tex"):
            errors.append(f"refusing edit to LaTeX file: {target}")
        if status.startswith(("A", "M", "C", "R")):
            sz_proc = subprocess.run(
                ["git", "-C", str(repo), "cat-file", "-s", f"{head}:{target}"],
                capture_output=True, text=True, encoding="utf-8",
            )
            if sz_proc.returncode == 0 and int(sz_proc.stdout.strip()) > max_blob_bytes:
                errors.append(f"blob exceeds {max_blob_bytes} bytes: {target}")

    patch = subprocess.run(
        ["git", "-C", str(repo), "diff", "--unified=0", "--find-renames=100%", diff_range],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    ).stdout
    errors.extend(scan_added_lines(patch))

    summary = {
        "base": base,
        "head": head,
        "added": added,
        "deleted": deleted,
        "total": total,
        "files": len(entries),
        "max_lines": max_lines,
    }
    return (len(errors) == 0), errors, summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=".", help="git repository path")
    ap.add_argument("--base", default="refactor/unified", help="base ref")
    ap.add_argument("--head", default="HEAD", help="head ref")
    ap.add_argument("--max-lines", type=int, default=500, help="max added + deleted lines")
    args = ap.parse_args(argv)
    ok, errors, summary = check_repo_diff(
        Path(args.repo), args.base, args.head, max_lines=args.max_lines,
    )
    if ok:
        print(
            f"check_pr_size: PASS (+{summary['added']}/-{summary['deleted']} = "
            f"{summary['total']} <= {summary['max_lines']} across {summary['files']} files)"
        )
        return 0
    for err in errors:
        print(f"check_pr_size: FAIL: {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
