"""Pure-Python unit tests for scripts/release.py and setup.py packaging guards."""
from __future__ import annotations

import importlib.util
import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_release():
    spec = importlib.util.spec_from_file_location("weave_release_tested", ROOT / "scripts" / "release.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_fake_sdist(
    path: Path,
    extra_files: dict[str, bytes] | None = None,
    omit: str | None = None,
) -> None:
    files: dict[str, bytes] = {
        "weave_moe-0.1.0/LICENSE": b"MIT\n",
        "weave_moe-0.1.0/NOTICE": b"Third-party notices\n",
        "weave_moe-0.1.0/README.md": b"# Weave\n",
        "weave_moe-0.1.0/pyproject.toml": b"[project]\nname='weave-moe'\n",
        "weave_moe-0.1.0/setup.py": b"# setup\n",
        "weave_moe-0.1.0/MANIFEST.in": b"include LICENSE\n",
        "weave_moe-0.1.0/scripts/generate_pyi.py": b"# pyi\n",
        "weave_moe-0.1.0/third-party/cutlass/LICENSE.txt": b"BSD-3\n",
        "weave_moe-0.1.0/weave_moe/mega/hwprobe/mb.cu": b"// cu\n",
        "weave_moe-0.1.0/weave_moe/mega/hwprobe/mb.hip": b"// hip\n",
        "weave_moe-0.1.0/csrc/python_api.cpp": b"// cpp\n",
    }
    for i in range(100):
        files[f"weave_moe-0.1.0/third-party/cutlass/include/cute/h{i}.hpp"] = b"// h\n"
    for i in range(600):
        files[f"weave_moe-0.1.0/third-party/cutlass/include/cutlass/h{i}.h"] = b"// h\n"
    for i in range(20):
        files[f"weave_moe-0.1.0/third-party/deep_jit/include/h{i}.hpp"] = b"// h\n"
    for i in range(28):
        files[f"weave_moe-0.1.0/weave_moe/mega/profiles/p{i}.json"] = b"{}\n"
    # Every count sits exactly at the minimum docs/PACKAGING.md publishes, so that
    # dropping one member is enough to turn the audit red.
    for i in range(14):
        files[f"weave_moe-0.1.0/weave_moe/include/deep_gemm/impls/amd/ep8/f{i}.hpp"] = b"// a\n"
    for i in range(40):
        files[f"weave_moe-0.1.0/weave_moe/include/deep_gemm/impls/amd/ep16/f{i}.hpp"] = b"// a\n"
    files["weave_moe-0.1.0/weave_moe/include/deep_gemm/impls/amd/ep8/build_one.sh"] = b"#!/bin/bash\n"
    if extra_files:
        files.update(extra_files)
    with tarfile.open(path, "w:gz") as tf:
        for name, data in files.items():
            if omit and omit in name:
                continue
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def _make_fake_wheel(
    path: Path,
    extra_files: dict[str, bytes] | None = None,
    omit: str | None = None,
) -> None:
    files: dict[str, bytes] = {
        "weave_moe/__init__.py": b"__version__ = '0.1.0'\n",
        "weave_moe/_C.pyi": b"# stub\n",
        "weave_moe/THIRD_PARTY_LICENSES": b"NOTICE\n",
        "weave_moe-0.1.0.dist-info/licenses/LICENSE": b"MIT\n",
        "weave_moe/mega/hwprobe/mb.cu": b"// cu\n",
        "weave_moe/mega/hwprobe/mb.hip": b"// hip\n",
    }
    for i in range(28):
        files[f"weave_moe/mega/profiles/p{i}.json"] = b"{}\n"
    for i in range(15):
        files[f"weave_moe/include/deep_gemm/impls/amd/ep8/f{i}.hpp"] = b"// a\n"
    for i in range(40):
        files[f"weave_moe/include/deep_gemm/impls/amd/ep16/f{i}.hpp"] = b"// a\n"
    if extra_files:
        files.update(extra_files)
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            if omit and omit in name:
                continue
            zf.writestr(name, data)


def test_release_check_sdist_accepts_clean_and_rejects_leaks(tmp_path: Path) -> None:
    rel = _load_release()
    clean = tmp_path / "weave_moe-0.1.0.tar.gz"
    _make_fake_sdist(clean)
    res = rel.check_sdist(clean)
    assert res["ok"] is True, res

    bad_dir = tmp_path / "bad_dir.tar.gz"
    _make_fake_sdist(bad_dir, {"weave_moe-0.1.0/results/secret.json": b"{}"})
    assert rel.check_sdist(bad_dir)["ok"] is False

    bad_crlf = tmp_path / "bad_crlf.tar.gz"
    _make_fake_sdist(
        bad_crlf,
        {"weave_moe-0.1.0/weave_moe/include/deep_gemm/impls/amd/ep8/build_one.sh": b"#!/bin/bash\r\necho hi\r\n"},
    )
    res_crlf = rel.check_sdist(bad_crlf)
    assert res_crlf["ok"] is False and res_crlf["crlf_sh"]

    bad_san = tmp_path / "bad_san.tar.gz"
    _make_fake_sdist(bad_san, {"weave_moe-0.1.0/weave_moe/leak.py": ("PATH = '" + "/" + "opt/conda/envs/x'\n").encode()})
    res_san = rel.check_sdist(bad_san)
    assert res_san["ok"] is False and res_san["sanitize_hits"]


def test_release_check_wheel_accepts_clean_rocm_and_rejects_leaks(tmp_path: Path) -> None:
    rel = _load_release()
    clean = tmp_path / "weave_moe-0.1.0-py3-none-any.whl"
    _make_fake_wheel(clean)
    res = rel.check_wheel(clean)
    assert res["ok"] is True and res["is_cuda_wheel"] is False

    bad = tmp_path / "bad.whl"
    _make_fake_wheel(bad, {"weave_moe/leak.py": ("SKU = '" + "L" + "20X_SAMPLE'\n").encode()})
    assert rel.check_wheel(bad)["ok"] is False


def test_release_check_requires_amd_ep16_sources(tmp_path: Path) -> None:
    """docs/PACKAGING.md promises EP16 sources; a MANIFEST regression must not pass."""
    rel = _load_release()
    sdist = tmp_path / "weave_moe-0.1.0.tar.gz"
    _make_fake_sdist(sdist, omit="/amd/ep16/")
    res = rel.check_sdist(sdist)
    assert res["ok"] is False and res["counts"]["amd_ep16"] == 0, res

    wheel = tmp_path / "weave_moe-0.1.0-py3-none-any.whl"
    _make_fake_wheel(wheel, omit="/amd/ep16/")
    res_w = rel.check_wheel(wheel)
    assert res_w["ok"] is False and res_w["counts"]["amd_ep16"] == 0, res_w


def test_release_check_wheel_requires_the_installed_third_party_notices(tmp_path: Path) -> None:
    """NOTICE says the wheel carries weave_moe/THIRD_PARTY_LICENSES; hold it to that."""
    rel = _load_release()
    wheel = tmp_path / "weave_moe-0.1.0-py3-none-any.whl"
    _make_fake_wheel(wheel, omit="THIRD_PARTY_LICENSES")
    res = rel.check_wheel(wheel)
    assert res["ok"] is False, res
    assert res["missing_required"] == ["weave_moe/THIRD_PARTY_LICENSES"], res


def test_release_check_requires_hwprobe_sources_by_name(tmp_path: Path) -> None:
    """A count of 2 is not enough: hwprobe compiles mb.cu / mb.hip specifically."""
    rel = _load_release()
    renamed = {
        "weave_moe-0.1.0/weave_moe/mega/hwprobe/other.cu": b"// cu\n",
        "weave_moe-0.1.0/weave_moe/mega/hwprobe/other.hip": b"// hip\n",
    }
    sdist = tmp_path / "weave_moe-0.1.0.tar.gz"
    _make_fake_sdist(sdist, renamed, omit="/hwprobe/mb.")
    res = rel.check_sdist(sdist)
    assert res["counts"]["hwprobe"] == 2 and res["ok"] is False, res
    assert res["missing_required"] == [
        "/weave_moe/mega/hwprobe/mb.cu", "/weave_moe/mega/hwprobe/mb.hip",
    ], res

    wheel = tmp_path / "weave_moe-0.1.0-py3-none-any.whl"
    _make_fake_wheel(
        wheel,
        {"weave_moe/mega/hwprobe/other.cu": b"// cu\n", "weave_moe/mega/hwprobe/other.hip": b"// hip\n"},
        omit="/hwprobe/mb.",
    )
    res_w = rel.check_wheel(wheel)
    assert res_w["counts"]["hwprobe"] == 2 and res_w["ok"] is False, res_w


def _drop_one_member(archive: Path, substring: str) -> None:
    """Rewrite an archive without the first member whose name contains substring."""
    if archive.suffix == ".gz":
        with tarfile.open(archive, "r:gz") as tf:
            members = [(m, tf.extractfile(m).read() if m.isfile() else None) for m in tf.getmembers()]
        dropped = False
        with tarfile.open(archive, "w:gz") as tf:
            for m, data in members:
                if not dropped and substring in m.name and m.isfile():
                    dropped = True
                    continue
                tf.addfile(m, io.BytesIO(data) if data is not None else None)
        assert dropped, substring
    else:
        with zipfile.ZipFile(archive) as zf:
            members = [(i, zf.read(i)) for i in zf.infolist() if not i.is_dir()]
        dropped = False
        with zipfile.ZipFile(archive, "w") as zf:
            for i, data in members:
                if not dropped and substring in i.filename:
                    dropped = True
                    continue
                zf.writestr(i, data)
        assert dropped, substring


def _packaging_doc_row(label: str) -> list[str]:
    text = (ROOT / "docs" / "PACKAGING.md").read_text(encoding="utf-8")
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().split("|")]
        if len(cells) > 3 and cells[1] == label:
            return cells[2:-1]
    raise AssertionError(f"docs/PACKAGING.md has no audit table row {label!r}")


def test_packaging_doc_required_names_match_the_audit(tmp_path: Path) -> None:
    """The guide's 'Required by name' row must be exactly what the two audits enforce."""
    import re

    rel = _load_release()
    sdist_doc, wheel_doc = _packaging_doc_row("Required by name")

    def tokens(cell: str) -> set[str]:
        return set(re.findall(r"`([^`]+)`", cell))

    # Every name the guide lists must be load-bearing: omitting it has to fail the audit.
    for doc_cell, suffix, make, check in (
        (sdist_doc, ".tar.gz", _make_fake_sdist, rel.check_sdist),
        (wheel_doc, ".whl", _make_fake_wheel, rel.check_wheel),
    ):
        listed = tokens(doc_cell)
        assert listed, doc_cell
        for token in sorted(listed):
            probe = tmp_path / f"probe_{abs(hash(token))}{suffix}"
            make(probe, omit=token)
            res = check(probe)
            assert res["ok"] is False, f"{token} is documented as required but the audit passed: {res}"
            assert any(token in m for m in res["missing_required"]), res["missing_required"]


def test_packaging_doc_minimum_counts_are_the_real_thresholds(tmp_path: Path) -> None:
    """Each published '>=' must be the exact boundary: N passes, N-1 fails."""
    import re

    rel = _load_release()
    sdist_rows = {
        "CuTe / CUTLASS headers": ("/include/cute/", "/include/cutlass/"),
        "DeepJIT headers": ("/third-party/deep_jit/include/",),
        "Bundled `profiles/*.json`": ("/mega/profiles/",),
        "AMD EP8 / EP16 sources": ("/amd/ep8/", "/amd/ep16/"),
    }
    for label, substrings in sdist_rows.items():
        cell = _packaging_doc_row(label)[0]
        numbers = [int(n) for n in re.findall(r"\d+", cell)]
        assert len(numbers) == len(substrings), (label, cell)
        for n, sub in zip(numbers, substrings):
            archive = tmp_path / f"min_{abs(hash(sub))}.tar.gz"
            _make_fake_sdist(archive)
            assert rel.check_sdist(archive)["ok"] is True, f"{label}: fixture is below the published {n}"
            _drop_one_member(archive, sub)
            assert rel.check_sdist(archive)["ok"] is False, f"{label}: {n - 1} still passed, gate is weaker than documented"

    wheel_rows = {
        "Bundled `profiles/*.json`": ("/mega/profiles/",),
        "AMD EP8 / EP16 sources": ("/amd/ep8/", "/amd/ep16/"),
        "`_C.pyi`": ("_C.pyi",),
    }
    for label, substrings in wheel_rows.items():
        cell = _packaging_doc_row(label)[1]
        numbers = [int(n) for n in re.findall(r"\d+", cell)]
        assert len(numbers) == len(substrings), (label, cell)
        for n, sub in zip(numbers, substrings):
            archive = tmp_path / f"minw_{abs(hash(sub))}.whl"
            _make_fake_wheel(archive)
            assert rel.check_wheel(archive)["ok"] is True, f"{label}: fixture is below the published {n}"
            _drop_one_member(archive, sub)
            assert rel.check_wheel(archive)["ok"] is False, f"{label}: {n - 1} still passed, gate is weaker than documented"


def test_release_sanitizer_ignores_public_toolset_paths_and_own_pattern() -> None:
    rel = _load_release()
    benign = [
        '"/opt/rh/gcc-toolset-15/root/usr/bin/g++",',
        'CXX = "/opt/rh/gcc-toolset-13/root/usr/bin/g++"',
        r'("unix_home_path", re.compile(r"(?:/home/[A-Za-z0-9._-]+/|/root/[A-Za-z0-9._-]+/)")),',
    ]
    for text in benign:
        assert rel.FORBIDDEN_TEXT_RE.findall(text) == [], text


def test_release_sanitizer_still_catches_home_path_leaks() -> None:
    rel = _load_release()
    leaks = [
        "CACHE = '" + "/" + "root/builduser/work/weave'",
        'profile = "' + "/" + 'home/dev/profiles/hw.json"',
        "run --remote-dir " + "/" + "root/release_verify",
    ]
    for text in leaks:
        assert rel.FORBIDDEN_TEXT_RE.findall(text), text


def test_release_check_wheel_record_hashes_are_not_device_leaks(tmp_path: Path) -> None:
    rel = _load_release()
    record = (
        "weave_moe/__init__.py,sha256=" + "L" + "20LhY8SqMQ5MGYuYCo8,1234\n"
        "weave_moe/cli.py,sha256=abcDEF0123,56\n"
    )
    clean = tmp_path / "weave_moe-0.1.0-py3-none-any.whl"
    _make_fake_wheel(clean, {"weave_moe-0.1.0.dist-info/RECORD": record.encode()})
    res = rel.check_wheel(clean)
    assert res["ok"] is True, res

    leaked = tmp_path / "leaked.whl"
    _make_fake_wheel(
        leaked,
        {"weave_moe-0.1.0.dist-info/RECORD": ("weave_moe/" + "L" + "20X_sample.json,sha256=abc,1\n").encode()},
    )
    res_bad = rel.check_wheel(leaked)
    assert res_bad["ok"] is False and res_bad["sanitize_hits"]


def test_release_sanitizer_catches_internal_planning_references() -> None:
    rel = _load_release()
    for text in (
        "# Enforces COMMON_" + "RULES #6/#12",
        "see GOAL_" + "SPRINT Section B",
        "per REMOTE_" + "RULES section 4",
        "OSS_RELEASE_" + "PLAN.md",
        "requires --mbx-tool mbx_" + "fast.ps1",
        "cache under wv_" + "agents/work",
        # Prose citations use spaces, so the underscore forms alone let them through.
        "public API (OSS Release " + "Plan §4.3)",
        "must not enter committed files (publication " + "rule 7)",
    ):
        assert rel.FORBIDDEN_TEXT_RE.findall(text), text
    # Legitimate identifiers sharing a prefix must not be flagged.
    for text in ("REMOTE_PEER", "REMOTE_RANK_BASE", "COMMON_ROWS", "GOAL_SCORE",
                 "oss release checklist", "release planning", "publication schedule"):
        assert rel.FORBIDDEN_TEXT_RE.findall(text) == [], text
    # The sanitizer's own source must not trip it.
    own = (ROOT / "scripts" / "release.py").read_text(encoding="utf-8")
    assert rel.FORBIDDEN_TEXT_RE.findall(own) == []


def test_shipped_files_cite_no_internal_planning_documents() -> None:
    """The archive audit only sees a built sdist/wheel and prunes results/, docs/ and tools/,
    so a citation in a product docstring reached the public git tree unchecked. This holds the
    same line on the tree itself, over the product surface too, without needing a build."""
    rel = _load_release()
    dirs = ("weave_moe", "csrc", "results", "tools", "data", "docs", "scripts", "examples",
            "ablation", "baselines")
    root_files = (
        "README.md", "README_zh.md", "CHANGELOG.md", "CONTRIBUTING.md", "NOTICE",
        "setup.py", "pyproject.toml", "MANIFEST.in",
    )
    paths = [ROOT / n for n in root_files]
    for d in dirs:
        paths += [p for p in (ROOT / d).rglob("*") if p.is_file()]
    skip = {".png", ".pdf", ".jpg", ".jpeg", ".gz", ".whl", ".so", ".pyc", ".co", ".cubin", ".o"}
    hits = []
    scanned = 0
    for p in sorted(paths):
        if not p.is_file() or p.suffix in skip or "__pycache__" in p.parts:
            continue
        scanned += 1
        text = p.read_text(encoding="utf-8", errors="ignore")
        for pat in rel.FORBIDDEN_TEXT_RE.findall(text):
            hits.append(f"{p.relative_to(ROOT)}: {pat}")
    # Floor guards against the scan silently shrinking (731 files at the time of writing).
    assert scanned >= 700, f"expected the whole shipped surface, scanned {scanned}"
    assert not hits, "internal traces in shipped files:\n" + "\n".join(hits[:40])


def test_release_verify_targets_are_local_and_ssh_only(tmp_path: Path) -> None:
    rel = _load_release()
    (tmp_path / "weave_moe-0.1.0.tar.gz").write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="expected local or ssh:<host>"):
        rel.run_verify(
            target="mailbox:dev", outdir=tmp_path, remote_dir=str(tmp_path / "work"),
            remote_python=sys.executable, platform="auto", ep=0, remote_build_wheel=False,
            gpu_lock=None, gpu_wrapper=None, timeout_s=60, skip_hwprobe=True, skip_gpu=True,
        )
    with pytest.raises(SystemExit):
        rel.main(["--verify", "--mbx-tool", "x.ps1"])


def test_public_artifact_surface_passes_the_same_sanitizer_as_the_archives() -> None:
    """The sdist audit prunes results/, docs/, tools/, data/ and examples/, so its scan never
    sees them -- but the git repository is public and the same policy applies there. tests/,
    weave_moe/ and csrc/ are the other two review lanes' surface and are not scanned here."""
    rel = _load_release()
    dirs = ("results", "tools", "data", "ablation", "baselines", "scripts", "examples", "docs")
    root_files = (
        "README.md", "README_zh.md", "CONTRIBUTING.md", "CHANGELOG.md", "NOTICE", "LICENSE",
        "MANIFEST.in", "pyproject.toml", "setup.py", "CMakeLists.txt",
        "build.sh", "install.sh", "develop.sh",
    )
    paths = [ROOT / n for n in root_files]
    for d in dirs:
        paths += [p for p in (ROOT / d).rglob("*") if p.is_file()]
    skip = {".png", ".pdf", ".jpg", ".jpeg", ".gz", ".whl", ".so", ".pyc", ".co", ".cubin", ".o"}
    hits = []
    scanned = 0
    for p in sorted(paths):
        if not p.is_file() or p.suffix in skip or "__pycache__" in p.parts:
            continue
        scanned += 1
        text = p.read_text(encoding="utf-8", errors="ignore")
        for pats in rel.FORBIDDEN_TEXT_RE.findall(text):
            hits.append(f"{p.relative_to(ROOT)}: {pats}")
    # Floor guards against the scan silently shrinking. The raw-tuning-data prune
    # (results/costmodel summaries-only policy) reduced the public surface from ~304
    # to ~242 files; the restored per-cell validation receipts are included in that count.
    assert scanned >= 240, f"expected the whole public artifact surface, scanned {scanned}"
    assert not hits, f"internal traces in public files:\n" + "\n".join(hits[:40])


def test_notice_cited_source_paths_exist() -> None:
    """NOTICE attributes specific vendored files; a pruned file must not stay cited."""
    import re

    text = (ROOT / "NOTICE").read_text(encoding="utf-8")
    amd = ROOT / "weave_moe" / "include" / "deep_gemm" / "impls" / "amd"
    missing = []
    for token in re.findall(r"`([^`]+)`", text):
        if not token.endswith((".hpp", ".h", ".txt")):
            continue
        if token.startswith(("weave_moe/", "third-party/")):
            if not (ROOT / token).is_file():
                missing.append(token)
        elif not list(amd.rglob(token)):
            missing.append(token)
    assert not missing, f"NOTICE cites files that are not in the tree: {missing}"


def test_bundled_op_profile_filenames_match_their_hw_id() -> None:
    """verify_pkg derives the expected hw_ids from these filenames, so they must agree."""
    import json

    profiles = ROOT / "weave_moe" / "mega" / "profiles"
    ops = sorted(profiles.glob("op__*.json"))
    assert len(ops) >= 26, f"expected the bundled op profiles, found {len(ops)}"
    hw_ids = set()
    for path in ops:
        name_hw = path.name.split("__")[1]
        doc_hw = json.loads(path.read_text(encoding="utf-8"))["hw_id"]
        assert name_hw == doc_hw, f"{path.name}: filename {name_hw!r} != hw_id {doc_hw!r}"
        hw_ids.add(name_hw)
    assert hw_ids == {
        "sm103_nvidia_b300_148sm_ep4",
        "sm100_nvidia_b200_152sm_ep4",
        "sm90_nvidia_h20_78sm_ep8",
        "gfx942_amd_instinct_mi308x_80cu_ep8",
    }, hw_ids


def test_setup_submodule_guard_fails_loudly_on_empty_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("weave_setup_tested", ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(mod, "current_dir", str(tmp_path))
    with pytest.raises(RuntimeError, match="git submodule update --init --recursive"):
        mod._require_submodules_for_cuda("sdist", allow_vendored=False)
