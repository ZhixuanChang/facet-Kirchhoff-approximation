"""Native dependency tracking preserves localized compiler bytes safely."""
from pathlib import Path
import pytest
from tools import build_cuda_cpp as build


def test_localized_include_prefix_is_patched_after_cmake_generation(tmp_path):
    rules = tmp_path / "CMakeFiles" / "rules.ninja"
    rules.parent.mkdir()
    rules.write_bytes(b"rule compile\n  msvc_deps_prefix = MUSS_MSVC_INCLUDE_PREFIX_PLACEHOLDER\n")
    prefix = bytes.fromhex("d7a2d2e23a20b0fcbaacce c4bcfe3a20".replace(" ", ""))
    build.patch_msvc_dependency_prefix(tmp_path, prefix)
    assert rules.read_bytes() == b"rule compile\n  msvc_deps_prefix = " + prefix + b"\n"


def test_missing_dependency_marker_fails_instead_of_losing_header_tracking(tmp_path):
    rules = tmp_path / "CMakeFiles" / "rules.ninja"
    rules.parent.mkdir()
    rules.write_bytes(b"rule compile\n")
    with pytest.raises(RuntimeError, match="prefix"):
        build.patch_msvc_dependency_prefix(tmp_path, b"include: ")
