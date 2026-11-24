"""Explicit temporary storage for tests of worktree-contained proof stores."""
from pathlib import Path
import tempfile

import pytest

import _certification_policy as research


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def worktree_tmp_path():
    """Own a short, unique directory without changing pytest's default temp."""
    parent = ROOT / ".superpowers"
    if not parent.resolve().is_relative_to(ROOT):
        raise ValueError("Test scratch parent must remain in this worktree")
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pt-", dir=parent) as name:
        yield Path(name)


class _WorktreeTempFactory:
    def __init__(self, parent):
        self.parent = parent

    def mktemp(self, basename):
        if not basename or Path(basename).name != basename or basename in (".", ".."):
            raise ValueError("Temporary directory basename must be one path component")
        return Path(tempfile.mkdtemp(prefix=basename + "-", dir=self.parent))


@pytest.fixture
def worktree_tmp_path_factory(worktree_tmp_path):
    """Create children owned by the per-test temporary-directory fixture."""
    return _WorktreeTempFactory(worktree_tmp_path)

# These test files are sealed evidence. Bind local fixture aliases without
# changing their recorded bytes or pytest's fixtures in unrelated modules.
_WORKTREE_STORAGE_MODULES = {
    "test_layered_facet_v2_accuracy_pilots.py",
    "test_layered_facet_v2_accuracy_candidate.py",
    "test_layered_facet_v2_accuracy_candidate_streaming.py",
    "test_layered_facet_v2_accuracy_candidate_orchestration.py",
}


def _contained_path(worktree_tmp_path):
    return worktree_tmp_path


def _contained_factory(worktree_tmp_path_factory):
    return worktree_tmp_path_factory


class _ResearchTestModule(pytest.Module):
    def collect(self):
        if self.path.name in research.WINDOWS_MODULES and not research.WINDOWS:
            pytest.skip("Windows process API required", allow_module_level=True)
        if self.path.name in research.CERTIFICATION_MODULES:
            research.require_flint()
        if self.path.name not in _WORKTREE_STORAGE_MODULES:
            return super().collect()
        for name, function in (("tmp_path", _contained_path),
                               ("tmp_path_factory", _contained_factory)):
            owner = (str(Path(__file__).resolve()), name)
            if hasattr(self.obj, name):
                if getattr(getattr(self.obj, name), "_muss_worktree_alias", None) == owner:
                    continue
                raise ValueError("Sealed storage test already defines fixture " + name)
            alias = pytest.fixture(name=name)(function)
            alias._muss_worktree_alias = owner
            setattr(self.obj, name, alias)
        return super().collect()


def pytest_pycollect_makemodule(module_path, parent):
    if module_path.name in _WORKTREE_STORAGE_MODULES | research.CERTIFICATION_MODULES | research.WINDOWS_MODULES:
        return _ResearchTestModule.from_parent(parent, path=module_path)


def pytest_addoption(parser):
    parser.addoption("--run-frozen-certification", action="store_true",
        help="Run historical certificate tests after strict source/runtime/binary preflight")


def pytest_sessionstart(session):
    if session.config.getoption("--run-frozen-certification"):
        research.validate_frozen_environment(ROOT)


def pytest_collection_modifyitems(config, items):
    enabled = config.getoption("--run-frozen-certification")
    for item in items:
        windows, frozen = research.test_requirements(
            item.path.name, getattr(item, "originalname", None) or item.name, item.fixturenames)
        windows = windows or item.get_closest_marker("windows_only") is not None
        frozen = frozen or item.get_closest_marker("frozen_certification") is not None
        if windows:
            item.add_marker(pytest.mark.windows_only)
            if not research.WINDOWS:
                item.add_marker(pytest.mark.skip(reason="Windows process API required"))
        if frozen:
            item.add_marker(pytest.mark.frozen_certification)
            if not enabled:
                item.add_marker(pytest.mark.skip(
                    reason="Historical certificate: opt in with --run-frozen-certification"))
