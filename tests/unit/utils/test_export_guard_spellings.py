"""ExportGuard: two spellings of one directory, and iterator inputs."""

import pytest

from xpcsviewer.utils import export_guard
from xpcsviewer.utils.export_guard import ExportCollisionError, ExportGuard


@pytest.fixture
def unnormalized_paths(monkeypatch):
    """A volume on which the path text is all there is to compare: no symlink or
    letter-case resolution (``realpath`` is ``abspath``), as on a case-insensitive
    file system where ``Results`` and ``results`` are one directory."""
    monkeypatch.setattr(export_guard.os.path, "realpath", export_guard.os.path.abspath)


def test_two_spellings_of_one_absent_leaf_collide_through_the_parent_identity(
    tmp_path, unnormalized_paths
):
    from tests.unit.simplemask.conftest import symlink_or_skip

    (tmp_path / "Results").mkdir()
    symlink_or_skip(tmp_path / "results", "Results")  # stands for the same directory
    guard = ExportGuard()
    guard.claim(tmp_path / "Results" / "q.pdf", "the partition")
    with pytest.raises(ExportCollisionError):
        guard.claim(tmp_path / "results" / "q.pdf", "the report")


def test_different_directories_do_not_collide(tmp_path, unnormalized_paths):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    guard = ExportGuard()
    guard.claim(tmp_path / "a" / "q.pdf")
    guard.claim(tmp_path / "b" / "q.pdf")


@pytest.mark.parametrize("container", [list, tuple, iter, lambda xs: (x for x in xs)])
@pytest.mark.parametrize(
    "given, claimed",
    [
        ("A.pdf", "A.pdf"),  # exact
        ("A.pdf", "a.pdf"),  # letter case
        ("caf\u00e9.pdf", "cafe\u0301.pdf"),  # NFC against NFD
    ],
)
def test_inputs_behave_alike_whatever_container_they_come_in(
    tmp_path, container, given, claimed
):
    guard = ExportGuard(container([tmp_path / given]))
    with pytest.raises(ExportCollisionError):
        guard.claim(tmp_path / claimed)
