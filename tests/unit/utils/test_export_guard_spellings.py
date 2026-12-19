"""ExportGuard: two spellings of one directory, and iterator inputs."""

import os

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


def _identity(path):
    st = os.stat(path)
    return (st.st_dev, st.st_ino)


def test_an_obsolete_input_path_does_not_block_an_unrelated_export(tmp_path):
    (tmp_path / "old").mkdir()
    run = tmp_path / "old" / "run.h5"
    run.write_bytes(b"x")
    identity = _identity(run)
    (tmp_path / "old").rename(tmp_path / "moved")
    (tmp_path / "old").write_bytes(b"now a regular file")
    guard = ExportGuard([run], [identity])  # the path is obsolete, the inode is not
    other = tmp_path / "out" / "report.pdf"
    other.parent.mkdir()
    assert guard.claim(other) == str(other)
    # the captured inode still protects the moved file
    with pytest.raises(ExportCollisionError):
        guard.claim(tmp_path / "moved" / "run.h5")


def test_an_obsolete_input_path_below_a_file_does_not_block(tmp_path):
    (tmp_path / "old" / "sub").mkdir(parents=True)
    run = tmp_path / "old" / "sub" / "run.h5"
    run.write_bytes(b"x")
    identity = _identity(run)
    (tmp_path / "old").rename(tmp_path / "moved")
    (tmp_path / "old").write_bytes(b"now a regular file")  # old/sub is ENOTDIR
    guard = ExportGuard([run], [identity])
    guard.claim(tmp_path / "report.pdf")
    with pytest.raises(ExportCollisionError):
        guard.claim(tmp_path / "moved" / "sub" / "run.h5")


def test_an_obsolete_input_path_with_a_missing_parent_does_not_block(tmp_path):
    (tmp_path / "old").mkdir()
    run = tmp_path / "old" / "run.h5"
    run.write_bytes(b"x")
    identity = _identity(run)
    (tmp_path / "old").rename(tmp_path / "moved")
    guard = ExportGuard([run], [identity])
    guard.claim(tmp_path / "report.pdf")
    with pytest.raises(ExportCollisionError):
        guard.claim(tmp_path / "moved" / "run.h5")


@pytest.mark.skipif(
    os.name == "nt",
    reason="precaution, not observed: Win32 may report a path through a file as "
    "not found (ENOENT), which reads as absent here, not as ENOTDIR",
)
def test_a_destination_below_a_file_is_still_refused(tmp_path):
    (tmp_path / "file").write_bytes(b"x")
    with pytest.raises(ExportCollisionError, match="cannot be opened"):
        ExportGuard().claim(tmp_path / "file" / "sub" / "q.pdf")
