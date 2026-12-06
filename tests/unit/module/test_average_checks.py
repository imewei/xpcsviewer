"""The averaging output must never be one of its own input files."""

import os

import h5py
import numpy as np
import pytest

from xpcsviewer.fileIO.aps_8idi import key as hdf_key
from xpcsviewer.module import average_toolbox
from xpcsviewer.module.average_checks import check_output_not_input, resolve_entry

SAXS_2D = hdf_key["nexus"]["saxs_2d"]


def _file(path, payload=b"input"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return str(path)


def test_same_path_is_refused(tmp_path):
    src = _file(tmp_path / "a.h5")
    with pytest.raises(ValueError, match="is an input file") as err:
        check_output_not_input(src, [src])
    assert src in str(err.value)


def test_relative_and_absolute_spellings_are_the_same_file(tmp_path, monkeypatch):
    src = _file(tmp_path / "a.h5")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="is an input file"):
        check_output_not_input("a.h5", [src])
    with pytest.raises(ValueError, match="is an input file"):
        check_output_not_input(src, ["./sub/../a.h5"])


def test_symlink_to_an_input_is_refused(tmp_path):
    src = _file(tmp_path / "a.h5")
    link = tmp_path / "link.h5"
    link.symlink_to(src)
    with pytest.raises(ValueError, match="is an input file"):
        check_output_not_input(str(link), [src])


def test_hard_link_to_an_input_is_refused(tmp_path):
    src = _file(tmp_path / "a.h5")
    twin = tmp_path / "twin.h5"
    os.link(src, twin)
    with pytest.raises(ValueError, match="is an input file"):
        check_output_not_input(str(twin), [src])


def test_nonexistent_output_beside_inputs_is_allowed(tmp_path):
    src = _file(tmp_path / "a.h5")
    check_output_not_input(str(tmp_path / "out.h5"), [src, str(tmp_path / "b.h5")])


def test_output_in_another_directory_is_allowed(tmp_path):
    src = _file(tmp_path / "in" / "a.h5")
    out = _file(tmp_path / "out" / "a.h5", b"old average")
    check_output_not_input(out, [src])


def test_no_inputs_never_collides():
    check_output_not_input("anything.h5", [])


def test_resolve_entry_follows_a_symlinked_parent_but_not_the_leaf(tmp_path):
    (tmp_path / "b" / "inside").mkdir(parents=True)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "via").symlink_to(tmp_path / "b" / "inside")
    real = tmp_path.resolve()
    assert resolve_entry(str(tmp_path / "a" / "via" / ".." / "absent.h5")) == str(
        real / "b" / "absent.h5"
    )
    leaf = tmp_path / "a" / "leaf.h5"
    leaf.symlink_to(tmp_path / "b" / "x.h5")
    assert resolve_entry(str(leaf)) == str(real / "a" / "leaf.h5")


def test_resolve_entry_refuses_a_missing_parent_followed_by_dotdot(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_entry(str(tmp_path / "missing" / ".." / "out.h5"))


def test_unresolvable_input_operand_is_left_out(tmp_path):
    out = _file(tmp_path / "out.h5")
    # no FileNotFoundError, and only the abspath identity (tmp_path/x.h5) remains
    check_output_not_input(out, [str(tmp_path / "missing" / ".." / "x.h5")])
    with pytest.raises(ValueError, match="is an input file"):
        check_output_not_input(out, [str(tmp_path / "missing" / ".." / "out.h5")])


@pytest.fixture
def aliased_tree(tmp_path):
    """a/via -> b/inside; a/source.h5 and b/source.h5 both exist."""
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        with h5py.File(tmp_path / name / "source.h5", "w") as f:
            f[SAXS_2D] = np.zeros((1, 2, 2))
    (tmp_path / "b" / "inside").mkdir()
    (tmp_path / "a" / "via").symlink_to(tmp_path / "b" / "inside")
    return tmp_path


@pytest.mark.parametrize("out_dir", ["a", "b"])
def test_both_identities_of_an_input_are_protected(aliased_tree, out_dir):
    """The pooled reader opens abspath (a/source.h5); a direct open b/source.h5."""
    save_path = aliased_tree / out_dir / "source.h5"
    before = save_path.read_bytes()

    with pytest.raises(ValueError, match="is an input file"):
        average_toolbox.do_average(
            ["via/../source.h5"],
            work_dir=str(aliased_tree / "a"),
            save_path=str(save_path),
            fields=["saxs_2d"],
            n_jobs=2,
        )

    assert save_path.read_bytes() == before
    assert sorted(p.name for p in save_path.parent.iterdir() if ".tmp" in p.name) == []
