"""The averaging output must never be one of its own input files."""

import os

import h5py
import numpy as np
import pytest

from xpcsviewer.fileIO.aps_8idi import key as hdf_key
from xpcsviewer.module import average_toolbox
from xpcsviewer.module.average_checks import (
    assert_destinations_local,
    check_output_not_input,
    fresh_file_mode,
    resolve_entry,
)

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


# ---------------------------------------------------------------------------
# Destinations are validated in the staged file before put writes anything.
# ---------------------------------------------------------------------------

TEMPORAL_MEAN = "/xpcs/temporal_mean"


def _tree(tmp_path, build):
    """Return (staged, external) with ``build(staged_file, external_path)`` applied."""
    external = tmp_path / "external.h5"
    with h5py.File(external, "w") as f:
        f.create_group("grp")
    staged = tmp_path / "staged.h5"
    with h5py.File(staged, "w") as f:
        f.create_group("xpcs")
        f.create_group("local")
        build(f, external)
    return str(staged), external


def test_plain_and_absent_parents_are_allowed(tmp_path):
    staged, _ = _tree(tmp_path, lambda f, ext: None)
    assert_destinations_local(staged, [SAXS_2D, "/new/deep/dataset", "top"])


def test_direct_external_link_parent_is_refused(tmp_path):
    def build(f, ext):
        f[TEMPORAL_MEAN] = h5py.ExternalLink(str(ext), "/grp")

    staged, external = _tree(tmp_path, build)
    before = external.read_bytes()
    with pytest.raises(ValueError, match="external"):
        assert_destinations_local(staged, [SAXS_2D])
    assert external.read_bytes() == before


def test_external_link_behind_a_soft_link_is_refused(tmp_path):
    def build(f, ext):
        f["hidden"] = h5py.ExternalLink(str(ext), "/grp")
        f[TEMPORAL_MEAN] = h5py.SoftLink("/hidden")

    staged, _ = _tree(tmp_path, build)
    with pytest.raises(ValueError, match="staged file"):
        assert_destinations_local(staged, [SAXS_2D])


def test_local_soft_link_parent_is_allowed(tmp_path):
    def build(f, ext):
        f[TEMPORAL_MEAN] = h5py.SoftLink("/local")

    staged, _ = _tree(tmp_path, build)
    assert_destinations_local(staged, [SAXS_2D])


def test_dangling_links_fail_closed(tmp_path):
    def build(f, ext):
        f["/xpcs/dangling"] = h5py.SoftLink("/nowhere")
        f["/xpcs/gone"] = h5py.ExternalLink(str(ext.parent / "absent.h5"), "/grp")

    staged, _ = _tree(tmp_path, build)
    for key in ("/xpcs/dangling/x", "/xpcs/gone/x"):
        with pytest.raises(ValueError):
            assert_destinations_local(staged, [key])


def test_a_dataset_parent_and_an_external_leaf_are_refused(tmp_path):
    def build(f, ext):
        f["xpcs/data"] = np.zeros(2)
        f["xpcs/leaf"] = h5py.ExternalLink(str(ext), "/grp")

    staged, _ = _tree(tmp_path, build)
    for key in ("/xpcs/data/x", "/xpcs/leaf"):
        with pytest.raises(ValueError):
            assert_destinations_local(staged, [key])


def test_every_key_is_checked_not_just_the_first(tmp_path):
    def build(f, ext):
        f["/xpcs/bad"] = h5py.ExternalLink(str(ext), "/grp")

    staged, _ = _tree(tmp_path, build)
    with pytest.raises(ValueError):
        assert_destinations_local(staged, ["/ok/x", "/xpcs/bad/y"])


def test_fresh_file_mode_is_what_a_new_file_gets(tmp_path):
    old = os.umask(0o027)
    try:
        independent = tmp_path / "independent"
        fd = os.open(independent, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
        os.close(fd)
        expected = os.stat(independent).st_mode & 0o7777
        assert fresh_file_mode(str(tmp_path)) == expected == 0o640
    finally:
        os.umask(old)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["independent"]
