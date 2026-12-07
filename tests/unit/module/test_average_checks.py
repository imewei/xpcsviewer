"""The averaging output must never be one of its own input files."""

import logging
import os
import sys

import h5py
import numpy as np
import pytest

from xpcsviewer.fileIO.aps_8idi import key as hdf_key
from xpcsviewer.module import average_toolbox
from xpcsviewer.module.average_checks import (
    accept_coords,
    assert_destinations_local,
    check_baseline,
    check_output_not_input,
    coords_of,
    fresh_file_mode,
    note_rejection,
    resolve_entry,
    same_coord,
    same_destination,
)

posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX mode/symlink semantics"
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


@posix_only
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


@posix_only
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


@posix_only  # Windows collapses ".." lexically, so the path is valid there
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


@posix_only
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


@posix_only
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


# ---------------------------------------------------------------------------
# One baseline test for every route; a file lacking the Q bin is rejected.
# ---------------------------------------------------------------------------


def test_baseline_inside_the_window_is_accepted():
    g2 = np.ones((5, 3))
    g2[:, 1] = 1.02
    ok, value, why = check_baseline(g2, 1, 3, 0.95, 1.05)
    assert ok and why is None
    assert type(value) is float
    assert value == pytest.approx(1.02)


@pytest.mark.parametrize("edge", [0.95, 1.05])
def test_baseline_at_a_window_edge_is_accepted(edge):
    ok, value, why = check_baseline(np.full((5, 2), edge), 1, 1, 0.95, 1.05)
    assert (ok, value, why) == (True, edge, None)


@pytest.mark.parametrize("outside", [0.9499, 1.1])
def test_baseline_outside_the_window_is_rejected(outside):
    ok, value, why = check_baseline(np.full((5, 2), outside), 0, 3, 0.95, 1.05)
    assert not ok
    assert value == pytest.approx(outside)
    assert why == f"baseline {outside} is outside [0.95, 1.05]"


def test_baseline_uses_only_the_last_window_rows():
    g2 = np.full((5, 1), 100.0)
    g2[-3:] = 1.0
    assert check_baseline(g2, 0, 3, 0.95, 1.05)[0]
    assert not check_baseline(g2, 0, 4, 0.95, 1.05)[0]


@pytest.mark.parametrize("q_idx", [3, 4, -1])
def test_a_missing_q_bin_is_rejected_not_tested_on_another_bin(q_idx):
    ok, value, why = check_baseline(np.ones((5, 3)), q_idx, 3, 0.95, 1.05)
    assert not ok
    assert np.isnan(value)
    assert why == f"has no Q bin {q_idx} (the file has 3 Q bins)"


def test_float32_baseline_equal_to_the_limit_is_accepted():
    g2 = np.full((5, 1), 0.95, dtype=np.float32)
    mean = np.mean(g2[-4:, 0])
    # premise: the float32 mean is the limit in float32, below it in float64
    assert mean == np.float32(0.95)
    assert float(mean) < 0.95

    ok, value, why = check_baseline(g2, 0, 4, 0.95, 1.05)

    assert (ok, why) == (True, None)
    assert value == float(np.float32(0.95))


def test_note_rejection_records_and_logs(caplog):
    caplog.set_level(logging.INFO, logger="xpcsviewer.module.average_checks")
    rejected = {}

    note_rejection(rejected, "a.h5", "has no Q bin 2 (the file has 1 Q bins)")

    assert rejected == {"a.h5": "has no Q bin 2 (the file has 1 Q bins)"}
    records = [r for r in caplog.records if "left out" in r.getMessage()]
    assert [(r.levelno, r.getMessage()) for r in records] == [
        (
            logging.WARNING,
            "average: a.h5 left out: has no Q bin 2 (the file has 1 Q bins)",
        )
    ]


# ---------------------------------------------------------------------------
# Coordinates: a later file must match the reference on every coordinate.
# ---------------------------------------------------------------------------

_DYN = {
    "t_el": np.array([1e-6, 2e-6, 4e-6]),
    "dqlist": np.array([0.001, 0.002, np.nan]),
    "dplist": np.array([0.0, 90.0]),
    "dynamic_index_mapping": np.array([0, 1, 2]),
    "dynamic_num_pts": np.array([3, 1]),
    "map_names": ["q", "phi"],
    "map_units": ["1/A", "degree"],
}


class _XF:
    """Attribute-faithful XpcsFile stand-in: unknown names raise AttributeError.

    ``dynamic_index_mapping`` and ``static_index_mapping`` live only on ``qmap``,
    as on a real ``XpcsFile`` (they are not in ``XpcsFile._QMAP_KEYS``).
    """

    _ON_QMAP = ("dynamic_index_mapping", "static_index_mapping")

    def __init__(self, qmap=None, **values):
        self.qmap = qmap
        for name, value in values.items():
            if name in self._ON_QMAP:
                setattr(self.qmap, name, value)
            else:
                setattr(self, name, value)

    def __getattr__(self, name):
        raise AttributeError(name)


def _dyn(**changes):
    coords = {
        name: np.array(v) if name != "map_names" else v for name, v in _DYN.items()
    }
    coords.update(changes)
    return coords


def test_identical_coordinates_are_accepted():
    ref = {}
    assert accept_coords(ref, "a.h5", _dyn()) is None
    assert ref["path"] == "a.h5"
    assert accept_coords(ref, "b.h5", _dyn()) is None


def test_nan_in_the_same_positions_and_roundoff_are_accepted():
    ref = {}
    accept_coords(ref, "a.h5", _dyn())
    later = _dyn(
        t_el=_DYN["t_el"] * (1 + 1e-9), dqlist=np.array([0.001, 0.002, np.nan])
    )
    assert accept_coords(ref, "b.h5", later) is None


@pytest.mark.parametrize(
    "name, value",
    [
        ("t_el", np.array([1e-6, 2e-6, 8e-6])),
        ("dqlist", np.array([0.001, 0.003, np.nan])),
        ("dqlist", np.array([0.001, 0.002, 0.003])),  # NaN only in one file
        ("map_units", ["1/nm", "degree"]),
        ("dynamic_index_mapping", np.array([0, 2, 1])),
        ("t_el", np.array([1e-6, 2e-6])),  # another length: never broadcast
        ("t_el", None),  # resolves in only one file
    ],
)
def test_a_differing_coordinate_is_rejected_by_name(name, value):
    ref = {}
    accept_coords(ref, "a.h5", _dyn())

    why = accept_coords(ref, "b.h5", _dyn(**{name: value}))

    assert why is not None and name in why
    assert ref["path"] == "a.h5"  # the reference is unchanged


def test_relative_difference_above_the_tolerance_is_rejected():
    assert not same_coord("t_el", np.array([1.0]), np.array([1.0 + 1e-5]))
    assert same_coord("t_el", np.array([1.0]), np.array([1.0 + 1e-9]))


def test_index_mappings_compare_exactly():
    assert not same_coord("dqmap", np.array([1.0, 2.0]), np.array([1.0, 2.0 + 1e-9]))


def test_shapes_are_compared_before_values():
    assert not same_coord("bcx", np.array([1.0]), np.array([1.0, 1.0]))
    assert not same_coord("mask", np.ones((2, 2)), np.ones((1, 2, 2)))


def test_a_coordinate_absent_from_both_files_matches():
    assert same_coord("t_el", None, None)
    assert not same_coord("t_el", None, np.array([1.0]))


def test_detector_beam_centre_is_compared():
    ref = {}
    accept_coords(ref, "a.h5", {"bcx": 512.0, "bcy": 300.0})
    why = accept_coords(ref, "b.h5", {"bcx": 513.0, "bcy": 300.0})
    assert why is not None and "bcx" in why


def test_coords_of_picks_the_coordinates_of_each_field():
    xf = _XF(qmap=type("Q", (), {})(), t_el=np.ones(2), bcx=1.0, sqlist=np.ones(2))

    assert set(coords_of(xf, ["g2"])) == {
        "t_el",
        "dqlist",
        "dplist",
        "dynamic_index_mapping",
        "dynamic_num_pts",
        "map_names",
        "map_units",
    }
    assert set(coords_of(xf, ["saxs_2d"])) == {
        "bcx",
        "bcy",
        "det_dist",
        "pixel_size",
        "X_energy",
        "mask",
        "dqmap",
        "sqmap",
    }
    assert "static_index_mapping" in coords_of(xf, ["saxs_1d"])
    g2_names = set(coords_of(xf, ["G2"]))
    assert {"t_el", "bcx"} <= g2_names and "sqlist" not in g2_names
    assert {"t_el", "bcx", "sqlist"} <= set(coords_of(xf, ["something_else"]))


def test_coords_of_falls_back_to_the_qmap():
    qmap = type("Q", (), {})()
    xf = _XF(qmap=qmap, dynamic_index_mapping=np.array([3, 4]))
    assert getattr(xf, "dynamic_index_mapping", None) is None  # as on XpcsFile

    coords = coords_of(xf, ["g2"])

    np.testing.assert_array_equal(coords["dynamic_index_mapping"], [3, 4])
    assert coords["t_el"] is None


def test_coords_of_tolerates_a_file_without_a_qmap():
    class _Bare:
        t_el = np.ones(2)

    assert coords_of(_Bare(), ["g2"])["dynamic_index_mapping"] is None


def _qmap_file(path, mapping):
    from xpcsviewer.fileIO.qmap_utils import QMap

    nexus = hdf_key["nexus"]
    with h5py.File(path, "w") as f:
        for name in ("mask", "dqmap", "sqmap"):
            f[nexus[name]] = np.ones((4, 4), dtype=np.int32)
        if mapping is not None:
            f[nexus["dynamic_index_mapping"]] = mapping
    return _XF(qmap=QMap(str(path)))


def test_stored_index_mapping_differing_from_another_is_rejected(tmp_path):
    a = _qmap_file(tmp_path / "a.h5", np.arange(10))
    b = _qmap_file(tmp_path / "b.h5", np.arange(10)[::-1].copy())
    ref = {}
    accept_coords(ref, "a.h5", coords_of(a, ["g2"]))

    why = accept_coords(ref, "b.h5", coords_of(b, ["g2"]))

    assert why is not None and "dynamic_index_mapping" in why


def test_limitation_stored_mapping_equal_to_the_qmap_default_matches_an_absent_one(
    tmp_path,
):
    """Known limitation (spec): QMap fills an absent mapping with its default
    (``np.arange(10)``), so a file that stores exactly that default cannot be told
    apart from one that stores nothing. Detecting placeholder maps is a non-goal."""
    stored = _qmap_file(tmp_path / "a.h5", np.arange(10))
    absent = _qmap_file(tmp_path / "b.h5", None)
    ref = {}
    accept_coords(ref, "a.h5", coords_of(stored, ["g2"]))

    assert accept_coords(ref, "b.h5", coords_of(absent, ["g2"])) is None


# ---------------------------------------------------------------------------
# Two jobs write the same file when their destinations are the same.
# ---------------------------------------------------------------------------


def test_same_destination_equal_entries(tmp_path):
    entry = str(tmp_path / "x.h5")  # absent: compared by path
    assert same_destination(entry, entry)
    assert not same_destination(entry, str(tmp_path / "y.h5"))


@posix_only
def test_same_destination_through_a_link_or_a_hard_link(tmp_path):
    target = tmp_path / "t.h5"
    target.write_bytes(b"x")
    (tmp_path / "soft.h5").symlink_to(target)
    os.link(target, tmp_path / "hard.h5")
    assert same_destination(str(tmp_path / "soft.h5"), str(target))
    assert same_destination(str(tmp_path / "hard.h5"), str(target))


@posix_only
def test_same_destination_through_a_dangling_link(tmp_path):
    (tmp_path / "soft.h5").symlink_to(tmp_path / "absent.h5")
    assert same_destination(str(tmp_path / "soft.h5"), str(tmp_path / "absent.h5"))


def test_same_destination_unknown_is_never_the_same(tmp_path):
    assert not same_destination(None, str(tmp_path / "x.h5"))
    assert not same_destination(None, None)
