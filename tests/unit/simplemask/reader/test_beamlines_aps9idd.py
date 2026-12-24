"""Unit tests for reader/beamlines/aps_9idd.py."""

import os

import h5py
import numpy as np
import pytest

from xpcsviewer.simplemask.qmap import compute_qmap
from xpcsviewer.simplemask.reader import adapter, get_reader
from xpcsviewer.simplemask.reader.beamlines.aps_9idd import (
    METADATA_KEYMAPS,
    APS9IDDReader,
    get_nexus_metadata,
    get_stage_sign,
)
from xpcsviewer.simplemask.reader.exceptions import InvalidMetadataError
from xpcsviewer.simplemask.reader.io_utils import with_real_paths

RAW_9IDD = {  # SI units; _-prefixed keys are image positions and stage origins
    "energy": 10.92,
    "detector_distance": 0.228165,
    "pixel_size": 0.000172,
    "incident_angle": 0.2,
    "exposure_time": 1.0,
    "detector_x": 0.0,
    "detector_y": 0.0,
    "orientation": 0.0,
    "_bcx": 813.0,
    "_bcy": 1020.0,
    "_bc_det_x0": 0.0,
    "_bc_det_y0": 0.0,
    "_spx": 813.1,
    "_spy": 1050.2,
    "_sp_det_x0": 0.0,
    "_sp_det_y0": 0.0,
}


def write_9idd(tmp_path, *, sidecar=True, drop=(), **overrides):
    raw = {**RAW_9IDD, **overrides}
    data = tmp_path / "scan.h5"
    meta = tmp_path / "scan_metadata.hdf" if sidecar else data
    with h5py.File(data, "w") as f:
        f["/entry/data/data"] = np.full((3, 8, 10), 5, np.uint16)
    with h5py.File(meta, "a") as f:
        for key, hdf_path in METADATA_KEYMAPS.items():
            if key not in drop:
                f[hdf_path] = raw[key]
    return str(data)


@pytest.mark.parametrize(
    "rot,sign",
    [(0.0, 1), (0.09, 1), (180.0, -1), (-180.0, -1), (179.95, -1), (-180.05, -1)],
)
def test_stage_sign(rot, sign):
    assert get_stage_sign(rot) == sign


@pytest.mark.parametrize("rot", [90.0, 0.2, 179.8, 270.0])
def test_unsupported_orientation_raises(rot):
    with pytest.raises(InvalidMetadataError, match=str(rot)):
        get_stage_sign(rot)


def test_beam_center_follows_stage_shift(tmp_path):
    # _bcx=100, detector_x - _bc_det_x0 = 0.000172*5 m, pixel 0.000172 m, sign +1 -> 105.0
    md = get_nexus_metadata(
        write_9idd(tmp_path, detector_x=0.00086, _bc_det_x0=0.0, _bcx=100.0)
    )
    assert md["beam_center_x"] == pytest.approx(105.0)
    assert not any(k.startswith("_") for k in md)


def test_stage_shift_reverses_when_the_detector_is_rotated(tmp_path):
    md = get_nexus_metadata(
        write_9idd(tmp_path, detector_x=0.00086, _bcx=100.0, orientation=180.0)
    )
    assert md["beam_center_x"] == pytest.approx(95.0)


@pytest.mark.parametrize(
    "orientation,expected",
    [(0.0, (105.0, 208.0, 306.0, 407.0)), (180.0, (95.0, 192.0, 294.0, 393.0))],
)
def test_each_position_uses_its_own_image_point_and_stage_origin(
    tmp_path, orientation, expected
):
    px = 0.000172
    md = get_nexus_metadata(
        write_9idd(
            tmp_path,
            orientation=orientation,
            detector_x=5 * px,
            detector_y=10 * px,
            _bcx=100.0,
            _bcy=200.0,
            _bc_det_x0=0.0,
            _bc_det_y0=2 * px,
            _spx=300.0,
            _spy=400.0,
            _sp_det_x0=-px,
            _sp_det_y0=3 * px,
        )
    )
    keys = ("beam_center_x", "beam_center_y", "specular_x", "specular_y")
    assert tuple(md[k] for k in keys) == pytest.approx(expected)


def test_float32_storage_is_computed_in_float64(tmp_path):
    single = {k: np.float32(v) for k, v in RAW_9IDD.items()}
    md = get_nexus_metadata(write_9idd(tmp_path, **single))
    assert {type(v) for k, v in md.items() if k != "meta_fname"} == {float}


@pytest.mark.parametrize(
    "bad", [np.nan, np.inf, -np.inf, np.array([1.0, 2.0]), True, "12", 1 + 0j]
)
@pytest.mark.parametrize("key", ["energy", "incident_angle", "_sp_det_y0"])
def test_value_that_is_not_a_finite_real_scalar_is_refused(tmp_path, key, bad):
    with pytest.raises(InvalidMetadataError) as info:
        get_nexus_metadata(write_9idd(tmp_path, **{key: bad}))
    assert f"{key} ({METADATA_KEYMAPS[key]})" in str(info.value)


@pytest.mark.parametrize("bad", [0.0, -0.000172])
def test_non_positive_pixel_size_is_refused(tmp_path, bad):
    with pytest.raises(InvalidMetadataError, match="pixel_size.*x_pixel_size"):
        get_nexus_metadata(write_9idd(tmp_path, pixel_size=bad))


@pytest.mark.parametrize("sidecar", [True, False])
@pytest.mark.parametrize("key", ["incident_angle", "_spx"])
def test_missing_field_is_named_with_its_path(tmp_path, sidecar, key):
    data = write_9idd(tmp_path, sidecar=sidecar, drop=(key,))
    with pytest.raises(FileNotFoundError) as info:
        get_nexus_metadata(data)
    assert f"{key} ({METADATA_KEYMAPS[key]})" in str(info.value)


def test_reader_stype_is_reflection(tmp_path):
    assert APS9IDDReader(write_9idd(tmp_path)).stype == "Reflection"


def test_get_reader_builds_the_9idd_reader(tmp_path):
    assert isinstance(get_reader("APS_9IDD", write_9idd(tmp_path)), APS9IDDReader)


def test_missing_field_refuses_instead_of_placeholder(tmp_path):
    reader = APS9IDDReader(
        write_9idd(tmp_path, sidecar=False, drop=("incident_angle",))
    )
    # not in the data file, no sidecar either
    with pytest.raises(FileNotFoundError, match="metadata.*/entry/sample/rotation_x"):
        reader.prepare_data()
    assert reader.metadata_is_placeholder is False


def test_orientation_rejection_propagates_through_reader(tmp_path):
    reader = APS9IDDReader(write_9idd(tmp_path, orientation=90.0))
    with pytest.raises(InvalidMetadataError, match="90"):
        reader.prepare_data()
    assert reader.metadata_is_placeholder is False


def test_input_paths_list_the_metadata_sidecar(tmp_path):
    data = write_9idd(tmp_path)
    reader = APS9IDDReader(data)
    reader.prepare_data()
    assert reader.input_paths == with_real_paths(
        [os.path.abspath(data), os.path.abspath(tmp_path / "scan_metadata.hdf")]
    )


def test_input_paths_is_one_file_when_metadata_is_in_the_data_file(tmp_path):
    data = write_9idd(tmp_path, sidecar=False)
    reader = APS9IDDReader(data)
    reader.prepare_data()
    assert reader.input_paths == with_real_paths([os.path.abspath(data)])


def test_frame_range_is_read_and_recorded(tmp_path):
    reader = APS9IDDReader(write_9idd(tmp_path))
    reader.prepare_data(begin_idx=1, num_frames=1, num_processes=1)
    assert reader.frame_count == 3
    assert reader.averaged_frames == (1, 2, 3)
    assert reader.inputs_complete


def test_a_linked_metadata_field_is_listed_as_an_input(tmp_path):
    data = write_9idd(tmp_path)
    with h5py.File(tmp_path / "angles.h5", "w") as f:
        f["alpha"] = 0.2
    with h5py.File(tmp_path / "scan_metadata.hdf", "r+") as f:
        del f[METADATA_KEYMAPS["incident_angle"]]
        f[METADATA_KEYMAPS["incident_angle"]] = h5py.ExternalLink("angles.h5", "/alpha")
    reader = APS9IDDReader(data)
    reader.prepare_data(num_processes=1)
    assert str(tmp_path / "angles.h5") in reader.input_paths


def test_a_virtual_metadata_field_is_refused(tmp_path):
    # even with its source present: completeness of a virtual source is unprovable
    data = write_9idd(tmp_path)
    with h5py.File(tmp_path / "pieces.h5", "w") as f:
        f["energy"] = np.array([10.92])
    path = METADATA_KEYMAPS["energy"]
    with h5py.File(tmp_path / "scan_metadata.hdf", "r+") as f:
        del f[path]
        layout = h5py.VirtualLayout(shape=(1,), dtype="f8")
        layout[...] = h5py.VirtualSource("pieces.h5", "/energy", shape=(1,))
        f.create_virtual_dataset(path, layout)
    with pytest.raises(InvalidMetadataError, match="energy.*virtual"):
        APS9IDDReader(data).prepare_data(num_processes=1)


def test_reader_output_feeds_the_reflection_qmap(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "REFLECTION_ENABLED", True)
    reader = APS9IDDReader(write_9idd(tmp_path))
    reader.prepare_data(num_processes=1)
    kernel = adapter.to_kernel_metadata(reader.metadata, reader.stype)
    assert kernel["swing_angle_horizontal"] == kernel["swing_angle_vertical"] == 0.0
    qmaps, _ = compute_qmap("Reflection", kernel)
    assert all(np.isfinite(q).all() and q.shape == (8, 10) for q in qmaps.values())


def test_positions_keep_float64_precision(tmp_path):
    md = get_nexus_metadata(write_9idd(tmp_path, _bcx=100.0000123, detector_x=0.00086))
    assert md["beam_center_x"] == pytest.approx(105.0000123, rel=1e-12)


@pytest.mark.parametrize(
    "broken",
    [h5py.ExternalLink("gone.h5", "/x"), h5py.SoftLink("/nowhere"), None],
    ids=["external-link", "soft-link", "group"],
)
def test_unreadable_field_names_field_and_file(tmp_path, broken):
    path = write_9idd(tmp_path, drop=("incident_angle",))
    with h5py.File(tmp_path / "scan_metadata.hdf", "a") as f:
        if broken is None:
            f.create_group(METADATA_KEYMAPS["incident_angle"])
        else:
            f[METADATA_KEYMAPS["incident_angle"]] = broken
    with pytest.raises(InvalidMetadataError) as excinfo:
        get_nexus_metadata(path)
    for part in ("incident_angle", METADATA_KEYMAPS["incident_angle"], "scan_metadata"):
        assert part in str(excinfo.value)


def test_truncated_sidecar_is_named(tmp_path):
    path = write_9idd(tmp_path)
    sidecar = tmp_path / "scan_metadata.hdf"
    sidecar.write_bytes(sidecar.read_bytes()[:600])
    with pytest.raises(OSError, match="scan_metadata"):
        get_nexus_metadata(path)


@pytest.mark.parametrize(
    "rot,sign",
    [(0.1, 1), (-0.1, 1), (179.9, -1), (-179.9, -1), (180.1, -1), (-180.1, -1)],
)
def test_stage_sign_includes_the_tolerance_bounds(rot, sign):
    assert get_stage_sign(rot) == sign


@pytest.mark.parametrize("kind", ["unwritten", "virtual-no-source", "external-no-file"])
def test_a_field_without_a_stored_value_is_refused(tmp_path, kind):
    # HDF5 answers such a read with a fill value: 0 would pass as "upright"
    path = write_9idd(tmp_path, drop=("orientation",))
    hdf = METADATA_KEYMAPS["orientation"]
    with h5py.File(tmp_path / "scan_metadata.hdf", "a") as f:
        if kind == "unwritten":
            f.create_dataset(hdf, shape=(1,), dtype="f8")
        elif kind == "virtual-no-source":
            layout = h5py.VirtualLayout(shape=(1,), dtype="f8")
            layout[...] = h5py.VirtualSource("gone.h5", "/rot", shape=(1,))
            f.create_virtual_dataset(hdf, layout, fillvalue=0.0)
        else:
            f.create_dataset(hdf, shape=(1,), dtype="f8", external=[("gone.raw", 0, 8)])
    with pytest.raises((InvalidMetadataError, OSError), match="orientation|rotation"):
        get_nexus_metadata(path)


def _other_scan_sidecar(tmp_path, name, distance):
    """Another scan's sidecar in the same folder, with a different distance."""
    with h5py.File(tmp_path / name, "w") as f:
        for key, hdf_path in METADATA_KEYMAPS.items():
            f[hdf_path] = distance if key == "detector_distance" else RAW_9IDD[key]


def test_the_scans_own_sidecar_wins_over_one_that_sorts_first(tmp_path):
    data = write_9idd(tmp_path)
    _other_scan_sidecar(tmp_path, "aaaa_metadata.hdf", 9.0)
    md = get_nexus_metadata(data)
    assert md["meta_fname"] == str(tmp_path / "scan_metadata.hdf")
    assert md["detector_distance"] == RAW_9IDD["detector_distance"]


def test_several_sidecars_and_none_of_this_scan_are_refused(tmp_path):
    data = write_9idd(tmp_path)
    (tmp_path / "scan_metadata.hdf").unlink()
    _other_scan_sidecar(tmp_path, "aaaa_metadata.hdf", 9.0)
    _other_scan_sidecar(tmp_path, "bbbb_metadata.hdf", 8.0)
    with pytest.raises(FileNotFoundError, match="scan_metadata.hdf"):
        get_nexus_metadata(data)


def test_a_single_differently_named_sidecar_is_used(tmp_path):
    data = write_9idd(tmp_path)
    (tmp_path / "scan_metadata.hdf").rename(tmp_path / "run_metadata.hdf")
    assert get_nexus_metadata(data)["meta_fname"] == str(tmp_path / "run_metadata.hdf")


def _label(tmp_path, units, attr="units"):
    with h5py.File(tmp_path / "scan_metadata.hdf", "r+") as f:
        for key, unit in units.items():
            f[METADATA_KEYMAPS[key]].attrs[attr] = unit


@pytest.mark.parametrize("attr", ["units", "unit"])
@pytest.mark.parametrize(
    "key,unit",
    [
        ("pixel_size", "mm"),
        ("detector_x", b"mm"),
        ("energy", "eV"),
        ("incident_angle", "rad"),
        ("detector_distance", ["m", "mm"]),
        ("detector_y", np.array([], dtype="S1")),
    ],
)
def test_a_unit_other_than_the_assumed_one_is_refused(tmp_path, key, unit, attr):
    data = write_9idd(tmp_path)
    _label(tmp_path, {key: unit}, attr)
    with pytest.raises(InvalidMetadataError, match=METADATA_KEYMAPS[key]):
        get_nexus_metadata(data)


def test_the_unit_labels_of_real_sidecars_are_accepted(tmp_path):
    data = write_9idd(tmp_path)
    _label(
        tmp_path,
        {
            "energy": "keV",
            "pixel_size": b"m",
            "detector_distance": "m",
            "incident_angle": "degrees",
            "orientation": "degrees",
            "_bcx": "pixels",
        },
    )
    assert get_nexus_metadata(data)["pixel_size"] == RAW_9IDD["pixel_size"]
