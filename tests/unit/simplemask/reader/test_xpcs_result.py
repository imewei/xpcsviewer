"""The XPCS result-file reader."""

import os

import h5py
import numpy as np
import pytest

from xpcsviewer.simplemask.partition_file import (
    read_partition_file,
    write_partition_file,
)
from xpcsviewer.simplemask.raw_file_worker import load_raw_average
from xpcsviewer.simplemask.reader.adapter import to_kernel_metadata
from xpcsviewer.simplemask.reader.beamlines.xpcs_result import (
    UNKNOWN_FRAMES_NOTE,
    XPCSResultReader,
)
from xpcsviewer.simplemask.reader.exceptions import (
    InvalidMetadataError,
    RawDataReadError,
)
from xpcsviewer.simplemask.simplemask_kernel import GEOMETRY_KEYS, SimpleMaskKernel
from xpcsviewer.simplemask.utils import PartitionValidationError
from xpcsviewer.utils.export_guard import ExportCollisionError

from .._result_files import (
    ENTRY_PATHS,
    GEOM_6X7,
    embed_partition_as_result,
    make_result_h5,
)

BASE_READER_METADATA = {
    "energy": 11.0,
    "beam_center_x": 512.0,
    "beam_center_y": 256.0,
    "detector_shape_x": 1024,
    "detector_shape_y": 512,
    "pixel_size": 75e-6,  # meters
    "detector_distance": 5.0,  # meters
}


def test_reader_stype_is_instance_attribute(result_h5):
    assert XPCSResultReader(result_h5).stype == "Transmission"


@pytest.mark.parametrize(
    "shape,ok", [((6, 7), True), ((1, 6, 7), True), ((2, 6, 7), False), ((7,), False)]
)
def test_image_rank(tmp_path, shape, ok):
    path = make_result_h5(tmp_path, image_shape=shape)
    if ok:
        image = np.arange(42.0).reshape(6, 7)  # no flip or transpose leaves it alone
        with h5py.File(path, "r+") as f:
            f["/xpcs/temporal_mean/scattering_2d"][...] = image.reshape(shape)
        np.testing.assert_array_equal(XPCSResultReader(path).get_scattering(), image)
        res = load_raw_average(path, "APS_8IDI")
        np.testing.assert_array_equal(res["scattering"], image)
    else:
        with pytest.raises(ValueError):
            XPCSResultReader(path).get_scattering()


def test_partial_xpcs_qmap_scalars_fall_back_whole(tmp_path):
    path = make_result_h5(tmp_path, drop="energy", fallback=True)
    entry = {  # every value differs from the one under /xpcs/qmap
        "beam_center_x": 4.0,
        "beam_center_y": 1.5,
        "energy": 11.0,
        "detector_distance": 6.0,
        "pixel_size": 80e-6,
    }
    with h5py.File(path, "r+") as f:
        for key, value in entry.items():
            f[ENTRY_PATHS[key]][()] = value
    meta = XPCSResultReader(path).get_metadata()
    assert meta["geometry_group"] == "/entry/instrument"
    assert {key: meta[key] for key in entry} == entry


def test_no_geometry_anywhere_refuses(tmp_path):
    reader = XPCSResultReader(make_result_h5(tmp_path, drop="energy"))
    with pytest.raises(InvalidMetadataError, match="geometry"):
        reader.get_metadata()
    assert reader.metadata_is_placeholder is False


@pytest.mark.parametrize(
    "units,ok",
    [
        (("m", "m"), True),
        (("mm", "mm"), True),
        (("m", "mm"), False),
        (("um", "um"), False),
    ],
)
def test_length_units(tmp_path, units, ok):
    path = make_result_h5(
        tmp_path, units=units, pixel_size=75e-6 if units[0] == "m" else 0.075
    )
    if ok:
        assert XPCSResultReader(path).get_metadata()["pixel_size"] == pytest.approx(
            75e-6
        )
        meta = XPCSResultReader(path).get_metadata()
        assert meta["detector_distance"] == pytest.approx(5.0)
    else:
        with pytest.raises(ValueError, match="unit"):
            XPCSResultReader(path).get_metadata()


def test_partition_absent(tmp_path):
    reader = XPCSResultReader(make_result_h5(tmp_path, maps=False))
    assert (reader.partition_status, reader.partition_problem) == ("absent", None)


def test_minimal_native_result_is_complete(result_h5_minimal):
    with h5py.File(
        result_h5_minimal, "r"
    ) as f:  # an upstream-style group: no stype, no swing, no version, no blemish
        assert not {"stype", "layout_version", "swing_angle_horizontal"} & set(
            f["/xpcs/qmap"].attrs
        )
        assert "blemish" not in f["/xpcs/qmap"]
    reader = XPCSResultReader(result_h5_minimal)
    assert reader.partition_status == "complete", reader.partition_problem
    rec = reader.saved_partition
    assert rec.geometry["stype"] == "Transmission"
    assert (
        rec.geometry["swing_angle_horizontal"] == 0.0
        and rec.geometry["swing_angle_vertical"] == 0.0
    )  # none stored: 0.0
    assert rec.length_unit_source == "assumed by caller: m"
    assert rec.source_file == "" and rec.scattering is None
    assert np.array_equal(rec.blemish, np.ones((6, 7), np.uint8))
    assert rec.attrs["restored_unknown"] == ["partition_options", "blemish"]


def test_minimal_result_without_a_mask_is_invalid_naming_the_mask(tmp_path):
    reader = XPCSResultReader(
        make_result_h5(tmp_path, minimal=True, drop="mask")
    )  # no mask, no blemish, no stype
    assert reader.partition_status == "invalid" and "mask" in reader.partition_problem
    assert reader.saved_partition is None and "mask" not in reader.get_metadata()
    assert reader.get_scattering().shape == (6, 7)  # the image still opens


@pytest.mark.parametrize("mask_dtype", [np.bool_, np.uint8, np.int32])
def test_mask_dtype_accepted(tmp_path, mask_dtype):
    path = make_result_h5(tmp_path, mask=np.ones((6, 7), mask_dtype))
    assert XPCSResultReader(path).partition_status == "complete"


@pytest.mark.parametrize(
    "mask,why",
    [
        (np.full((6, 7), 2, np.uint8), "mask"),
        (np.ones((6, 7), np.float32), "mask"),
        (np.ones((5, 7), np.uint8), "mask"),
    ],
)
def test_bad_mask_is_invalid_and_not_passed_on(tmp_path, mask, why):
    reader = XPCSResultReader(make_result_h5(tmp_path, mask=mask))
    assert reader.partition_status == "invalid" and why in reader.partition_problem
    assert "mask" not in reader.get_metadata()


@pytest.mark.parametrize(
    "opts,field",
    [  # the problem text starts with the field name (partition-save's parser, or this reader for geometry)
        ({"drop": "static_index_mapping"}, "static_index_mapping"),
        ({"drop": "map_units"}, "map_units"),
        ({"drop": "mask"}, "mask"),
        ({"map_units_mismatch": True}, "v_list"),
        ({"layout_version": 99}, "layout_version"),
        ({"geometry": "entry"}, "geometry"),
    ],
)
def test_partition_invalid(tmp_path, opts, field):
    reader = XPCSResultReader(make_result_h5(tmp_path, **opts))
    assert reader.partition_status == "invalid" and field in reader.partition_problem
    assert reader.saved_partition is None
    assert reader.get_scattering().shape == (6, 7)  # the image still opens


@pytest.mark.parametrize(
    "opts", [{"static_shape": (5, 7)}, {"mapping_minus_one": True}]
)
def test_partition_rejected_by_the_parser(
    tmp_path, opts
):  # message text is partition-save's
    reader = XPCSResultReader(make_result_h5(tmp_path, **opts))
    assert reader.partition_status == "invalid" and reader.partition_problem
    assert reader.saved_partition is None


def test_load_raw_average_carries_partition(result_h5):
    res = load_raw_average(result_h5, "APS_8IDI")
    assert (
        res["partition_status"] == "complete" and res["geometry_group"] == "/xpcs/qmap"
    )
    assert res["saved_partition"].static_roi_map.shape == res["scattering"].shape


def test_load_of_a_plain_file_has_no_partition_keys(raw_h5):
    res = load_raw_average(raw_h5, "APS_8IDI")
    assert (
        res["saved_partition"],
        res["partition_status"],
        res["partition_problem"],
        res["geometry_group"],
    ) == (None, "absent", None, None)


def test_result_input_paths_is_the_result_file(result_h5, tmp_path):
    res = load_raw_average(result_h5, "APS_8IDI")
    assert res["input_paths"] == (os.path.abspath(result_h5),)


def test_save_onto_the_loaded_result_file_is_refused(result_h5, kernel_6x7):
    res = load_raw_average(result_h5, "APS_8IDI")
    kernel_6x7.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    with pytest.raises(ExportCollisionError):
        kernel_6x7.save_partition(
            str(result_h5), input_paths=res["input_paths"], replace=True
        )


def test_swung_result_hands_the_kernel_the_unswung_centre(tmp_path):
    swing = (0.001, -0.0005)  # about +1.16 and -0.58 px at 5 m / 75 um
    path = make_result_h5(tmp_path, swing=swing)
    with h5py.File(path, "r") as f:
        q = f["/xpcs/qmap"]
        on_image = (float(q["beam_center_x"][()]), float(q["beam_center_y"][()]))
        scale = float(q["detector_distance"][()]) / float(q["pixel_size"][()])
    shift = (scale * np.tan(np.deg2rad(swing[0])), scale * np.tan(np.deg2rad(swing[1])))
    res = load_raw_average(path, "APS_8IDI")
    md = res["metadata"]
    assert (md["swing_angle_horizontal"], md["swing_angle_vertical"]) == swing
    assert (md["bcx"], md["bcy"]) == pytest.approx(
        (on_image[0] - shift[0], on_image[1] - shift[1]), abs=1e-9
    )
    kernel = SimpleMaskKernel()
    kernel.read_data(res["scattering"], md, qmap_result=res["qmap_result"])
    assert kernel.display_center() == pytest.approx(
        on_image, abs=1e-9
    )  # the swing is applied once
    assert res["saved_partition"].geometry["beam_center_x"] == pytest.approx(
        on_image[0]
    )  # the record keeps the on-image centre


def test_non_finite_swing_attr_refuses(tmp_path):
    with pytest.raises(InvalidMetadataError, match="swing"):
        XPCSResultReader(
            make_result_h5(tmp_path, swing=(float("nan"), 0.0))
        ).get_metadata()


def test_result_geometry_is_all_file_provenance(result_h5):
    res = load_raw_average(result_h5, "APS_8IDI")
    assert res["metadata_is_placeholder"] is False
    kernel = SimpleMaskKernel()
    kernel.read_data(res["scattering"], res["metadata"], qmap_result=res["qmap_result"])
    assert kernel.assumed_geometry() == frozenset()
    assert kernel.geometry_source() == {k: "file" for k in GEOMETRY_KEYS}


def test_result_file_mask_reaches_kernel_metadata(tmp_path):
    mask = np.ones((6, 7), np.uint8)
    mask[1, 2] = 0
    res = load_raw_average(make_result_h5(tmp_path, mask=mask), "APS_8IDI")
    np.testing.assert_array_equal(res["metadata"]["mask"], mask)
    kernel = SimpleMaskKernel()
    kernel.read_data(res["scattering"], res["metadata"], qmap_result=res["qmap_result"])
    np.testing.assert_array_equal(kernel.mask, mask.astype(bool))


def test_adapter_passes_mask_through():
    m = np.ones((6, 7), np.uint8)
    assert (
        to_kernel_metadata({**BASE_READER_METADATA, "mask": m}, "Transmission")["mask"]
        is m
    )


def test_full_round_trip(kernel_6x7, tmp_path):
    """A partition saved by the editor, embedded in a result file, comes back identical."""
    kernel_6x7.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    result_path, partition_path = embed_partition_as_result(kernel_6x7, tmp_path)
    saved = read_partition_file(partition_path)
    res = load_raw_average(result_path, "APS_8IDI")
    assert res["partition_status"] == "complete", res["partition_problem"]
    rec = res["saved_partition"]
    np.testing.assert_array_equal(rec.static_roi_map, saved.static_roi_map)
    np.testing.assert_array_equal(rec.dynamic_roi_map, saved.dynamic_roi_map)
    np.testing.assert_array_equal(rec.blemish, saved.blemish)
    assert rec.attrs["partition_options"] == saved.attrs["partition_options"]
    assert rec.attrs["restored_unknown"] == [] and rec.length_unit_source == "file"


@pytest.mark.parametrize("tamper,problem", [("energy", "digest"), ("metres", "unit")])
def test_tampered_versioned_partition_is_refused_like_the_standalone_reader(
    kernel_6x7, tmp_path, tamper, problem
):
    kernel_6x7.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    result_path, partition_path = embed_partition_as_result(kernel_6x7, tmp_path)
    for path, root in ((result_path, "/xpcs/qmap"), (partition_path, "/qmap")):
        with h5py.File(path, "r+") as f:
            q = f[root]
            if tamper == "energy":
                q["energy"][()] = 10.5
            else:
                for key in ("pixel_size", "detector_distance"):
                    q[key][()] = q[key][()] * 1000
                    q[key].attrs["unit"] = "mm"
    with pytest.raises(PartitionValidationError, match=problem):
        read_partition_file(partition_path)
    reader = XPCSResultReader(result_path)
    assert reader.partition_status == "invalid" and problem in reader.partition_problem
    assert reader.saved_partition is None
    assert reader.get_scattering().shape == (6, 7)  # the image still opens


def test_versionless_result_is_not_held_to_the_versioned_checks(result_h5_minimal):
    with h5py.File(result_h5_minimal, "r+") as f:
        f["/xpcs/qmap/energy"][()] = (
            10.5  # the edit the digest catches in a versioned file
        )
    reader = XPCSResultReader(result_h5_minimal)
    assert reader.partition_status == "complete", reader.partition_problem
    assert reader.saved_partition.length_unit_source == "assumed by caller: m"


STORED_NOTE = "averaged frame range unknown; merged from two runs"


def embedded_with_note(kernel, tmp_path):
    kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    kernel.metadata["source_frame_note"] = STORED_NOTE
    return embed_partition_as_result(kernel, tmp_path)[0]


@pytest.mark.parametrize(
    "opts", [{}, {"maps": False}, {"minimal": True}, {"minimal": True, "drop": "mask"}]
)
def test_temporal_mean_without_a_stored_note_is_an_average_of_unknown_frames(
    tmp_path, opts
):
    path = make_result_h5(
        tmp_path, **opts
    )  # complete, absent, versionless-minimal, invalid: none has a stored note
    assert XPCSResultReader(path).frame_note == UNKNOWN_FRAMES_NOTE
    res = load_raw_average(path, "APS_8IDI")
    assert res["frame_note"] == UNKNOWN_FRAMES_NOTE and res["frame_range"] is None


def test_stored_note_is_kept_when_it_describes_the_image(kernel_6x7, tmp_path):
    path = embedded_with_note(kernel_6x7, tmp_path)
    reader = XPCSResultReader(path)
    assert reader.partition_status == "complete", reader.partition_problem
    assert (
        reader.saved_partition.frame_note == STORED_NOTE
        and reader.frame_note == STORED_NOTE
    )
    res = load_raw_average(path, "APS_8IDI")
    assert res["frame_note"] == STORED_NOTE and res["frame_range"] is None


def test_stored_note_is_dropped_when_the_image_differs(kernel_6x7, tmp_path):
    path = embedded_with_note(kernel_6x7, tmp_path)
    with h5py.File(path, "r+") as f:
        f["/xpcs/temporal_mean/scattering_2d"][...] = (
            11.0  # a different average than the one the partition was drawn on
        )
    reader = XPCSResultReader(path)
    assert (
        reader.partition_status == "complete"
        and reader.saved_partition.frame_note == STORED_NOTE
    )
    assert reader.frame_note == UNKNOWN_FRAMES_NOTE


def test_stored_numeric_range_is_not_carried_and_never_pairs_with_a_note(
    kernel_6x7, tmp_path
):
    kernel_6x7.metadata["source_frames"] = {
        "begin": 0,
        "end": 4,
        "total": 4,
    }  # a known range, no note: the only permitted pairing on disk
    kernel_6x7.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    path = embed_partition_as_result(kernel_6x7, tmp_path)[0]
    reader = XPCSResultReader(path)
    assert (
        reader.partition_status == "complete"
        and reader.saved_partition.frame_note == ""
    )
    res = load_raw_average(path, "APS_8IDI")
    assert (
        res["frame_range"] is None and res["frame_note"] == UNKNOWN_FRAMES_NOTE
    )  # D9: a restore carries a note or a range, never both, and no range is invented


@pytest.mark.parametrize("stored", [True, False])
def test_unknown_frame_average_survives_load_save_read_and_resave(
    kernel_6x7, tmp_path, stored
):
    if stored:
        path, want = embedded_with_note(kernel_6x7, tmp_path), STORED_NOTE
    else:
        path, want = make_result_h5(tmp_path), UNKNOWN_FRAMES_NOTE
    res = load_raw_average(path, "APS_8IDI")
    kernel = SimpleMaskKernel()
    kernel.read_data(
        res["scattering"],
        {**res["metadata"], "source_frame_note": res["frame_note"]},
        qmap_result=res["qmap_result"],
    )
    kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    kernel.save_partition(str(tmp_path / "first.h5"))
    first = read_partition_file(tmp_path / "first.h5")
    assert (
        first.frame_note == want and "source_frames" not in first.attrs
    )  # a note, never invented bounds
    write_partition_file(first, tmp_path / "second.h5")
    assert read_partition_file(tmp_path / "second.h5").frame_note == want


# --- refusals: nothing HDF5 fills in, nothing that is not a finite real scalar ---

SCALARS = (
    "beam_center_x",
    "beam_center_y",
    "energy",
    "detector_distance",
    "pixel_size",
)


def _replace(path, name, **create):
    with h5py.File(path, "r+") as f:
        if name in f:
            del f[name]
        f.create_dataset(name, **create)


def _virtual(path, name, source, shape, dtype):
    """Replace ``name`` with a virtual dataset mapping ``source``'s ``/v``."""
    with h5py.File(path, "r+") as f:
        del f[name]
        layout = h5py.VirtualLayout(shape=shape, dtype=dtype)
        layout[...] = h5py.VirtualSource(str(source), "/v", shape=shape)
        f.create_virtual_dataset(name, layout)


@pytest.mark.parametrize("key", SCALARS)
@pytest.mark.parametrize(
    "bad",
    [
        {"data": float("nan")},
        {"data": float("inf")},
        {"data": True},
        {"data": [1.0, 2.0]},
        {"data": "5"},
        {"shape": (), "dtype": "f8"},  # never written: HDF5 would answer 0.0
    ],
    ids=["nan", "inf", "bool", "vector", "text", "unwritten"],
)
def test_bad_geometry_scalar_refuses_without_falling_back(tmp_path, key, bad):
    path = make_result_h5(tmp_path, fallback=True)  # the fallback group is good
    _replace(path, f"/xpcs/qmap/{key}", **bad)
    reader = XPCSResultReader(path)
    with pytest.raises(InvalidMetadataError, match=f"{key}.*{os.path.basename(path)}"):
        reader.get_metadata()
    assert reader.partition_status == "invalid" and key in reader.partition_problem


@pytest.mark.parametrize("key", ["energy", "detector_distance", "pixel_size"])
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_non_positive_geometry_refuses(tmp_path, key, value):
    path = make_result_h5(tmp_path)
    _replace(path, f"/xpcs/qmap/{key}", data=value)
    with pytest.raises(InvalidMetadataError, match=key):
        XPCSResultReader(path).get_metadata()


def test_virtual_geometry_scalar_refuses(tmp_path):
    path = make_result_h5(tmp_path)
    _virtual(path, "/xpcs/qmap/energy", tmp_path / "gone.h5", (), "f8")
    with pytest.raises(InvalidMetadataError, match="energy.*virtual"):
        XPCSResultReader(path).get_metadata()


@pytest.mark.parametrize("value", [True, "1.0", [1.0, 2.0], float("inf")])
def test_bad_swing_attr_refuses(tmp_path, value):
    path = make_result_h5(tmp_path)
    with h5py.File(path, "r+") as f:
        f["/xpcs/qmap"].attrs["swing_angle_vertical"] = value
    reader = XPCSResultReader(path)
    with pytest.raises(InvalidMetadataError, match="swing_angle_vertical"):
        reader.get_metadata()
    assert "swing_angle_vertical" in reader.partition_problem


@pytest.mark.parametrize("name", ["static_roi_map", "mask"])
def test_virtual_partition_dataset_is_invalid_not_filled(tmp_path, name):
    path = make_result_h5(tmp_path)
    _virtual(path, f"/xpcs/qmap/{name}", tmp_path / "gone.h5", (6, 7), "u4")
    reader = XPCSResultReader(path)
    assert reader.partition_status == "invalid"
    assert name in reader.partition_problem and "virtual" in reader.partition_problem
    assert reader.saved_partition is None


def test_unwritten_partition_dataset_is_invalid(tmp_path):
    path = make_result_h5(tmp_path)
    _replace(path, "/xpcs/qmap/static_roi_map", shape=(6, 7), dtype="u4")
    reader = XPCSResultReader(path)
    assert reader.partition_status == "invalid"
    assert "static_roi_map" in reader.partition_problem


def test_dangling_partition_link_is_invalid_naming_it(tmp_path):
    path = make_result_h5(tmp_path)
    with h5py.File(path, "r+") as f:
        del f["/xpcs/qmap/static_roi_map"]
        f["/xpcs/qmap/static_roi_map"] = h5py.ExternalLink("gone.h5", "/v")
    reader = XPCSResultReader(path)
    assert reader.partition_status == "invalid"
    assert "static_roi_map" in reader.partition_problem
    assert reader.get_scattering().shape == (6, 7)


@pytest.mark.parametrize("request_", [{"begin_idx": 1}, {"num_frames": 3}])
def test_a_frame_range_outside_the_single_image_is_refused(result_h5, request_):
    with pytest.raises(ValueError, match="frame range"):
        XPCSResultReader(result_h5).get_scattering(**request_)


# --- every file read is an input ---


def test_linked_files_are_inputs_and_their_values_are_read(tmp_path):
    """Image, mask, a geometry scalar and a ROI map behind relative external links,
    in a versionless group (which the builder copies in memory)."""
    path = make_result_h5(tmp_path, minimal=True)
    moved = {
        "image": "/xpcs/temporal_mean/scattering_2d",
        "mask": "/xpcs/qmap/mask",
        "energy": "/xpcs/qmap/energy",
        "roi": "/xpcs/qmap/static_roi_map",
    }
    with h5py.File(path, "r+") as f:
        want = f[moved["roi"]][()]
        for stem, name in moved.items():
            with h5py.File(tmp_path / f"{stem}.h5", "w") as other:
                other["v"] = f[name][()]
            del f[name]
            f[name] = h5py.ExternalLink(f"{stem}.h5", "/v")  # relative
    res = load_raw_average(path, "APS_8IDI")
    assert res["partition_status"] == "complete", res["partition_problem"]
    np.testing.assert_array_equal(res["saved_partition"].static_roi_map, want)
    assert res["metadata"]["energy"] == 10.0
    targets = {str(tmp_path / f"{stem}.h5") for stem in moved}
    assert targets <= set(res["input_paths"])
    assert len(res["input_ids"]) == 1 + len(moved)
    assert res["inputs_complete"] is True


def test_virtual_image_lists_its_source_and_flags_the_inputs_incomplete(tmp_path):
    path = make_result_h5(tmp_path, maps=False)
    source = tmp_path / "source.h5"
    with h5py.File(source, "w") as f:
        f["v"] = np.full((1, 6, 7), 10.0)
    _virtual(path, "/xpcs/temporal_mean/scattering_2d", source, (1, 6, 7), "f8")
    res = load_raw_average(path, "APS_8IDI")
    assert np.all(res["scattering"] == 10.0)
    assert str(source) in res["input_paths"]
    assert res["inputs_complete"] is False


def test_two_versionless_parses_may_overlap(tmp_path, monkeypatch):
    """A cancelled load can still be parsing while the next one starts; HDF5
    refuses two open in-memory files of one name."""
    from xpcsviewer.simplemask.reader.beamlines import xpcs_result

    path = make_result_h5(tmp_path, minimal=True)
    parse, inner = xpcs_result.parse_partition_group, []

    def parse_and_load_again(group, **kwargs):
        if not inner:
            inner.append(None)  # no recursion
            inner[0] = XPCSResultReader(path).partition_status
        return parse(group, **kwargs)

    monkeypatch.setattr(xpcs_result, "parse_partition_group", parse_and_load_again)
    assert XPCSResultReader(path).partition_status == "complete"
    assert inner == ["complete"]


def test_dangling_extra_links_in_a_versionless_group_are_ignored(tmp_path):
    path = make_result_h5(tmp_path, minimal=True)
    with h5py.File(path, "r+") as f:
        f["/xpcs/qmap/extra_soft"] = h5py.SoftLink("/nowhere")
        f["/xpcs/qmap/extra_external"] = h5py.ExternalLink("gone.h5", "/v")
    reader = XPCSResultReader(path)
    assert reader.partition_status == "complete", reader.partition_problem
    assert reader.inputs_complete is False  # a link leads nowhere


@pytest.mark.parametrize("shape", [(1,), (1, 1)])
def test_a_one_element_geometry_array_is_a_scalar(tmp_path, shape):
    # as 8-ID-I and upstream read it
    path = make_result_h5(tmp_path)
    with h5py.File(path, "r+") as f:
        del f["/xpcs/qmap/energy"]
        f["/xpcs/qmap/energy"] = np.full(shape, 10.0)
    reader = XPCSResultReader(path)
    assert reader.get_metadata()["energy"] == 10.0
    assert reader.partition_status == "complete", reader.partition_problem


@pytest.mark.parametrize("shape", [(1,), (1, 1)])
def test_one_element_scalars_and_swing_restore_the_partition(tmp_path, shape):
    path = make_result_h5(tmp_path, units=("mm", "mm"), pixel_size=0.075)
    with h5py.File(path, "r+") as f:
        q = f["/xpcs/qmap"]
        for key in SCALARS:
            value, attrs = q[key][()], dict(q[key].attrs)
            del q[key]
            q[key] = np.full(shape, value)
            q[key].attrs.update(attrs)
        q.attrs["swing_angle_horizontal"] = np.full(shape, 0.5)
    reader = XPCSResultReader(path)
    assert reader.partition_status == "complete", reader.partition_problem
    geometry = reader.saved_partition.geometry
    assert geometry["pixel_size_m"] == pytest.approx(75e-6)
    assert geometry["detector_distance_m"] == pytest.approx(5.0)
    assert geometry["swing_angle_horizontal"] == 0.5


# --- no saved partition is "absent", whatever group gave the geometry ---


def test_fallback_geometry_without_a_saved_partition_is_absent(tmp_path):
    reader = XPCSResultReader(make_result_h5(tmp_path, geometry="entry", maps=False))
    assert (reader.partition_status, reader.partition_problem) == ("absent", None)


def test_a_rejected_mask_is_reported_without_a_saved_partition(tmp_path):
    path = make_result_h5(tmp_path, maps=False)
    with h5py.File(path, "r+") as f:
        f["/xpcs/qmap/mask"] = np.ones((6, 7), np.float32)
    reader = XPCSResultReader(path)
    assert reader.partition_status == "invalid" and "mask" in reader.partition_problem


# --- the fallback takes the recorded centre as final: a moved detector is refused ---

MOTION = {
    "position_x": "/entry/instrument/detector_1/position_x",
    "position_y": "/entry/instrument/detector_1/position_y",
    "beam_center_position_x": "/entry/instrument/detector_1/beam_center_position_x",
    "beam_center_position_y": "/entry/instrument/detector_1/beam_center_position_y",
    "flightpath_swing": "/entry/instrument/detector_1/flightpath_swing",
    "flightpath_swing_vertical": "/entry/instrument/detector_1/flightpath_swing_vertical",
}
AT_REFERENCE = {
    "position_x": 0.12,
    "position_y": -0.03,
    "beam_center_position_x": 0.12,
    "beam_center_position_y": -0.03,
    "flightpath_swing": 0.0,
    "flightpath_swing_vertical": 0.0,
}


def _fallback_with(tmp_path, values):
    path = make_result_h5(tmp_path, geometry="entry", maps=False)
    with h5py.File(path, "r+") as f:
        for name, value in values.items():
            f[MOTION[name]] = value
    return path


@pytest.mark.parametrize("values", [{}, AT_REFERENCE], ids=["absent", "at-reference"])
def test_fallback_loads_when_nothing_moved(tmp_path, values):
    res = load_raw_average(_fallback_with(tmp_path, values), "APS_8IDI")
    assert res["geometry_group"] == "/entry/instrument"
    assert (res["metadata"]["bcx"], res["metadata"]["bcy"]) == (3.0, 2.5)


@pytest.mark.parametrize(
    "name",
    ["position_x", "position_y", "flightpath_swing", "flightpath_swing_vertical"],
)
def test_fallback_refuses_a_moved_or_swung_detector(tmp_path, name):
    moved = AT_REFERENCE[name] + 0.001
    path = _fallback_with(tmp_path, {**AT_REFERENCE, name: moved})
    with pytest.raises(InvalidMetadataError) as info:
        XPCSResultReader(path).get_metadata()
    message = str(info.value)
    for part in (MOTION[name], repr(moved), os.path.basename(path)):
        assert part in message
    if name.startswith("position"):
        reference = f"beam_center_{name}"
        assert MOTION[reference] in message
        assert repr(AT_REFERENCE[reference]) in message


@pytest.mark.parametrize("name", list(MOTION))
@pytest.mark.parametrize(
    "bad",
    [float("nan"), "0", [0.0, 0.0], None],
    ids=["nan", "text", "vector", "dangling"],
)
def test_fallback_refuses_unreadable_motion_values(tmp_path, name, bad):
    path = _fallback_with(tmp_path, AT_REFERENCE)
    with h5py.File(path, "r+") as f:
        del f[MOTION[name]]
        f[MOTION[name]] = h5py.ExternalLink("gone.h5", "/v") if bad is None else bad
    with pytest.raises(InvalidMetadataError, match=name):
        XPCSResultReader(path).get_metadata()


@pytest.mark.parametrize("key", ["swing_angle_horizontal", "swing_angle_vertical"])
def test_fallback_refuses_a_swing_recorded_on_the_saved_group(tmp_path, key):
    # a partly written /xpcs/qmap sends the reader to the fallback; its swing counts
    path = make_result_h5(tmp_path, fallback=True)
    with h5py.File(path, "r+") as f:
        del f["/xpcs/qmap/energy"]
        f["/xpcs/qmap"].attrs[key] = 10.0
    with pytest.raises(InvalidMetadataError, match=rf"{key}.*not zero"):
        XPCSResultReader(path).get_metadata()


@pytest.mark.parametrize("target", ["gone.h5", None], ids=["external", "soft"])
def test_a_dangling_saved_group_is_refused_not_skipped(tmp_path, target):
    path = make_result_h5(tmp_path, geometry="entry")
    with h5py.File(path, "r+") as f:
        f.require_group("/xpcs")
        if "/xpcs/qmap" in f:
            del f["/xpcs/qmap"]
        f["/xpcs/qmap"] = (
            h5py.ExternalLink(target, "/q") if target else h5py.SoftLink("/nowhere")
        )
    with pytest.raises(InvalidMetadataError, match="/xpcs/qmap.*dangl"):
        XPCSResultReader(path).get_metadata()


def test_a_saved_group_that_is_not_a_group_is_refused(tmp_path):
    path = make_result_h5(tmp_path, geometry="entry", maps=False)
    with h5py.File(path, "r+") as f:
        if "/xpcs/qmap" in f:
            del f["/xpcs/qmap"]
        f["/xpcs/qmap"] = 1.0
    with pytest.raises(InvalidMetadataError, match="/xpcs/qmap.*not a group"):
        XPCSResultReader(path).get_metadata()


def test_motion_datasets_read_by_the_fallback_are_inputs(tmp_path):
    path = _fallback_with(tmp_path, AT_REFERENCE)
    with h5py.File(tmp_path / "stage.h5", "w") as other:
        other["v"] = AT_REFERENCE["position_x"]
    with h5py.File(path, "r+") as f:
        del f[MOTION["position_x"]]
        f[MOTION["position_x"]] = h5py.ExternalLink("stage.h5", "/v")
    res = load_raw_average(path, "APS_8IDI")
    assert str(tmp_path / "stage.h5") in res["input_paths"]


# --- an image HDF5 would fill in ---


def test_an_image_never_written_is_refused(tmp_path):
    path = make_result_h5(tmp_path, maps=False)
    _replace(path, "/xpcs/temporal_mean/scattering_2d", shape=(1, 6, 7), dtype="f8")
    with pytest.raises(ValueError, match="scattering_2d.*never written"):
        XPCSResultReader(path).get_scattering()
    with pytest.raises(RawDataReadError, match="scattering_2d"):
        load_raw_average(path, "APS_8IDI")


# --- the partition and mask are optional: a failure never costs the image ---


@pytest.mark.parametrize("name", ["static_roi_map", "mask", "restored_unknown"])
def test_an_unreadable_optional_item_still_opens_the_file(tmp_path, name):
    path = make_result_h5(tmp_path)
    if name == "restored_unknown":  # not a list of names
        with h5py.File(path, "r+") as f:
            f["/xpcs/qmap"].attrs[name] = 1
    else:  # external raw storage whose backing file is gone
        _replace(
            path,
            f"/xpcs/qmap/{name}",
            shape=(6, 7),
            dtype="u1",
            external=[(str(tmp_path / "gone.raw"), 0, 42)],
        )
    reader = XPCSResultReader(path)
    assert reader.partition_status == "invalid" and reader.partition_problem
    assert reader.get_metadata()["energy"] == 10.0
    assert reader.get_scattering().shape == (6, 7)


def test_a_versionless_note_is_not_trusted_even_with_a_matching_image(tmp_path):
    path = make_result_h5(tmp_path)  # versionless; its temporal mean is all 10
    with h5py.File(path, "r+") as f:
        f["/xpcs/qmap"].attrs["source_frame_note"] = "frames 0-9"
        f["/xpcs/qmap/scattering"] = np.full((6, 7), 10.0, np.float32)
    reader = XPCSResultReader(path)
    assert reader.partition_status == "complete", reader.partition_problem
    assert reader.saved_partition.frame_note == "frames 0-9"
    assert reader.frame_note == UNKNOWN_FRAMES_NOTE


def test_an_image_without_a_float32_form_keeps_the_stored_note(tmp_path):
    kernel = SimpleMaskKernel()
    kernel.read_data(np.full((6, 7), 0.1), dict(GEOM_6X7))
    path = embedded_with_note(kernel, tmp_path)
    assert XPCSResultReader(path).frame_note == STORED_NOTE


def test_a_nan_pixel_at_the_same_place_keeps_the_stored_note(tmp_path):
    image = np.full((6, 7), 10.0)
    image[0, 0] = np.nan
    kernel = SimpleMaskKernel()
    kernel.read_data(image, dict(GEOM_6X7))
    path = embedded_with_note(kernel, tmp_path)
    assert XPCSResultReader(path).frame_note == STORED_NOTE
    with h5py.File(path, "r+") as f:  # a NaN elsewhere is a different image
        f["/xpcs/temporal_mean/scattering_2d"][..., 1, 1] = np.nan
    assert XPCSResultReader(path).frame_note == UNKNOWN_FRAMES_NOTE
