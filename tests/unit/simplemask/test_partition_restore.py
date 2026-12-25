"""Restoring the partition a result file carries."""

import dataclasses
import json

import h5py
import numpy as np
import pytest

from tests.unit.simplemask._result_files import (
    GEOM_6X7,
    embed_partition_as_result,
    make_result_h5,
)
from xpcsviewer.simplemask.partition_file import (
    read_partition_file,
    write_partition_file,
)
from xpcsviewer.simplemask.partition_options import PartitionOptions
from xpcsviewer.simplemask.raw_file_worker import load_raw_average
from xpcsviewer.simplemask.simplemask_kernel import GEOMETRY_KEYS, SimpleMaskKernel
from xpcsviewer.simplemask.utils import PartitionValidationError


@pytest.fixture
def record_6x7(tmp_path):
    donor = SimpleMaskKernel()
    donor.read_data(np.full((6, 7), 10.0), dict(GEOM_6X7))
    donor.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    donor.save_partition(str(tmp_path / "record.h5"))
    return read_partition_file(tmp_path / "record.h5")


def corrupt(rec, bad):
    changes = {
        "mask_shape": {"mask": rec.mask[:5]},
        "mask_differs": {"mask": np.where(rec.mask == 0, 1, 0).astype(rec.mask.dtype)},
        "unknown_map_name": {"map_names": ("nope", rec.map_names[1])},
        "blemish_differs": {"blemish": np.zeros_like(rec.blemish)},
    }
    if bad in changes:
        return dataclasses.replace(rec, **changes[bad])
    key, value = {
        "beam_center": ("beam_center_x", rec.geometry["beam_center_x"] + 0.5),
        "swing": ("swing_angle_horizontal", 0.01),
        "beam_center_y": ("beam_center_y", rec.geometry["beam_center_y"] + 0.5),
        "swing_vertical": ("swing_angle_vertical", 0.01),
        "pixel_size": ("pixel_size_m", rec.geometry["pixel_size_m"] * 1.01),
        "detector_distance": (
            "detector_distance_m",
            rec.geometry["detector_distance_m"] * 1.01,
        ),
        "energy": ("energy_kev", rec.geometry["energy_kev"] + 1.0),
        "stype": ("stype", "Reflection"),
    }[bad]
    geometry = {**rec.geometry, key: value}
    if bad == "stype":  # valid as a Reflection record, so the stype check refuses it
        geometry |= {"alpha_i_deg": 0.2, "specular_x": 3.0, "specular_y": 1.0}
    return dataclasses.replace(rec, geometry=geometry)


def mask_one_pixel(kernel):
    kernel.mask_kernel.evaluate("mask_outlier", zero_loc=np.array([[0], [0]]))
    kernel.mask_apply("mask_outlier")
    assert kernel.mask.sum() == kernel.mask.size - 1


def test_restore_installs_partition_with_kernel_units(kernel_6x7, record_6x7):
    p = kernel_6x7.restore_partition(record_6x7)
    assert kernel_6x7.new_partition is p
    assert p["detector_distance"] == pytest.approx(
        kernel_6x7.metadata["det_dist"]
    )  # mm
    np.testing.assert_array_equal(p["static_roi_map"], record_6x7.static_roi_map)
    assert p["map_units"] == list(record_6x7.map_units) != ["", ""]
    assert record_6x7.mask.dtype == np.uint8  # the window indexes with ~mask
    assert p["mask"].dtype == bool and p["blemish"].dtype == bool
    assert p["source_file"] == kernel_6x7.metadata["source_file"]
    # the file narrows the labels; the kernel's own form is uint32
    assert p["dynamic_roi_map"].dtype == p["static_roi_map"].dtype == np.uint32


def test_ordinary_record_has_no_restored_unknown_and_restores(kernel_6x7, record_6x7):
    assert "restored_unknown" not in record_6x7.attrs  # partition-save writes none
    kernel_6x7.restore_partition(record_6x7)
    assert kernel_6x7.restored_attrs.get("restored_unknown", []) == []


@pytest.mark.parametrize(
    ("bad", "named"),
    [
        ("mask_shape", "mask"),
        ("mask_differs", "mask|label"),
        ("beam_center", "beam_center_x"),
        ("swing", "swing_angle_horizontal"),
        ("beam_center_y", "beam_center_y"),
        ("swing_vertical", "swing_angle_vertical"),
        ("pixel_size", "pixel_size"),
        ("detector_distance", "detector_distance"),
        ("energy", "energy"),
        ("stype", "stype: saved 'Reflection', loaded 'Transmission'"),
        ("unknown_map_name", "map_names"),
        ("blemish_differs", "blemish"),
    ],
)
def test_restore_rejects(kernel_6x7, record_6x7, bad, named):
    # dataclasses.replace of one field; geometry keys via a copied dict
    broken = corrupt(record_6x7, bad)
    with pytest.raises(ValueError, match=named):
        kernel_6x7.restore_partition(broken)
    assert kernel_6x7.new_partition is None and kernel_6x7.restored_attrs is None


def test_mask_differs_message_names_the_mask(kernel_6x7, record_6x7):
    flipped = dataclasses.replace(record_6x7, mask=~record_6x7.mask.astype(bool))
    with pytest.raises(ValueError, match="mask"):
        kernel_6x7.restore_partition(flipped)


def test_valid_record_on_another_mask_is_refused(kernel_6x7, record_6x7):
    mask_one_pixel(kernel_6x7)
    with pytest.raises(ValueError, match="mask differs"):
        kernel_6x7.restore_partition(record_6x7)
    assert kernel_6x7.new_partition is None and kernel_6x7.restored_attrs is None


def test_valid_record_on_another_image_shape_is_refused(record_6x7):
    other = SimpleMaskKernel()
    other.read_data(np.full((6, 8), 10.0), dict(GEOM_6X7))
    with pytest.raises(ValueError, match="differs from the image shape"):
        other.restore_partition(record_6x7)


def test_restore_without_data_or_with_pending_geometry_is_refused(
    kernel_6x7, record_6x7
):
    with pytest.raises(ValueError, match="no data"):
        SimpleMaskKernel().restore_partition(record_6x7)
    kernel_6x7.set_geometry_pending(True)
    with pytest.raises(ValueError, match="geometry"):
        kernel_6x7.restore_partition(record_6x7)


def test_refused_restore_keeps_the_current_partition(kernel_6x7, record_6x7):
    current = kernel_6x7.compute_partition(dq_num=1, sq_num=2, dp_num=1, sp_num=1)
    options = kernel_6x7.partition_options
    with pytest.raises(ValueError):
        kernel_6x7.restore_partition(corrupt(record_6x7, "energy"))
    assert kernel_6x7.new_partition is current
    assert kernel_6x7.partition_options == options


def test_restore_replaces_computed_partition_options(kernel_6x7, record_6x7):
    kernel_6x7.compute_partition(dq_num=1, sq_num=2, dp_num=1, sp_num=1)
    kernel_6x7.restore_partition(record_6x7)
    assert kernel_6x7.partition_options is None
    built = kernel_6x7.build_partition_record()
    assert built.attrs["partition_options"] == record_6x7.attrs["partition_options"]


def test_ellipse_partition_restores(kernel_6x7, tmp_path):
    donor = SimpleMaskKernel()
    donor.read_data(np.full((6, 7), 10.0), dict(GEOM_6X7))
    donor.compute_partition(
        options=PartitionOptions(
            axes=("eq", "ephi"), dq_num=2, sq_num=4, dp_num=1, sp_num=1
        )
    )
    donor.save_partition(str(tmp_path / "e.h5"))
    record = read_partition_file(tmp_path / "e.h5")
    assert kernel_6x7.restore_partition(record)["map_names"] == ["eq", "ephi"]


def test_swung_file_restores_and_keeps_file_provenance(tmp_path):
    path = make_result_h5(tmp_path, swing=(0.001, -0.0005))
    res = load_raw_average(path, "APS_8IDI")
    kernel = SimpleMaskKernel()
    kernel.read_data(res["scattering"], res["metadata"], qmap_result=res["qmap_result"])
    assert res["partition_status"] == "complete", res["partition_problem"]
    before = kernel.geometry_source()
    kernel.restore_partition(
        res["saved_partition"]
    )  # on-image to on-image: no double swing
    assert kernel.geometry_source() == before == {k: "file" for k in GEOMETRY_KEYS}
    assert kernel.assumed_geometry() == frozenset()
    rec = res["saved_partition"]
    assert (
        kernel.new_partition["beam_center_x"],
        kernel.new_partition["beam_center_y"],
    ) == pytest.approx(
        (rec.geometry["beam_center_x"], rec.geometry["beam_center_y"]), abs=1e-9
    )


def test_restored_swung_partition_resaves_with_file_provenance(tmp_path):
    res = load_raw_average(make_result_h5(tmp_path, swing=(0.001, -0.0005)), "APS_8IDI")
    kernel = SimpleMaskKernel()
    kernel.read_data(res["scattering"], res["metadata"], qmap_result=res["qmap_result"])
    kernel.restore_partition(res["saved_partition"])
    kernel.save_partition(str(tmp_path / "p.h5"))
    back = read_partition_file(tmp_path / "p.h5")
    assert json.loads(back.attrs["geometry_source"]) == {
        k: "file" for k in GEOMETRY_KEYS
    }
    assert back.geometry["swing_angle_horizontal"] == 0.001
    assert back.geometry["beam_center_x"] == pytest.approx(
        res["saved_partition"].geometry["beam_center_x"], abs=1e-9
    )
    # a versionless file carries no options: the re-save says so, and invents none
    assert back.attrs["restored_unknown"] == ["partition_options"]
    assert "partition_options" not in back.attrs
    assert "blemish_sources" not in back.attrs


def test_unknown_blemish_is_not_compared(kernel_6x7, record_6x7):
    unknown = dataclasses.replace(
        record_6x7,
        blemish=np.zeros_like(record_6x7.blemish),
        attrs={**record_6x7.attrs, "restored_unknown": ["blemish"]},
    )
    assert kernel_6x7.restore_partition(unknown) is kernel_6x7.new_partition
    assert kernel_6x7.new_partition["blemish"].all()  # the placeholder is not kept


@pytest.mark.parametrize("value", ["blemish", 3, None, [1], [["blemish"]]])
def test_restore_refuses_restored_unknown_that_is_not_a_list_of_strings(
    kernel_6x7, record_6x7, value
):
    kernel_6x7.restore_partition(record_6x7)
    partition, attrs = kernel_6x7.new_partition, kernel_6x7.restored_attrs
    bad = dataclasses.replace(
        record_6x7, attrs={**record_6x7.attrs, "restored_unknown": value}
    )
    with pytest.raises(PartitionValidationError, match="restored_unknown"):
        kernel_6x7.restore_partition(bad)
    assert kernel_6x7.new_partition is partition
    assert kernel_6x7.restored_attrs is attrs


def test_a_bytes_restored_unknown_restores_and_saves(kernel_6x7, record_6x7, tmp_path):
    attrs = {k: v for k, v in record_6x7.attrs.items() if k != "partition_options"}
    attrs["restored_unknown"] = np.array([b"partition_options", b"blemish"])
    kernel_6x7.restore_partition(dataclasses.replace(record_6x7, attrs=attrs))
    kernel_6x7.save_partition(str(tmp_path / "p.h5"))
    back = read_partition_file(tmp_path / "p.h5")
    assert back.attrs["restored_unknown"] == ["partition_options", "blemish"]


def test_restored_partition_saves_round_trip(kernel_6x7, record_6x7, tmp_path):
    kernel_6x7.restore_partition(record_6x7)
    kernel_6x7.save_partition(str(tmp_path / "p.h5"))
    back = read_partition_file(tmp_path / "p.h5")
    np.testing.assert_array_equal(back.static_roi_map, record_6x7.static_roi_map)
    assert (
        back.attrs["partition_options"] == record_6x7.attrs["partition_options"]
    )  # not recomputed, not invented
    assert back.attrs["blemish_sources"] == record_6x7.attrs["blemish_sources"]
    assert "restored_unknown" not in back.attrs


def test_restore_carries_combine_provenance(kernel_6x7, record_6x7, tmp_path):
    extra = {"combined_from": '[{"path": "/a.h5"}]', "combine_note": "left out"}
    kernel_6x7.restore_partition(
        dataclasses.replace(record_6x7, attrs={**record_6x7.attrs, **extra})
    )
    kernel_6x7.save_partition(str(tmp_path / "p.h5"))
    back = read_partition_file(tmp_path / "p.h5")
    assert {k: back.attrs[k] for k in extra} == extra


@pytest.mark.parametrize(
    "names", [["partition_options"], ["partition_options", "blemish"]]
)
def test_resave_of_unknown_provenance_stays_unknown(
    kernel_6x7, record_6x7, tmp_path, names
):
    attrs = {k: v for k, v in record_6x7.attrs.items() if k != "partition_options"}
    kernel_6x7.restore_partition(
        dataclasses.replace(record_6x7, attrs={**attrs, "restored_unknown": names})
    )
    kernel_6x7.save_partition(str(tmp_path / "p.h5"))
    back = read_partition_file(tmp_path / "p.h5")
    assert back.attrs["restored_unknown"] == names and isinstance(
        back.attrs["restored_unknown"], list
    )
    assert "mode" not in dict(
        back.attrs.get("partition_options") or {}
    )  # no invented options


@pytest.mark.parametrize(
    ("unknown", "error"),
    [
        (None, "partition_options"),
        (["blemish"], "partition_options"),
        (np.array([1, 2]), "^restored_unknown"),
    ],
)
def test_missing_options_are_accepted_only_when_listed(
    record_6x7, tmp_path, unknown, error
):
    attrs = {k: v for k, v in record_6x7.attrs.items() if k != "partition_options"}
    if isinstance(unknown, list):
        attrs["restored_unknown"] = unknown
    if not isinstance(unknown, np.ndarray):
        with pytest.raises(PartitionValidationError, match=error):
            write_partition_file(
                dataclasses.replace(record_6x7, attrs=attrs), tmp_path / "w.h5"
            )
    # the reader applies the same rule to a versioned group
    path = tmp_path / "r.h5"
    write_partition_file(record_6x7, path)
    with h5py.File(path, "r+") as f:
        del f["qmap"].attrs["partition_options"]
        if unknown is not None:
            f["qmap"].attrs["restored_unknown"] = (
                unknown
                if isinstance(unknown, np.ndarray)
                else np.array(unknown, dtype=h5py.string_dtype())
            )
    with pytest.raises(PartitionValidationError, match=error.lstrip("^")):
        read_partition_file(path)


def test_mask_edit_clears_restored_partition(kernel_6x7, record_6x7):
    kernel_6x7.restore_partition(record_6x7)
    mask_one_pixel(kernel_6x7)
    assert kernel_6x7.new_partition is None and kernel_6x7.restored_attrs is None


def test_geometry_edit_clears_restored_partition(kernel_6x7, record_6x7):
    kernel_6x7.restore_partition(record_6x7)
    kernel_6x7.update_parameters({"energy": 11.0})
    assert kernel_6x7.new_partition is None and kernel_6x7.restored_attrs is None


def test_noop_apply_after_restore_keeps_the_partition(kernel_6x7, record_6x7):
    kernel_6x7.restore_partition(record_6x7)
    partition = kernel_6x7.new_partition
    kernel_6x7.mask_apply()
    kernel_6x7.mask_action(
        "undo"
    )  # nothing to undo: no revision change, no mask change
    assert kernel_6x7.new_partition is partition
    assert kernel_6x7.restored_attrs is not None


@pytest.mark.parametrize("num_frames", [-1, -2, -100])
def test_any_negative_frame_count_loads_the_stored_mean(tmp_path, num_frames):
    res = load_raw_average(make_result_h5(tmp_path), "APS_8IDI", num_frames=num_frames)
    np.testing.assert_array_equal(res["scattering"], np.full((6, 7), 10.0))


def test_rejected_mask_is_named_when_the_geometry_is_unconfirmed(tmp_path):
    path = make_result_h5(tmp_path, geometry="entry", mask=np.full((6, 7), 2))
    res = load_raw_average(path, "APS_8IDI")
    assert "mask" not in res["metadata"]  # it was not applied
    assert res["partition_status"] == "invalid"
    assert "mask: /xpcs/qmap/mask" in res["partition_problem"]


def test_unknown_provenance_survives_a_second_restore_from_a_result(tmp_path):
    first = SimpleMaskKernel()
    res = load_raw_average(make_result_h5(tmp_path), "APS_8IDI")  # versionless
    first.read_data(res["scattering"], res["metadata"])
    first.restore_partition(res["saved_partition"])
    path, _ = embed_partition_as_result(first, tmp_path)
    again = load_raw_average(path, "APS_8IDI")
    assert again["partition_status"] == "complete", again["partition_problem"]
    second = SimpleMaskKernel()
    second.read_data(again["scattering"], again["metadata"])
    second.restore_partition(again["saved_partition"])
    assert second.restored_attrs["restored_unknown"] == ["partition_options"]
    assert "partition_options" not in second.restored_attrs


def test_a_restored_unknown_that_is_not_a_list_is_not_published(record_6x7, tmp_path):
    attrs = {k: v for k, v in record_6x7.attrs.items() if k != "partition_options"}
    bad = dataclasses.replace(
        record_6x7, attrs={**attrs, "restored_unknown": "partition_options"}
    )
    with pytest.raises(PartitionValidationError, match="restored_unknown"):
        write_partition_file(bad, tmp_path / "p.h5")
    assert not (tmp_path / "p.h5").exists()


def test_a_marker_the_file_already_lists_survives_restore_and_resave(tmp_path):
    path = make_result_h5(tmp_path)  # versionless, so it also lacks the options
    with h5py.File(path, "r+") as f:
        f["/xpcs/qmap"].attrs["restored_unknown"] = ["another_marker"]
    res = load_raw_average(path, "APS_8IDI")
    kernel = SimpleMaskKernel()
    kernel.read_data(res["scattering"], res["metadata"])
    kernel.restore_partition(res["saved_partition"])
    kernel.save_partition(str(tmp_path / "p.h5"))
    back = read_partition_file(tmp_path / "p.h5")
    assert back.attrs["restored_unknown"] == ["partition_options", "another_marker"]


def test_a_saved_record_does_not_share_the_marker_list(kernel_6x7, record_6x7):
    attrs = {k: v for k, v in record_6x7.attrs.items() if k != "partition_options"}
    kernel_6x7.restore_partition(
        dataclasses.replace(
            record_6x7, attrs={**attrs, "restored_unknown": ["partition_options"]}
        )
    )
    kernel_6x7.build_partition_record().attrs["restored_unknown"].append("mine")
    assert kernel_6x7.restored_attrs["restored_unknown"] == ["partition_options"]


def test_restoring_a_reflection_partition_is_refused():
    kernel = SimpleMaskKernel()
    kernel.read_data(
        np.full((120, 140), 10.0),
        dict(GEOM_6X7, stype="Reflection", bcx=100.0, bcy=100.0)
        | {"alpha_i_deg": 0.2, "specular_x": 105.0, "specular_y": 50.0},
    )
    kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    record, partition = kernel.build_partition_record(), kernel.new_partition
    with pytest.raises(ValueError, match="stype: restoring a Reflection partition"):
        kernel.restore_partition(record)
    assert kernel.new_partition is partition and kernel.restored_attrs is None
