import dataclasses
import json
import os
from decimal import Decimal
from fractions import Fraction

import h5py
import numpy as np
import pytest

from tests.unit.simplemask._result_files import embed_partition_as_result, embedded
from tests.unit.simplemask.conftest import FULL, symlink_or_skip
from xpcsviewer.fileIO.g2_regroup import read_g2_regroup
from xpcsviewer.simplemask.partition_file import (
    PartitionUnavailableError,
    parse_partition_group,
    partition_digest,
    read_partition_file,
    write_partition_file,
)
from xpcsviewer.simplemask.reader.beamlines.xpcs_result import XPCSResultReader
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel
from xpcsviewer.simplemask.utils import PartitionValidationError
from xpcsviewer.utils.export_guard import ExportCollisionError


def test_round_trip(partitioned, tmp_path):
    rec = partitioned.build_partition_record()
    write_partition_file(rec, tmp_path / "p.h5")
    back = read_partition_file(tmp_path / "p.h5")
    np.testing.assert_array_equal(back.static_roi_map, rec.static_roi_map)
    assert back.geometry["pixel_size_m"] == pytest.approx(75e-6)
    assert back.geometry["detector_distance_m"] == pytest.approx(5.0)
    assert back.length_unit_source == "file" and back.attrs["layout_version"] == 1
    assert back.frame_note == ""  # attr absent: nothing was noted
    assert json.loads(back.attrs["geometry_source"]) == {
        k: "file" for k in ("bcx", "bcy", "det_dist", "pix_dim", "energy")
    }


def test_user_override_is_saved_as_user(partitioned, tmp_path):
    partitioned.update_parameters({"det_dist": 4000.0})
    partitioned.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    partitioned.save_partition(str(tmp_path / "p.h5"))
    assert (
        json.loads(read_partition_file(tmp_path / "p.h5").attrs["geometry_source"])[
            "det_dist"
        ]
        == "user"
    )


def test_digest_is_canonical(partitioned, tmp_path):
    rec = partitioned.build_partition_record()
    write_partition_file(rec, tmp_path / "a.h5")
    back = read_partition_file(tmp_path / "a.h5")
    write_partition_file(back, tmp_path / "b.h5")
    assert (
        partition_digest(rec)
        == partition_digest(back)
        == read_partition_file(tmp_path / "b.h5").attrs["content_sha256"]
    )
    assert partition_digest(
        dataclasses.replace(rec, map_units=("nm⁻¹", "deg"))
    ) != partition_digest(rec)
    for dt in (">u4", "<u2", "<i8"):  # width and byte order do not matter, values do
        assert partition_digest(
            dataclasses.replace(rec, static_roi_map=rec.static_roi_map.astype(dt))
        ) == partition_digest(rec)
    assert partition_digest(
        dataclasses.replace(rec, scattering=None)
    ) != partition_digest(rec)
    moved = dict(rec.geometry, energy_kev=rec.geometry["energy_kev"] + 1e-9)
    assert partition_digest(
        dataclasses.replace(rec, geometry=moved)
    ) != partition_digest(rec)
    noted = dict(rec.attrs, partition_options="{}")
    assert partition_digest(
        dataclasses.replace(
            rec, attrs=noted, source_file="/elsewhere", frame_note="note"
        )
    ) == partition_digest(rec)


def test_tampered_file_fails_digest(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        f["/qmap/energy"][()] = (
            10.5  # still finite and positive: only the digest can catch it
        )
    with pytest.raises(PartitionValidationError, match="digest"):
        read_partition_file(tmp_path / "p.h5")


def test_versioned_file_must_store_metres(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        for k in ("pixel_size", "detector_distance"):
            f["/qmap"][k][()] = f["/qmap"][k][()] * 1000
            f["/qmap"][k].attrs["unit"] = "mm"
    with pytest.raises(PartitionValidationError, match='unit "m"'):
        read_partition_file(tmp_path / "p.h5")


def test_units_and_attrs_on_disk(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r") as f:
        q = f["/qmap"]
        assert (
            q["pixel_size"].attrs["unit"] == "m" and q["energy"].attrs["unit"] == "keV"
        )
        assert (
            q["beam_center_x"].attrs["unit"] == "pixel" and q["mask"].dtype == np.uint8
        )
        assert (
            json.loads(q.attrs["partition_options"])["dq_num"] == 2
            and q.attrs["xpcsviewer_artifact"] == "partition"
        )


def test_save_does_not_mutate_partition(partitioned, tmp_path):
    before = {
        k: (v.dtype, v.copy())
        for k, v in partitioned.new_partition.items()
        if isinstance(v, np.ndarray)
    }
    partitioned.save_partition(str(tmp_path / "a.h5"))
    partitioned.save_partition(str(tmp_path / "b.h5"))
    for k, (dt, v) in before.items():
        assert partitioned.new_partition[k].dtype == dt
        np.testing.assert_array_equal(partitioned.new_partition[k], v)


def test_existing_destination_without_replace(partitioned, tmp_path):
    (tmp_path / "p.h5").write_bytes(b"original")
    with pytest.raises(FileExistsError):
        partitioned.save_partition(str(tmp_path / "p.h5"))
    assert (tmp_path / "p.h5").read_bytes() == b"original"


@pytest.mark.parametrize(
    "inputs", [list, lambda paths: (p for p in paths)], ids=["list", "generator"]
)
def test_symlink_to_input_is_refused(partitioned, tmp_path, inputs):
    src = tmp_path / "raw.h5"
    src.write_bytes(b"raw")
    symlink_or_skip((tmp_path / "p.h5"), src)
    with pytest.raises(ExportCollisionError):
        partitioned.save_partition(
            str(tmp_path / "p.h5"), input_paths=inputs([str(src)]), replace=True
        )
    assert src.read_bytes() == b"raw"


def test_assumed_geometry_blocks_record(kernel):
    kernel.read_data(
        np.full((8, 8), 10.0),
        {"bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0, "pix_dim": 0.075},
    )
    kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    with pytest.raises(PartitionValidationError, match="energy"):
        kernel.build_partition_record()


def test_save_without_partition_raises(kernel, tmp_path):
    with pytest.raises(PartitionUnavailableError):
        kernel.save_partition(str(tmp_path / "p.h5"))
    assert not (tmp_path / "p.h5").exists()


def test_non_qmap_root_is_refused(partitioned, tmp_path):
    with pytest.raises(ValueError, match="/qmap"):
        partitioned.save_partition(str(tmp_path / "p.h5"), root="/other")


def test_entry_checks_precede_record_and_publication(kernel, tmp_path, monkeypatch):
    monkeypatch.setattr(
        kernel,
        "build_partition_record",
        lambda: pytest.fail("a record was built before the entry checks"),
    )
    with pytest.raises(ValueError, match="/qmap"):
        kernel.save_partition(
            str(tmp_path / "p.h5"), root="/other"
        )  # root is checked first, even with no partition
    with pytest.raises(PartitionUnavailableError):
        kernel.save_partition(str(tmp_path / "p.h5"))
    assert not list(tmp_path.iterdir())  # no destination, no temporary file


def test_destination_guard_precedes_record(kernel, tmp_path, monkeypatch):
    # mirrors tests/unit/test_review_r6_simplemask.py:511-513 and test_review_r7_mask.py:324-327: an incomplete partition still meets the guard first
    monkeypatch.setattr(
        kernel,
        "build_partition_record",
        lambda: pytest.fail("a record was built before the destination guard"),
    )
    raw = tmp_path / "raw.h5"
    raw.write_bytes(b"raw")
    kernel.new_partition = {"x": np.zeros(3)}
    with pytest.raises(ExportCollisionError):
        kernel.save_partition(
            str(raw), input_paths=(str(p) for p in [raw])
        )  # explicit input, a generator
    kernel.metadata["source_file"] = str(raw)
    with pytest.raises(ExportCollisionError):
        kernel.save_partition(
            str(raw)
        )  # no explicit input: the kernel's own source file
    assert raw.read_bytes() == b"raw"


def test_writer_receives_the_materialized_inputs_with_the_source(
    partitioned, tmp_path, monkeypatch
):
    seen = []
    monkeypatch.setattr(
        "xpcsviewer.simplemask.simplemask_kernel.write_partition_file",
        lambda rec, path, **kw: seen.append((path, kw["input_paths"])),
    )
    src, extra = tmp_path / "s.h5", tmp_path / "e.h5"
    partitioned.metadata["source_file"] = str(src)
    partitioned.save_partition(
        str(tmp_path / "p.h5"), input_paths=(str(p) for p in [extra])
    )
    assert seen == [
        (str(tmp_path / "p.h5"), (str(extra), str(src)))
    ]  # one tuple, the unresolved destination


@pytest.mark.parametrize("unit,expected", [("m", 75e-6), ("mm", 75e-6)])
def test_unitless_file_needs_declared_unit(partitioned, tmp_path, unit, expected):
    path = write_versionless(partitioned, tmp_path, unit)
    with pytest.raises(PartitionValidationError, match="length_unit"):
        read_partition_file(path)
    rec = read_partition_file(path, length_unit=unit)
    assert rec.geometry["pixel_size_m"] == pytest.approx(expected)
    assert rec.length_unit_source == f"assumed by caller: {unit}"


def test_versionless_label_dtype_does_not_change_digest(partitioned, tmp_path):
    a = read_partition_file(
        write_versionless(partitioned, tmp_path, "mm", name="a.h5"), length_unit="mm"
    )
    b = read_partition_file(
        write_versionless(partitioned, tmp_path, "mm", name="b.h5", label_dtype="<i8"),
        length_unit="mm",
    )
    assert partition_digest(a) == partition_digest(b)


@pytest.mark.parametrize("units", [("cm", "cm"), ("m", None)])
def test_unknown_or_mixed_unit_attrs_rejected(partitioned, tmp_path, units):
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        for k, u in zip(("pixel_size", "detector_distance"), units):
            if u is not None:
                f["/qmap"][k].attrs["unit"] = u
    with pytest.raises(PartitionValidationError, match="unit"):
        read_partition_file(path, length_unit="m")


def test_unknown_layout_version_rejected(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        f["/qmap"].attrs["layout_version"] = 99
    with pytest.raises(PartitionValidationError, match="layout_version 99"):
        read_partition_file(tmp_path / "p.h5")


CORRUPT = {  # name -> (dataset, new value, text the error must contain)
    "mapping_minus_one": (
        "dynamic_index_mapping",
        lambda v: np.r_[-1, v[1:]],
        "index_mapping",
    ),
    "mapping_unsorted": ("static_index_mapping", lambda v: v[::-1], "index_mapping"),
    "mask_value_2": ("mask", lambda v: np.where(v == 1, 2, v).astype(np.uint8), "mask"),
    "num_pts_zero": ("static_num_pts", lambda v: np.array([0, 1]), "num_pts"),
    "nan_bin_centre": ("dynamic_v_list_dim0", lambda v: np.r_[np.nan, v[1:]], "v_list"),
    "v_list_length": ("static_v_list_dim0", lambda v: v[:-1], "v_list"),
    "v_list_name_mismatch": ("dynamic_v_list_dim0", None, "name"),
}


@pytest.mark.parametrize("corrupt", sorted(CORRUPT))
def test_reader_rejects_invalid_records(partitioned, tmp_path, corrupt):
    path = write_versionless(
        partitioned, tmp_path, "m"
    )  # versionless: no digest, so validation is what fails
    key, change, text = CORRUPT[corrupt]
    with h5py.File(path, "r+") as f:
        if change is None:
            f["/qmap"][key].attrs["name"] = "not_q"
        else:
            new = change(f["/qmap"][key][()])
            attrs = dict(f["/qmap"][key].attrs)
            del f["/qmap"][key]
            f["/qmap"][key] = new
            f["/qmap"][key].attrs.update(attrs)
    with pytest.raises(PartitionValidationError, match=text):
        read_partition_file(path, length_unit="m")


def test_rewriting_a_modified_parsed_record_recomputes_digest(partitioned, tmp_path):
    write_partition_file(partitioned.build_partition_record(), tmp_path / "a.h5")
    back = read_partition_file(
        tmp_path / "a.h5"
    )  # attrs now hold the old content_sha256 and layout_version
    changed = dataclasses.replace(
        back,
        geometry=dict(back.geometry, energy_kev=back.geometry["energy_kev"] + 1.0),
        attrs=dict(back.attrs, layout_version=99),
    )
    write_partition_file(changed, tmp_path / "b.h5")
    again = read_partition_file(
        tmp_path / "b.h5"
    )  # a stale digest or version attr would be refused here
    assert (
        again.attrs["content_sha256"]
        == partition_digest(changed)
        != back.attrs["content_sha256"]
    )
    assert again.attrs["layout_version"] == 1


def test_extra_attr_round_trips(partitioned, tmp_path):
    rec = partitioned.build_partition_record()
    write_partition_file(
        dataclasses.replace(rec, attrs=dict(rec.attrs, blemish_sources="[]")),
        tmp_path / "p.h5",
    )
    assert read_partition_file(tmp_path / "p.h5").attrs["blemish_sources"] == "[]"


NOTE = "averaged frame range unknown"


def test_frame_note_round_trips_and_resaves(partitioned, tmp_path):
    partitioned.metadata["source_frame_note"] = NOTE
    partitioned.save_partition(str(tmp_path / "a.h5"))
    with h5py.File(tmp_path / "a.h5", "r") as f:
        assert (
            f["/qmap"].attrs["source_frame_note"] == NOTE
            and "source_frames" not in f["/qmap"].attrs
        )
    back = read_partition_file(tmp_path / "a.h5")
    assert back.frame_note == NOTE and "source_frame_note" not in back.attrs
    write_partition_file(back, tmp_path / "b.h5")
    assert read_partition_file(tmp_path / "b.h5").frame_note == NOTE


def test_absent_frame_note_reads_empty_and_is_not_written(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r") as f:
        assert "source_frame_note" not in f["/qmap"].attrs
    assert read_partition_file(tmp_path / "p.h5").frame_note == ""


def test_known_range_writes_source_frames_and_no_note(partitioned, tmp_path):
    partitioned.metadata["source_frames"] = {"begin": 0, "end": 4, "total": 4}
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r") as f:
        assert json.loads(f["/qmap"].attrs["source_frames"]) == {
            "begin": 0,
            "end": 4,
            "total": 4,
        }
        assert "source_frame_note" not in f["/qmap"].attrs
    assert read_partition_file(tmp_path / "p.h5").frame_note == ""


def test_writer_refuses_range_and_note_together(partitioned, tmp_path):
    rec = partitioned.build_partition_record()
    both = dataclasses.replace(
        rec,
        attrs=dict(
            rec.attrs, source_frames=json.dumps({"begin": 0, "end": 4, "total": 4})
        ),
        frame_note=NOTE,
    )
    with pytest.raises(
        PartitionValidationError, match="source_frames.*source_frame_note"
    ):
        write_partition_file(both, tmp_path / "p.h5")
    assert not (tmp_path / "p.h5").exists()
    write_partition_file(
        dataclasses.replace(both, frame_note=""), tmp_path / "a.h5"
    )  # range alone is permitted
    write_partition_file(
        dataclasses.replace(both, attrs=rec.attrs), tmp_path / "b.h5"
    )  # note alone is permitted


def test_reader_refuses_file_carrying_range_and_note(partitioned, tmp_path):
    partitioned.metadata["source_frames"] = {"begin": 0, "end": 4, "total": 4}
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        f["/qmap"].attrs["source_frame_note"] = (
            NOTE  # not in the digest: only validation refuses it
        )
    with pytest.raises(
        PartitionValidationError, match="source_frames.*source_frame_note"
    ):
        read_partition_file(tmp_path / "p.h5")
    with pytest.raises(
        PartitionValidationError, match="source_frames.*source_frame_note"
    ):
        parse_embedded(embedded(tmp_path / "p.h5", tmp_path))


def test_non_string_frame_note_is_refused(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        f["/qmap"].attrs["source_frame_note"] = 7
    with pytest.raises(PartitionValidationError, match="source_frame_note"):
        read_partition_file(tmp_path / "p.h5")


def parse_embedded(path, **kw):
    with h5py.File(path, "r") as f:
        return parse_partition_group(f["/xpcs/qmap"], **kw)


def test_read_partition_file_delegates_to_the_group_parser(
    partitioned, tmp_path, monkeypatch
):
    from xpcsviewer.simplemask import partition_file

    partitioned.save_partition(str(tmp_path / "p.h5"))
    names = []
    real = partition_file.parse_partition_group
    monkeypatch.setattr(
        partition_file,
        "parse_partition_group",
        lambda g, **k: names.append(g.name) or real(g, **k),
    )
    read_partition_file(tmp_path / "p.h5")
    assert names == ["/qmap"]


def test_parsed_group_equals_the_standalone_read(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    whole = read_partition_file(tmp_path / "p.h5")
    part = parse_embedded(embedded(tmp_path / "p.h5", tmp_path))
    assert (
        partition_digest(part)
        == partition_digest(whole)
        == whole.attrs["content_sha256"]
    )
    np.testing.assert_array_equal(part.static_roi_map, whole.static_roi_map)
    assert part.length_unit_source == "file" and part.geometry == whole.geometry


def test_tampered_versioned_group_is_refused_when_embedded(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    out = embedded(tmp_path / "p.h5", tmp_path)
    with h5py.File(out, "r+") as f:
        f["/xpcs/qmap/energy"][()] = (
            10.5  # structurally valid; only the digest catches it
        )
    with pytest.raises(PartitionValidationError, match="digest"):
        parse_embedded(out)


def test_versioned_group_needs_exact_units_when_embedded(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    out = embedded(tmp_path / "p.h5", tmp_path)
    with h5py.File(out, "r+") as f:
        for k in ("pixel_size", "detector_distance"):
            f["/xpcs/qmap"][k][()] = f["/xpcs/qmap"][k][()] * 1000
            f["/xpcs/qmap"][k].attrs["unit"] = "mm"
    with pytest.raises(PartitionValidationError, match='unit "m"'):
        parse_embedded(out)


def test_versioned_group_refuses_unknown_layout_and_missing_source_file(
    partitioned, tmp_path
):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    out = embedded(tmp_path / "p.h5", tmp_path, "a.h5")
    with h5py.File(out, "r+") as f:
        del f[
            "/xpcs/qmap/source_file"
        ]  # not in the digest: only the strict presence check refuses it
    with pytest.raises(PartitionValidationError, match="source_file"):
        parse_embedded(out)
    out = embedded(tmp_path / "p.h5", tmp_path, "b.h5")
    with h5py.File(out, "r+") as f:
        f["/xpcs/qmap"].attrs["layout_version"] = 99
    with pytest.raises(PartitionValidationError, match="layout_version 99"):
        parse_embedded(out)


def test_versionless_group_is_normalized_leniently(partitioned, tmp_path):
    path = write_versionless(partitioned, tmp_path, "mm")
    with h5py.File(path, "r+") as f:
        del f[
            "/qmap/source_file"
        ]  # optional in a versionless group; `scattering` was never written
    out = embedded(path, tmp_path)
    with pytest.raises(PartitionValidationError, match="length_unit"):
        parse_embedded(out)
    rec = parse_embedded(out, length_unit="mm")
    assert (
        rec.scattering is None
        and rec.source_file == ""
        and rec.geometry["pixel_size_m"] == pytest.approx(75e-6)
    )
    assert (
        rec.length_unit_source == "assumed by caller: mm"
        and "layout_version" not in rec.attrs
    )


def test_versionless_group_still_runs_record_validation(partitioned, tmp_path):
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        v = f["/qmap/dynamic_index_mapping"][()]
        del f["/qmap/dynamic_index_mapping"]
        f["/qmap/dynamic_index_mapping"] = np.r_[-1, v[1:]]
    with pytest.raises(PartitionValidationError, match="index_mapping"):
        parse_embedded(embedded(path, tmp_path), length_unit="m")


def test_regroup_reads_saved_file(partitioned, tmp_path, synthetic_g2_source):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    assert (
        read_g2_regroup(synthetic_g2_source, tmp_path / "p.h5").dynamic_bin_ids.size
        == 2
    )


def write_versionless(kernel, tmp_path, unit, *, name="old.h5", label_dtype=None):
    p, path = kernel.new_partition, tmp_path / name
    with h5py.File(path, "w") as f:
        g = f.create_group("qmap")
        for key, val in p.items():
            if val is None:
                continue
            if key in ("pixel_size", "detector_distance"):  # kernel stores mm
                val = float(val) * {"m": 1e-3, "mm": 1.0}[unit]
            elif label_dtype and key in ("dynamic_roi_map", "static_roi_map"):
                val = np.asarray(val).astype(label_dtype)
            g[key] = val
            if "_v_list_dim" in key:
                dim = int(key[-1])
                g[key].attrs.update(
                    unit=p["map_units"][dim],
                    name=p["map_names"][dim],
                    size=np.asarray(val).size,
                )
        g.attrs["hash"] = "legacy"
        g.attrs["version"] = "0.0"  # no layout_version, no unit attrs
    return path


def _replace(group, key, value):
    del group[key]
    group[key] = value


MALFORMED = {  # name -> (mutation of the /qmap group, text the error must contain)
    "mask_missing": (lambda g: g.__delitem__("mask"), "mask"),
    "mask_is_a_group": (
        lambda g: (g.__delitem__("mask"), g.create_group("mask")),
        "mask",
    ),
    "mask_3d": (lambda g: _replace(g, "mask", np.ones((2, 8, 8), np.uint8)), "mask"),
    "energy_vector": (lambda g: _replace(g, "energy", np.array([1.0, 2.0])), "energy"),
    "energy_text": (lambda g: _replace(g, "energy", "x"), "energy"),
    "names_not_text": (
        lambda g: _replace(g, "map_names", np.array([1, 2])),
        "map_names",
    ),
    "source_file_missing": (lambda g: g.__delitem__("source_file"), "source_file"),
    "scattering_1d": (
        lambda g: _replace(g, "scattering", np.ones(4, np.float32)),
        "scattering",
    ),
    "swing_text": (
        lambda g: g.attrs.__setitem__("swing_angle_horizontal", "x"),
        "swing_angle_horizontal",
    ),
    "stype_number": (lambda g: g.attrs.__setitem__("stype", 3), "stype"),
    "digest_missing": (
        lambda g: g.attrs.__delitem__("content_sha256"),
        "content_sha256",
    ),
    "layout_version_text": (
        lambda g: g.attrs.__setitem__("layout_version", "1"),
        "layout_version",
    ),
    "pixel_size_negative": (
        lambda g: g["pixel_size"].__setitem__((), -1.0),
        "pixel_size",
    ),
    "blemish_wrong_shape": (
        lambda g: _replace(g, "blemish", np.ones((4, 4), np.uint8)),
        "blemish",
    ),
    "roi_map_float": (
        lambda g: _replace(g, "static_roi_map", g["static_roi_map"][()].astype(float)),
        "static_roi_map",
    ),
}


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_malformed_versioned_file_is_a_validation_error(partitioned, tmp_path, case):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    change, text = MALFORMED[case]
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        change(f["/qmap"])
    with pytest.raises(PartitionValidationError, match=text):
        read_partition_file(tmp_path / "p.h5")


def test_foreign_files_are_refused(tmp_path):
    with h5py.File(tmp_path / "foreign.h5", "w") as f:
        f["x"] = 1
        f["qmap"] = 1
    with pytest.raises(PartitionValidationError, match="qmap"):
        read_partition_file(tmp_path / "foreign.h5")
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f["x"] = 1
    with pytest.raises(PartitionValidationError, match="/qmap"):
        read_partition_file(tmp_path / "other.h5")
    (tmp_path / "junk.h5").write_bytes(b"not hdf5")
    with pytest.raises(OSError):
        read_partition_file(tmp_path / "junk.h5")


def test_failed_write_leaves_no_file_and_keeps_the_destination(partitioned, tmp_path):
    rec = partitioned.build_partition_record()
    bad = dataclasses.replace(rec, dynamic_num_pts=(0, 1))
    (tmp_path / "p.h5").write_bytes(b"original")
    with pytest.raises(PartitionValidationError, match="num_pts"):
        write_partition_file(bad, tmp_path / "p.h5", replace=True)
    assert (tmp_path / "p.h5").read_bytes() == b"original"
    assert [p.name for p in tmp_path.iterdir()] == ["p.h5"]


ARRAY = np.array([1, 2])
ARRAY_ATTRS = {  # name -> (mutation of the /qmap group, text the error must contain)
    "pixel_unit": (lambda g: g["pixel_size"].attrs.__setitem__("unit", ARRAY), "unit"),
    "energy_unit": (lambda g: g["energy"].attrs.__setitem__("unit", ARRAY), "unit"),
    "v_list_name": (
        lambda g: g["static_v_list_dim0"].attrs.__setitem__("name", ARRAY),
        "static_v_list_dim0",
    ),
    "v_list_unit": (
        lambda g: g["dynamic_v_list_dim1"].attrs.__setitem__("unit", ARRAY),
        "dynamic_v_list_dim1",
    ),
    "v_list_size": (
        lambda g: g["dynamic_v_list_dim0"].attrs.__setitem__("size", ARRAY),
        "dynamic_v_list_dim0",
    ),
    "digest": (
        lambda g: g.attrs.__setitem__("content_sha256", ARRAY),
        "content_sha256",
    ),
    "layout_version": (
        lambda g: g.attrs.__setitem__("layout_version", ARRAY),
        "layout_version",
    ),
    "frame_note": (
        lambda g: g.attrs.__setitem__("source_frame_note", ARRAY),
        "source_frame_note",
    ),
}


@pytest.mark.parametrize("case", sorted(ARRAY_ATTRS))
def test_array_valued_attrs_are_validation_errors(partitioned, tmp_path, case):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    change, text = ARRAY_ATTRS[case]
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        change(f["/qmap"])
    with pytest.raises(PartitionValidationError, match=text):
        read_partition_file(tmp_path / "p.h5")


@pytest.mark.parametrize("name", ["pixel_size", "detector_distance"])
def test_array_valued_unit_in_a_versionless_file_is_refused(
    partitioned, tmp_path, name
):
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        f["/qmap"][name].attrs["unit"] = ARRAY
    with pytest.raises(PartitionValidationError, match="unit"):
        read_partition_file(path, length_unit="m")


def test_unknown_length_unit_is_a_validation_error(partitioned, tmp_path):
    path = write_versionless(partitioned, tmp_path, "m")
    with pytest.raises(PartitionValidationError, match="length_unit"):
        read_partition_file(path, length_unit="cm")


def test_v_list_attributes_are_checked_before_index_mapping(partitioned, tmp_path):
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        f["/qmap/dynamic_v_list_dim0"].attrs["name"] = "not_q"
        v = f["/qmap/dynamic_index_mapping"][()]
        _replace(f["/qmap"], "dynamic_index_mapping", np.r_[-1, v[1:]])
    with pytest.raises(PartitionValidationError, match="dynamic_v_list_dim0"):
        read_partition_file(path, length_unit="m")


def test_non_finite_v_list_is_reported_before_its_length(partitioned, tmp_path):
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        v = f["/qmap/dynamic_v_list_dim0"][()]
        _replace(f["/qmap"], "dynamic_v_list_dim0", np.r_[np.nan, v[1:-1]])
    with pytest.raises(PartitionValidationError, match="finite"):
        read_partition_file(path, length_unit="m")


def test_millimetres_convert_identically_in_kernel_and_reader(partitioned, tmp_path):
    rec = partitioned.build_partition_record()
    back = read_partition_file(
        write_versionless(partitioned, tmp_path, "mm"), length_unit="mm"
    )
    for key in ("pixel_size_m", "detector_distance_m"):
        assert (
            back.geometry[key] == rec.geometry[key]
        )  # exact: one digest per partition


def test_package_version_is_stored(partitioned, tmp_path):
    import xpcsviewer

    partitioned.save_partition(str(tmp_path / "p.h5"))
    assert (
        read_partition_file(tmp_path / "p.h5").attrs["version"]
        == xpcsviewer.__version__
    )


# ----------------------------------------------------------------------------
# Fix round 1 (review of b44bbfc)
# ----------------------------------------------------------------------------

UNREADABLE_RECORDS = {  # name -> (record -> record the reader would refuse, text)
    "extra_geometry_key": (
        lambda r: dataclasses.replace(r, geometry=dict(r.geometry, extra=1.0)),
        "extra",
    ),
    "stype_not_text": (
        lambda r: dataclasses.replace(r, geometry=dict(r.geometry, stype=3)),
        "stype",
    ),
    "frame_note_not_text": (
        lambda r: dataclasses.replace(r, frame_note=7),
        "source_frame_note",
    ),
    "one_v_list_axis": (
        lambda r: dataclasses.replace(r, dynamic_v_list=r.dynamic_v_list[:1]),
        "dynamic_v_list",
    ),
    "scattering_1d": (
        lambda r: dataclasses.replace(r, scattering=np.ones(4, np.float32)),
        "scattering",
    ),
    "scattering_wrong_shape": (
        lambda r: dataclasses.replace(r, scattering=np.ones((0, 3), np.float32)),
        "scattering.*shape",
    ),
    "scattering_transposed_shape": (
        lambda r: dataclasses.replace(r, scattering=np.ones((4, 8), np.float32)),
        "scattering.*shape",
    ),
    "scattering_complex": (
        lambda r: dataclasses.replace(r, scattering=r.scattering.astype(complex)),
        "scattering.*dtype",
    ),
    "scattering_bool": (
        lambda r: dataclasses.replace(r, scattering=r.scattering > 0),
        "scattering.*dtype",
    ),
    "scattering_text": (
        lambda r: dataclasses.replace(r, scattering=r.scattering.astype(str)),
        "scattering.*dtype",
    ),
    "map_names_scalar_string": (
        lambda r: dataclasses.replace(r, map_names="qx"),
        "map_names",
    ),
    "map_units_scalar_string": (
        lambda r: dataclasses.replace(r, map_units="mm"),
        "map_units",
    ),
    "map_names_three": (
        lambda r: dataclasses.replace(r, map_names=("q", "phi", "x")),
        "map_names",
    ),
    "map_units_nested": (
        lambda r: dataclasses.replace(r, map_units=(("a", "b"), "c")),
        "map_units",
    ),
    "source_file_relative": (
        lambda r: dataclasses.replace(r, source_file="rel/input.h5"),
        "source_file",
    ),
    "source_file_not_text": (
        lambda r: dataclasses.replace(r, source_file=3),
        "source_file",
    ),
}


@pytest.mark.parametrize("case", sorted(UNREADABLE_RECORDS))
def test_writer_refuses_what_the_reader_would_refuse(partitioned, tmp_path, case):
    change, text = UNREADABLE_RECORDS[case]
    record = change(partitioned.build_partition_record())
    with pytest.raises(PartitionValidationError, match=text):
        write_partition_file(record, tmp_path / "p.h5")
    assert not list(tmp_path.iterdir())


def test_writer_accepts_absolute_and_empty_source_file(partitioned, tmp_path):
    record = partitioned.build_partition_record()
    absolute = str(tmp_path / "input.h5")
    write_partition_file(
        dataclasses.replace(record, source_file=absolute), tmp_path / "a.h5"
    )
    assert read_partition_file(tmp_path / "a.h5").source_file == absolute
    write_partition_file(dataclasses.replace(record, source_file=""), tmp_path / "b.h5")
    assert read_partition_file(tmp_path / "b.h5").source_file == ""


def test_kernel_records_the_source_file_as_an_absolute_path(partitioned):
    partitioned.new_partition["source_file"] = "rel/input.h5"
    assert partitioned.build_partition_record().source_file == os.path.abspath(
        "rel/input.h5"
    )
    partitioned.new_partition["source_file"] = ""
    assert partitioned.build_partition_record().source_file == ""


@pytest.mark.parametrize("name", ["swing_angle_horizontal", "swing_angle_vertical"])
def test_complex_swing_attribute_is_refused(partitioned, tmp_path, name):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        f["/qmap"].attrs[name] = np.complex128(1j)
    with pytest.raises(PartitionValidationError, match=name):
        read_partition_file(tmp_path / "p.h5")


def test_dangling_links_are_validation_errors(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        del f["/qmap/source_file"]
        f["/qmap/source_file"] = h5py.SoftLink("/nowhere")
    with pytest.raises(PartitionValidationError, match="source_file"):
        read_partition_file(tmp_path / "p.h5")
    with h5py.File(tmp_path / "q.h5", "w") as f:
        f["qmap"] = h5py.SoftLink("/nowhere")
    with pytest.raises(PartitionValidationError, match="/qmap"):
        read_partition_file(tmp_path / "q.h5")


def test_dangling_optional_scattering_link_is_refused(partitioned, tmp_path):
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        f["/qmap/scattering"] = h5py.SoftLink("/nowhere")
    with pytest.raises(PartitionValidationError, match="scattering"):
        read_partition_file(path, length_unit="m")


def test_invalid_utf8_is_a_validation_error(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        del f["/qmap/source_file"]
        f["/qmap"].create_dataset(
            "source_file",
            data=np.array(b"/a/\xff", dtype=object),
            dtype=h5py.string_dtype(),
        )
    with pytest.raises(PartitionValidationError, match="source_file"):
        read_partition_file(tmp_path / "p.h5")


def test_table_errors_precede_attribute_type_errors(partitioned, tmp_path):
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        g = f["/qmap"]
        _replace(g, "mask", np.where(g["mask"][()], 2, 0).astype(np.uint8))
        g.attrs["swing_angle_horizontal"] = "x"
    with pytest.raises(PartitionValidationError, match="mask"):
        read_partition_file(path, length_unit="m")
    path = write_versionless(partitioned, tmp_path, "m", name="b.h5")
    with h5py.File(path, "r+") as f:
        g = f["/qmap"]
        v = g["dynamic_index_mapping"][()]
        _replace(g, "dynamic_index_mapping", np.r_[-1, v[1:]])
        g.attrs["source_frame_note"] = 7
        g.attrs["stype"] = 3
    with pytest.raises(PartitionValidationError, match="index_mapping"):
        read_partition_file(path, length_unit="m")


def test_numpy_scalar_options_are_saved(kernel, tmp_path):
    kernel.compute_partition(
        dq_num=np.int64(2),
        sq_num=np.int64(4),
        dp_num=1,
        sp_num=1,
        phi_offset=np.float32(0),
    )
    kernel.save_partition(str(tmp_path / "p.h5"))
    options = json.loads(
        read_partition_file(tmp_path / "p.h5").attrs["partition_options"]
    )
    assert (
        options["phi_offset"] == 0.0
        and options["dq_num"] == 2
        and options["sq_num"] == 4
    )


# ----------------------------------------------------------------------------
# Fix round 2
# ----------------------------------------------------------------------------

BAD_TEXT_ATTRS = {  # name -> (attribute, value written to it)
    "stype_fixed_width": ("stype", np.bytes_(bytes([255]))),
    "note_fixed_width": ("source_frame_note", np.bytes_(bytes([255]))),
    "stype_variable_length": ("stype", np.array(b"a\xff", dtype=object)),
    "note_variable_length": ("source_frame_note", np.array(b"\xff", dtype=object)),
}


def _set_bad_text(group, attribute, value):
    if isinstance(value, np.ndarray):
        group.attrs.create(attribute, data=value, dtype=h5py.string_dtype())
    else:
        group.attrs[attribute] = value


@pytest.mark.parametrize("case", sorted(BAD_TEXT_ATTRS))
def test_invalidly_encoded_attribute_text_is_a_validation_error(
    partitioned, tmp_path, case
):
    attribute, value = BAD_TEXT_ATTRS[case]
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        _set_bad_text(f["/qmap"], attribute, value)
    with pytest.raises(PartitionValidationError, match=attribute):
        read_partition_file(tmp_path / "p.h5")


@pytest.mark.parametrize("case", sorted(BAD_TEXT_ATTRS))
def test_table_errors_precede_invalid_text(partitioned, tmp_path, case):
    attribute, value = BAD_TEXT_ATTRS[case]
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        g = f["/qmap"]
        _replace(g, "mask", np.where(g["mask"][()], 2, 0).astype(np.uint8))
        _set_bad_text(g, attribute, value)
    with pytest.raises(PartitionValidationError, match="mask"):
        read_partition_file(path, length_unit="m")


def test_invalid_text_dataset_does_not_preempt_table_errors(partitioned, tmp_path):
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        g = f["/qmap"]
        _replace(g, "mask", np.where(g["mask"][()], 2, 0).astype(np.uint8))
        del g["source_file"]
        g.create_dataset(
            "source_file",
            data=np.array(b"/a/\xff", dtype=object),
            dtype=h5py.string_dtype(),
        )
    with pytest.raises(PartitionValidationError, match="mask"):
        read_partition_file(path, length_unit="m")


def test_longdouble_options_are_saved(kernel, tmp_path):
    kernel.compute_partition(
        mode="x-y", dq_num=2, sq_num=4, dp_num=1, sp_num=1, phi_offset=np.longdouble(0)
    )
    kernel.save_partition(str(tmp_path / "p.h5"))
    options = json.loads(
        read_partition_file(tmp_path / "p.h5").attrs["partition_options"]
    )
    assert options["phi_offset"] == 0.0 and isinstance(options["phi_offset"], float)


# ----------------------------------------------------------------------------
# Fix round 3
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,given,expected",
    [
        ("q-phi", {"phi_offset": None}, {"phi_offset": None}),
        ("x-y", {"symmetry_fold": None}, {"symmetry_fold": None}),
        ("q-phi", {"symmetry_fold": True}, {"symmetry_fold": True}),
        ("q-phi", {"symmetry_fold": np.bool_(True)}, {"symmetry_fold": True}),
        ("q-phi", {"phi_offset": np.float32(0.5)}, {"phi_offset": 0.5}),
    ],
    ids=["phi_none", "fold_none", "fold_true", "fold_np_true", "phi_float32"],
)
def test_partition_options_keep_none_and_booleans(
    kernel, tmp_path, mode, given, expected
):
    kernel.compute_partition(mode=mode, dq_num=2, sq_num=4, dp_num=1, sp_num=1, **given)
    assert kernel.new_partition is not None
    kernel.save_partition(str(tmp_path / "p.h5"))
    options = json.loads(
        read_partition_file(tmp_path / "p.h5").attrs["partition_options"]
    )
    for key, value in expected.items():
        assert options[key] == value and type(options[key]) is type(value)


def test_nothing_is_installed_if_the_options_cannot_be_built(kernel, monkeypatch):
    from xpcsviewer.simplemask import simplemask_kernel

    def boom(value):
        raise RuntimeError("options")

    monkeypatch.setattr(simplemask_kernel, "_plain_option", boom)
    with pytest.raises(RuntimeError, match="options"):
        kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    assert kernel.new_partition is None and kernel._partition_options is None


BAD_MAP_TEXT = {
    "names_fixed": ("map_names", np.array([b"q", bytes([255])], dtype="S2")),
    "names_variable": ("map_names", np.array([b"q", b"\xff"], dtype=object)),
    "units_fixed": ("map_units", np.array([b"a", bytes([255])], dtype="S2")),
    "units_variable": ("map_units", np.array([b"a", b"\xff"], dtype=object)),
}


@pytest.mark.parametrize("case", sorted(BAD_MAP_TEXT))
def test_invalid_map_text_names_its_own_dataset(partitioned, tmp_path, case):
    name, value = BAD_MAP_TEXT[case]
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        g = f["/qmap"]
        del g[name]
        if value.dtype == object:
            g.create_dataset(name, data=value, dtype=h5py.string_dtype())
        else:
            g[name] = value
    with pytest.raises(PartitionValidationError, match=name):
        read_partition_file(tmp_path / "p.h5")


def test_a_bad_mask_still_precedes_invalid_map_text(partitioned, tmp_path):
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        g = f["/qmap"]
        _replace(g, "mask", np.where(g["mask"][()], 2, 0).astype(np.uint8))
        del g["map_names"]
        g.create_dataset(
            "map_names",
            data=np.array([b"q", b"\xff"], dtype=object),
            dtype=h5py.string_dtype(),
        )
    with pytest.raises(PartitionValidationError, match="mask"):
        read_partition_file(path, length_unit="m")


# ----------------------------------------------------------------------------
# Fix round 4: options are advisory provenance; a save never fails because of them
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,given,key,expected",
    [
        ("q-phi", {"phi_offset": np.array(0.0)}, "phi_offset", 0.0),
        ("x-y", {"symmetry_fold": np.array(1)}, "symmetry_fold", 1),
        ("q-phi", {"phi_offset": Fraction(1, 2)}, "phi_offset", 0.5),
        ("q-phi", {"phi_offset": Decimal("0.5")}, "phi_offset", 0.5),
    ],
    ids=["array_phi", "array_fold", "fraction", "decimal"],
)
def test_unusual_option_values_still_save(kernel, tmp_path, mode, given, key, expected):
    kernel.compute_partition(mode=mode, dq_num=2, sq_num=4, dp_num=1, sp_num=1, **given)
    kernel.save_partition(str(tmp_path / "p.h5"))
    options = json.loads(
        read_partition_file(tmp_path / "p.h5").attrs["partition_options"]
    )
    assert options[key] == expected


def test_arbitrary_option_object_is_recorded_as_its_repr(partitioned, tmp_path):
    class Odd:
        def __repr__(self):
            return "<odd>"

    partitioned._partition_options["phi_offset"] = Odd()
    partitioned.save_partition(str(tmp_path / "p.h5"))
    options = json.loads(
        read_partition_file(tmp_path / "p.h5").attrs["partition_options"]
    )
    assert options["phi_offset"] == "<odd>"


# ----------------------------------------------------------------------------
# Fix round 5: no option value, however hostile, fails a save
# ----------------------------------------------------------------------------


def _cyclic_list():
    value = []
    value.append(value)
    return value


def _self_referencing_array():
    value = np.empty(1, dtype=object)
    value[0] = value
    return value


class _RaisingRepr:
    def __repr__(self):
        raise RuntimeError("no repr")


class _RaisingTolist(np.ndarray):
    def tolist(self):
        raise RuntimeError("no tolist")


HOSTILE_OPTIONS = {
    "cyclic_list": _cyclic_list,
    "self_referencing_array": _self_referencing_array,
    "huge_int": lambda: 10**5000,
    "raising_repr": _RaisingRepr,
    "raising_tolist": lambda: np.zeros(2).view(_RaisingTolist),
    "huge_fraction": lambda: Fraction(10**5000, 3),
}


@pytest.mark.parametrize("case", sorted(HOSTILE_OPTIONS))
def test_hostile_option_values_never_fail_a_save(partitioned, tmp_path, case):
    partitioned._partition_options["phi_offset"] = HOSTILE_OPTIONS[case]()
    partitioned.save_partition(str(tmp_path / "p.h5"))
    options = json.loads(
        read_partition_file(tmp_path / "p.h5").attrs["partition_options"]
    )
    assert isinstance(options, dict)


def test_ordinary_options_serialize_unchanged(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    stored = read_partition_file(tmp_path / "p.h5").attrs["partition_options"]
    assert stored == json.dumps(partitioned._partition_options)


# ----------------------------------------------------------------------------
# Fix round 6: the guard itself cannot raise
# ----------------------------------------------------------------------------


class _UnprintableError(ValueError):
    def __str__(self):
        raise RuntimeError("no str")


class _HostileDict(dict):
    def items(self):
        raise _UnprintableError()


def test_the_serialization_guard_cannot_itself_raise(partitioned, tmp_path):
    partitioned._partition_options["phi_offset"] = _HostileDict(a=1)
    partitioned.save_partition(str(tmp_path / "p.h5"))
    assert read_partition_file(tmp_path / "p.h5").attrs["partition_options"] == "{}"


def test_record_source_file_keeps_absolute_spelling_and_absolutizes_relative(
    partitioned, tmp_path
):
    spelled = os.path.join(tmp_path, "alias", "..", "raw.h5")
    partitioned.metadata["source_file"] = spelled
    partitioned.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    assert partitioned.build_partition_record().source_file == spelled
    partitioned.metadata["source_file"] = "rel/raw.h5"
    partitioned.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    assert partitioned.build_partition_record().source_file == os.path.abspath(
        "rel/raw.h5"
    )


def test_record_source_file_uses_fspath_not_str(partitioned, tmp_path):
    class Labelled:
        def __fspath__(self):
            return str(tmp_path / "real.h5")

        def __str__(self):
            return "display label"

    partitioned.metadata["source_file"] = Labelled()
    partitioned.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    out = tmp_path / "q.h5"
    partitioned.save_partition(str(out))
    assert read_partition_file(out).source_file == str(tmp_path / "real.h5")


@pytest.mark.skipif(
    np.finfo(np.longdouble).max < np.longdouble("1e400"),
    reason="longdouble is no wider than float64 here",
)
def test_bin_centre_that_overflows_float64_is_refused_before_publishing(
    partitioned, tmp_path
):
    record = partitioned.build_partition_record()
    wide = record.dynamic_v_list[0].astype(np.longdouble)
    wide[0] = np.longdouble("1e4000")  # finite as longdouble, infinite once stored
    bad = dataclasses.replace(record, dynamic_v_list=(wide, record.dynamic_v_list[1]))
    out = tmp_path / "bad.h5"
    with pytest.raises(PartitionValidationError, match="dynamic_v_list_dim0"):
        write_partition_file(bad, out)
    assert not out.exists() and list(tmp_path.iterdir()) == []
    ordinary = dataclasses.replace(
        record,
        dynamic_v_list=(
            record.dynamic_v_list[0].astype(np.longdouble),
            record.dynamic_v_list[1],
        ),
    )
    write_partition_file(ordinary, out)
    assert read_partition_file(out).static_num_pts == record.static_num_pts


def _replace_dataset(group, name, data):
    del group[name]
    group.create_dataset(name, data=data)


def test_negative_label_in_a_hand_edited_group_is_refused(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        q = f["/qmap"]
        mask = q["mask"][()]
        mask[0, 0] = 0
        _replace_dataset(q, "mask", mask)
        for name in ("dynamic_roi_map", "static_roi_map"):
            labels = q[name][()].astype(np.int16)
            labels[0, 0] = -7  # excluded pixel: not caught by the 0/1 coincidence
            _replace_dataset(q, name, labels)
    with pytest.raises(PartitionValidationError, match="negative"):
        read_partition_file(tmp_path / "p.h5")


def test_timedelta_labels_are_refused_when_writing(partitioned, tmp_path):
    rec = partitioned.build_partition_record()
    labels = np.ones(rec.mask.shape, "m8[ns]")
    with pytest.raises(PartitionValidationError, match="integer dtype"):
        write_partition_file(
            dataclasses.replace(rec, static_roi_map=labels), tmp_path / "t.h5"
        )
    assert not (tmp_path / "t.h5").exists()


@pytest.mark.parametrize("dtype", [np.int16, np.int64, np.float32, np.float64])
def test_signed_counts_and_invalid_pixel_markers_still_save(
    partitioned, tmp_path, dtype
):
    record = partitioned.build_partition_record()
    image = np.full(record.mask.shape, 5).astype(dtype)
    image[0, 0] = -1  # the loader's invalid-pixel marker
    write_partition_file(
        dataclasses.replace(record, scattering=image), tmp_path / "p.h5"
    )
    back = read_partition_file(tmp_path / "p.h5")
    assert back.scattering.dtype == np.float32 and back.scattering[0, 0] == -1


def test_a_stored_scattering_of_another_shape_is_refused(partitioned, tmp_path):
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        f["/qmap"].create_dataset("scattering", data=np.ones((2, 2), np.float32))
    with pytest.raises(PartitionValidationError, match="scattering.*shape"):
        read_partition_file(path, length_unit="m")


def test_a_list_of_two_names_is_a_valid_axis_container(partitioned, tmp_path):
    record = partitioned.build_partition_record()
    write_partition_file(
        dataclasses.replace(record, map_names=list(record.map_names)),
        tmp_path / "p.h5",
    )
    assert read_partition_file(tmp_path / "p.h5").map_names == record.map_names


def _minimal_record(partitioned):
    """The record a caller must give: no optional extras, only required provenance."""
    record = partitioned.build_partition_record()
    required = {k: record.attrs[k] for k in ("partition_options", "geometry_source")}
    return dataclasses.replace(record, attrs=required)


def test_the_writer_sets_its_own_constants(partitioned, tmp_path):
    import xpcsviewer

    record = _minimal_record(partitioned)
    record = dataclasses.replace(
        record, attrs={**record.attrs, "mask_source": "somewhere else"}
    )  # writer-owned: always replaced
    write_partition_file(record, tmp_path / "p.h5")
    with h5py.File(tmp_path / "p.h5", "r") as f:
        attrs = f["/qmap"].attrs
        assert attrs["mask_source"] == "applied"
        assert attrs["version"] == xpcsviewer.__version__
        assert attrs["layout_version"] == 1
        assert attrs["xpcsviewer_artifact"] == "partition"
        assert {"content_sha256", "partition_options", "geometry_source"} <= set(attrs)
        assert {"stype", "swing_angle_horizontal", "swing_angle_vertical"} <= set(attrs)


@pytest.mark.parametrize("missing", ["partition_options", "geometry_source"])
def test_the_writer_refuses_missing_provenance_attrs(partitioned, tmp_path, missing):
    record = _minimal_record(partitioned)
    attrs = {k: v for k, v in record.attrs.items() if k != missing}
    with pytest.raises(PartitionValidationError, match=missing):
        write_partition_file(
            dataclasses.replace(record, attrs=attrs), tmp_path / "p.h5"
        )
    assert not list(tmp_path.iterdir())


def test_the_writer_refuses_a_record_with_no_attrs(partitioned, tmp_path):
    record = dataclasses.replace(partitioned.build_partition_record(), attrs={})
    with pytest.raises(PartitionValidationError, match="partition_options"):
        write_partition_file(record, tmp_path / "p.h5")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "missing", ["stype", "swing_angle_horizontal", "swing_angle_vertical"]
)
def test_the_writer_refuses_missing_geometry_attrs(partitioned, tmp_path, missing):
    record = partitioned.build_partition_record()
    geometry = {k: v for k, v in record.geometry.items() if k != missing}
    with pytest.raises(PartitionValidationError, match=missing):
        write_partition_file(
            dataclasses.replace(record, geometry=geometry), tmp_path / "p.h5"
        )
    assert not list(tmp_path.iterdir())


def test_unreadable_options_are_still_read(partitioned, tmp_path):
    path = tmp_path / "p.h5"
    partitioned.save_partition(str(path))
    with h5py.File(path, "r+") as f:
        f["/qmap"].attrs["partition_options"] = "{not json"
    assert read_partition_file(path).attrs["partition_options"] == "{not json"


BAD_FRAMES = [
    {"begin": -5, "end": 40, "total": 1},
    {"begin": 3, "end": 3, "total": 5},
    {"begin": 4, "end": 2, "total": 5},
    {"begin": 0, "end": 6, "total": 5},
    {"begin": 0.5, "end": 2, "total": 5},
    {"begin": True, "end": 2, "total": 5},
    {"begin": "0", "end": 2, "total": 5},
    {"begin": 0, "end": 2},
    {"begin": 0, "end": 2, "total": 5, "stride": 2},
    [0, 2, 5],
    7,
]


@pytest.mark.parametrize("frames", BAD_FRAMES, ids=repr)
def test_invalid_source_frames_are_refused_when_writing(partitioned, tmp_path, frames):
    record = partitioned.build_partition_record()
    record = dataclasses.replace(
        record, attrs={**record.attrs, "source_frames": json.dumps(frames)}
    )
    with pytest.raises(PartitionValidationError, match="source_frames"):
        write_partition_file(record, tmp_path / "p.h5")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("frames", BAD_FRAMES, ids=repr)
def test_invalid_source_frames_are_refused_when_reading(partitioned, tmp_path, frames):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        f["/qmap"].attrs["source_frames"] = json.dumps(frames)  # outside the digest
    with pytest.raises(PartitionValidationError, match="source_frames"):
        read_partition_file(tmp_path / "p.h5")


def test_source_frames_that_is_not_json_is_refused(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        f["/qmap"].attrs["source_frames"] = "{begin: 0"
    with pytest.raises(PartitionValidationError, match="source_frames"):
        read_partition_file(tmp_path / "p.h5")


def test_a_valid_range_is_written_and_read_unchanged(partitioned, tmp_path):
    text = json.dumps({"begin": 2, "end": 4, "total": 10})
    record = partitioned.build_partition_record()
    write_partition_file(
        dataclasses.replace(record, attrs={**record.attrs, "source_frames": text}),
        tmp_path / "p.h5",
    )
    assert read_partition_file(tmp_path / "p.h5").attrs["source_frames"] == text


def test_versioned_read_refuses_a_relative_source_file(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        _replace_dataset(f["/qmap"], "source_file", "relative.h5")
    with pytest.raises(PartitionValidationError, match="source_file"):
        read_partition_file(tmp_path / "p.h5")


@pytest.mark.parametrize("spelling", ["/data/scan.h5", "C:\\data\\scan.h5", ""])
def test_versioned_read_accepts_either_platforms_absolute_path(
    partitioned, tmp_path, spelling
):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        _replace_dataset(f["/qmap"], "source_file", spelling)
    assert read_partition_file(tmp_path / "p.h5").source_file == spelling


def test_versionless_read_keeps_a_relative_source_file(partitioned, tmp_path):
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        _replace_dataset(f["/qmap"], "source_file", "relative.h5")
    assert read_partition_file(path, length_unit="m").source_file == "relative.h5"


def test_validation_failures_on_read_name_the_file(partitioned, tmp_path):
    path = tmp_path / "p.h5"
    partitioned.save_partition(str(path))
    with h5py.File(path, "r+") as f:
        del f["/qmap/static_roi_map"]
    with pytest.raises(PartitionValidationError, match="static_roi_map") as caught:
        read_partition_file(path)
    assert str(path) in str(caught.value)
    assert str(caught.value).count(str(path)) == 1


def test_a_truncated_file_names_the_file_and_keeps_its_type(partitioned, tmp_path):
    path = tmp_path / "p.h5"
    partitioned.save_partition(str(path))
    path.write_bytes(path.read_bytes()[:300])
    with pytest.raises(OSError) as caught:
        read_partition_file(path)
    assert str(path) in str(caught.value)
    assert not isinstance(caught.value, PartitionValidationError)


def test_a_missing_group_names_the_file_once(tmp_path):
    path = tmp_path / "other.h5"
    with h5py.File(path, "w") as f:
        f["x"] = 1
    with pytest.raises(PartitionValidationError) as caught:
        read_partition_file(path)
    assert str(caught.value).count(str(path)) == 1


def test_a_file_named_like_the_failure_is_still_named(
    partitioned, tmp_path, monkeypatch
):
    # "missing" is also in the text "dataset is missing": that is not the name.
    monkeypatch.chdir(tmp_path)
    partitioned.save_partition("missing")
    with h5py.File("missing", "r+") as f:
        del f["/qmap/static_roi_map"]
    with pytest.raises(PartitionValidationError, match="static_roi_map") as caught:
        read_partition_file("missing")
    assert str(caught.value).startswith("missing: ")


def test_the_geometry_source_keys_are_the_kernels():
    from xpcsviewer.simplemask import partition_file
    from xpcsviewer.simplemask.simplemask_kernel import GEOMETRY_KEYS

    assert set(GEOMETRY_KEYS) == set(partition_file._GEOMETRY_SOURCE_KEYS)


# ----------------------------------------------------------------------------
# Pinned layout and digest (fix wave 1)
# ----------------------------------------------------------------------------


GOOD_SOURCE = json.dumps(
    {k: "file" for k in ("bcx", "bcy", "det_dist", "pix_dim", "energy")}
)


def _independent_record(*, reflection: bool = False, scattering: bool = True):
    """A 3x4 detector with an uneven partition, built without the kernel."""
    from xpcsviewer.simplemask.partition_file import PartitionFile

    mask = np.array([[1, 1, 0, 1], [1, 1, 1, 0], [1, 0, 1, 1]], np.uint8)
    dynamic = np.array([[1, 1, 0, 2], [1, 3, 3, 0], [2, 0, 3, 3]], np.uint8)
    static = np.array([[1, 2, 0, 3], [1, 4, 5, 0], [3, 0, 6, 6]], np.uint8)
    geometry = {
        "beam_center_x": 1.25,
        "beam_center_y": -0.5,
        "pixel_size_m": 7.5e-05,
        "detector_distance_m": 4.0,
        "energy_kev": 8.0,
        "stype": "Reflection" if reflection else "Transmission",
        "swing_angle_horizontal": 0.0,
        "swing_angle_vertical": 0.5,
    }
    if reflection:
        geometry |= {"alpha_i_deg": 0.2, "specular_x": 2.5, "specular_y": 1.75}
    return PartitionFile(
        mask=mask,
        blemish=np.ones((3, 4), np.uint8),
        dynamic_roi_map=dynamic,
        static_roi_map=static,
        dynamic_num_pts=(2, 2),
        static_num_pts=(3, 2),
        dynamic_v_list=(np.array([0.1, 0.2]), np.array([-90.0, 90.0])),
        static_v_list=(np.array([0.05, 0.15, 0.25]), np.array([-45.0, 45.0])),
        dynamic_index_mapping=np.array([0, 1, 3]),
        static_index_mapping=np.arange(6),
        map_names=("qx", "qy") if reflection else ("q", "phi"),
        map_units=("nm⁻¹", "µm") if reflection else ("Å⁻¹", "deg"),
        geometry=geometry,
        source_file="/data/衰射/scan.h5",
        scattering=(np.arange(12, dtype=np.float32).reshape(3, 4) - 1)
        if scattering
        else None,
        attrs={"partition_options": "{}", "geometry_source": GOOD_SOURCE},
        length_unit_source="file",
    )


def _spec_digest(record) -> str:
    """The digest as the design spec's table spells it, with only struct and hashlib."""
    import hashlib
    import struct

    def u64(n):
        return struct.pack("<Q", n)

    def text(s):
        raw = s.encode("utf-8")
        return u64(len(raw)) + raw

    def array(a, code):
        a = np.ascontiguousarray(a, dtype=code)
        return u64(a.ndim) + b"".join(u64(d) for d in a.shape) + a.tobytes()

    out = b""

    def field(name, value):
        nonlocal out
        out += text(name) + value

    field("mask", array(record.mask, "<u1"))
    field("blemish", array(record.blemish, "<u1"))
    for name in ("dynamic_roi_map", "static_roi_map"):
        field(name, array(getattr(record, name), "<i8"))
    for name in ("dynamic_index_mapping", "static_index_mapping"):
        field(name, array(getattr(record, name), "<i8"))
    for name in ("dynamic_num_pts", "static_num_pts"):
        field(name, array(getattr(record, name), "<i8"))
    for prefix in ("dynamic", "static"):
        for i in (0, 1):
            field(
                f"{prefix}_v_list_dim{i}",
                array(getattr(record, f"{prefix}_v_list")[i], "<f8"),
            )
    for name in ("map_names", "map_units"):
        field(name, u64(2) + b"".join(text(s) for s in getattr(record, name)))
    body = b""
    for key in sorted(record.geometry):
        value = record.geometry[key]
        body += text(key) + (
            b"s" + text(value)
            if isinstance(value, str)
            else b"f" + struct.pack("<d", value)
        )
    field("geometry", u64(len(record.geometry)) + body)
    field(
        "scattering",
        b"\x00"
        if record.scattering is None
        else b"\x01" + array(record.scattering, "<f4"),
    )
    return hashlib.sha256(out).hexdigest()


# Computed once by _spec_digest and pinned: a change to field order, framing, widths
# or the scattering marker must break these, in the writer and the reader alike.
DIGEST_VECTORS = {
    (False, True): "17684ef0b5e6331160489915c2e943e371c2b50df90e49053ff42ed1c0d24b64",
    (True, False): "6521696b124c1e857957ac567bf0f6f80703bb23b6f3889e57cfc0a7c9e137c2",
    (False, False): "79fd0d3ede11e7819615b44674d8a071a934b6dde1abf9844eab52c527b26583",
    (True, True): "8f9efbc6c653587c2e0b6bbf6357fb0d6e5edbf7511724fd5ace9fe32cb7be92",
}


@pytest.mark.parametrize(("reflection", "scattering"), sorted(DIGEST_VECTORS))
def test_digest_matches_an_independently_encoded_vector(
    tmp_path, reflection, scattering
):
    record = _independent_record(reflection=reflection, scattering=scattering)
    expected = DIGEST_VECTORS[(reflection, scattering)]
    assert _spec_digest(record) == expected
    assert partition_digest(record) == expected
    write_partition_file(record, tmp_path / "p.h5")
    with h5py.File(tmp_path / "p.h5", "r") as f:
        assert f["/qmap"].attrs["content_sha256"] == expected
    assert partition_digest(read_partition_file(tmp_path / "p.h5")) == expected


def _dataset_layout(group):
    """name -> (numpy dtype string or "vlen-utf8", shape, sorted attribute names)."""
    layout = {}
    for name, dset in group.items():
        info = h5py.check_string_dtype(dset.dtype)
        kind = (
            "vlen-utf8"
            if info is not None and info.encoding == "utf-8"
            else dset.dtype.str
        )
        layout[name] = (kind, dset.shape, tuple(sorted(dset.attrs)))
    return layout


def test_on_disk_layout_is_pinned(tmp_path):
    import xpcsviewer

    record = _independent_record()
    write_partition_file(record, tmp_path / "p.h5")
    unit_attrs = ("unit",)
    bin_attrs = ("name", "size", "unit")
    with h5py.File(tmp_path / "p.h5", "r") as f:
        assert list(f) == ["qmap"]
        q = f["qmap"]
        assert _dataset_layout(q) == {
            "mask": ("|u1", (3, 4), ()),
            "blemish": ("|u1", (3, 4), ()),
            "dynamic_roi_map": ("|u1", (3, 4), ()),
            "static_roi_map": ("|u1", (3, 4), ()),
            "dynamic_num_pts": ("<i8", (2,), ()),
            "static_num_pts": ("<i8", (2,), ()),
            "dynamic_v_list_dim0": ("<f8", (2,), bin_attrs),
            "dynamic_v_list_dim1": ("<f8", (2,), bin_attrs),
            "static_v_list_dim0": ("<f8", (3,), bin_attrs),
            "static_v_list_dim1": ("<f8", (2,), bin_attrs),
            "dynamic_index_mapping": ("<i8", (3,), ()),
            "static_index_mapping": ("<i8", (6,), ()),
            "map_names": ("vlen-utf8", (2,), ()),
            "map_units": ("vlen-utf8", (2,), ()),
            "beam_center_x": ("<f8", (), unit_attrs),
            "beam_center_y": ("<f8", (), unit_attrs),
            "pixel_size": ("<f8", (), unit_attrs),
            "detector_distance": ("<f8", (), unit_attrs),
            "energy": ("<f8", (), unit_attrs),
            "source_file": ("vlen-utf8", (), ()),
            "scattering": ("<f4", (3, 4), ()),
        }
        for scalar, unit in (
            ("beam_center_x", "pixel"),
            ("beam_center_y", "pixel"),
            ("pixel_size", "m"),
            ("detector_distance", "m"),
            ("energy", "keV"),
        ):
            assert q[scalar].attrs["unit"] == unit
        for prefix, num_pts in (("dynamic", (2, 2)), ("static", (3, 2))):
            for i in (0, 1):
                attrs = q[f"{prefix}_v_list_dim{i}"].attrs
                assert attrs["name"] == record.map_names[i]
                assert attrs["unit"] == record.map_units[i]
                assert attrs["size"] == num_pts[i]
        assert list(q["map_names"].asstr()[()]) == ["q", "phi"]
        assert list(q["map_units"].asstr()[()]) == ["Å⁻¹", "deg"]
        assert q["source_file"].asstr()[()] == "/data/衰射/scan.h5"
        assert set(q.attrs) == {
            "content_sha256",
            "version",
            "xpcsviewer_artifact",
            "layout_version",
            "partition_options",
            "geometry_source",
            "mask_source",
            "stype",
            "swing_angle_horizontal",
            "swing_angle_vertical",
        }
        assert q.attrs["layout_version"] == 1
        assert q.attrs["xpcsviewer_artifact"] == "partition"
        assert q.attrs["mask_source"] == "applied"
        assert q.attrs["version"] == xpcsviewer.__version__
        assert q.attrs["stype"] == "Transmission"
        assert q.attrs["swing_angle_vertical"] == 0.5
        assert len(q.attrs["content_sha256"]) == 64


def test_scattering_is_omitted_and_note_written_only_when_present(tmp_path):
    record = dataclasses.replace(
        _independent_record(scattering=False), frame_note="averaged frame range unknown"
    )
    write_partition_file(record, tmp_path / "p.h5")
    with h5py.File(tmp_path / "p.h5", "r") as f:
        assert "scattering" not in f["qmap"]
        assert f["qmap"].attrs["source_frame_note"] == "averaged frame range unknown"
        assert "source_frames" not in f["qmap"].attrs


@pytest.mark.parametrize(
    ("labels", "dtype"),
    [(255, "|u1"), (256, "<u2"), (65535, "<u2"), (65536, "<u4")],
)
def test_label_map_width_thresholds(tmp_path, labels, dtype):
    from xpcsviewer.simplemask.partition_file import PartitionFile

    ids = np.arange(1, labels + 1)[None, :]
    record = PartitionFile(
        mask=np.ones((1, labels), np.uint8),
        blemish=np.ones((1, labels), np.uint8),
        dynamic_roi_map=ids,
        static_roi_map=ids,
        dynamic_num_pts=(labels, 1),
        static_num_pts=(labels, 1),
        dynamic_v_list=(np.linspace(0.1, 0.2, labels), np.array([0.0])),
        static_v_list=(np.linspace(0.1, 0.2, labels), np.array([0.0])),
        dynamic_index_mapping=np.arange(labels),
        static_index_mapping=np.arange(labels),
        map_names=("q", "phi"),
        map_units=("nm", "deg"),
        geometry=_independent_record().geometry,
        source_file="",
        scattering=None,
        attrs={"partition_options": "{}", "geometry_source": GOOD_SOURCE},
        length_unit_source="file",
    )
    write_partition_file(record, tmp_path / "p.h5")
    with h5py.File(tmp_path / "p.h5", "r") as f:
        assert f["qmap/dynamic_roi_map"].dtype.str == dtype
        assert f["qmap/static_roi_map"].dtype.str == dtype
    back = read_partition_file(tmp_path / "p.h5")
    np.testing.assert_array_equal(back.dynamic_roi_map, ids)


BAD_GEOMETRY_SOURCES = {
    "not_json": "not JSON",
    "assumed": json.dumps(
        {k: "assumed" for k in ("bcx", "bcy", "det_dist", "pix_dim", "energy")}
    ),
    "one_assumed": json.dumps(
        {
            "bcx": "file",
            "bcy": "file",
            "det_dist": "file",
            "pix_dim": "file",
            "energy": "assumed",
        }
    ),
    "missing_key": json.dumps({"bcx": "file", "bcy": "file"}),
    "extra_key": json.dumps(
        {k: "user" for k in ("bcx", "bcy", "det_dist", "pix_dim", "energy", "stype")}
    ),
    "not_an_object": json.dumps(["file"] * 5),
    "non_text_value": json.dumps(
        {k: 1 for k in ("bcx", "bcy", "det_dist", "pix_dim", "energy")}
    ),
    "empty": "{}",
}


@pytest.mark.parametrize("case", sorted(BAD_GEOMETRY_SOURCES))
def test_the_writer_refuses_an_invalid_geometry_source(partitioned, tmp_path, case):
    record = partitioned.build_partition_record()
    attrs = {**record.attrs, "geometry_source": BAD_GEOMETRY_SOURCES[case]}
    with pytest.raises(PartitionValidationError, match="geometry_source"):
        write_partition_file(
            dataclasses.replace(record, attrs=attrs), tmp_path / "p.h5"
        )
    assert not list(tmp_path.iterdir())


def test_every_provenance_spelling_the_kernel_produces_is_accepted(
    partitioned, tmp_path
):
    partitioned.update_parameters({"det_dist": 4000.0})  # user
    partitioned._geometry_source["bcx"] = "fit"
    partitioned.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    partitioned.save_partition(str(tmp_path / "p.h5"))
    assert (
        json.loads(read_partition_file(tmp_path / "p.h5").attrs["geometry_source"])[
            "bcx"
        ]
        == "fit"
    )


def test_an_old_files_odd_geometry_source_is_still_read(partitioned, tmp_path):
    path = write_versionless(partitioned, tmp_path, "m")
    with h5py.File(path, "r+") as f:
        f["/qmap"].attrs["geometry_source"] = "whatever"
    assert read_partition_file(path, length_unit="m").attrs["geometry_source"] == (
        "whatever"
    )


@pytest.mark.parametrize("name", ["version", "mask_source"])
def test_writer_owned_attrs_are_never_serialized_from_the_record(
    partitioned, tmp_path, name
):
    import xpcsviewer

    record = partitioned.build_partition_record()
    record = dataclasses.replace(record, attrs={**record.attrs, name: object()})
    write_partition_file(record, tmp_path / "p.h5")
    with h5py.File(tmp_path / "p.h5", "r") as f:
        want = xpcsviewer.__version__ if name == "version" else "applied"
        assert f["/qmap"].attrs[name] == want


def test_every_writer_owned_name_ignores_caller_attrs(partitioned, tmp_path):
    record = partitioned.build_partition_record()
    junk = {
        k: object()
        for k in (
            "version",
            "mask_source",
            "content_sha256",
            "layout_version",
            "xpcsviewer_artifact",
        )
    }
    write_partition_file(
        dataclasses.replace(record, attrs={**record.attrs, **junk}), tmp_path / "p.h5"
    )
    back = read_partition_file(tmp_path / "p.h5")
    assert back.attrs["layout_version"] == 1


def test_duplicate_frame_keys_are_refused_when_writing(partitioned, tmp_path):
    text = '{"begin":-5,"begin":0,"end":5,"total":5}'
    record = partitioned.build_partition_record()
    record = dataclasses.replace(record, attrs={**record.attrs, "source_frames": text})
    with pytest.raises(PartitionValidationError, match="source_frames.*duplicate"):
        write_partition_file(record, tmp_path / "p.h5")
    assert not list(tmp_path.iterdir())


def test_duplicate_frame_keys_are_refused_when_reading(partitioned, tmp_path):
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        f["/qmap"].attrs["source_frames"] = '{"begin":-5,"begin":0,"end":5,"total":5}'
    with pytest.raises(PartitionValidationError, match="source_frames.*duplicate"):
        read_partition_file(tmp_path / "p.h5")


def test_valid_frame_text_is_stored_unchanged(partitioned, tmp_path):
    text = '{ "begin" : 0,\n "end": 5, "total": 5 }'  # spacing is the caller's
    record = partitioned.build_partition_record()
    write_partition_file(
        dataclasses.replace(record, attrs={**record.attrs, "source_frames": text}),
        tmp_path / "p.h5",
    )
    assert read_partition_file(tmp_path / "p.h5").attrs["source_frames"] == text


def test_a_pathlike_source_file_is_never_replaced(kernel, tmp_path):
    raw = tmp_path / "raw.h5"
    raw.write_bytes(b"original")
    kernel.metadata["source_file"] = raw  # os.PathLike, as the record accepts
    kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    with pytest.raises(ExportCollisionError):
        kernel.save_partition(str(raw), replace=True)
    with pytest.raises(ExportCollisionError):
        kernel.save_mask(str(raw))
    assert raw.read_bytes() == b"original"
    assert kernel.build_partition_record().source_file == str(raw)


def test_a_duplicate_geometry_source_member_is_refused(partitioned, tmp_path):
    members = ",".join(f'"{k}":"file"' for k in ("bcx", "bcy", "det_dist", "pix_dim"))
    text = f'{{"energy":"assumed",{members},"energy":"file"}}'
    record = partitioned.build_partition_record()
    record = dataclasses.replace(
        record, attrs={**record.attrs, "geometry_source": text}
    )
    with pytest.raises(PartitionValidationError, match="geometry_source.*duplicate"):
        write_partition_file(record, tmp_path / "p.h5")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", ["[]", "{}", "1", "null", '["file"]'])
def test_a_container_geometry_source_value_is_a_validation_error(
    partitioned, tmp_path, value
):
    members = ",".join(f'"{k}":"file"' for k in ("bcx", "bcy", "det_dist", "pix_dim"))
    record = partitioned.build_partition_record()
    attrs = {**record.attrs, "geometry_source": f'{{{members},"energy":{value}}}'}
    with pytest.raises(PartitionValidationError, match="geometry_source"):
        write_partition_file(
            dataclasses.replace(record, attrs=attrs), tmp_path / "p.h5"
        )
    assert not list(tmp_path.iterdir())


def _kernel_with_source(source):
    from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

    kernel = SimpleMaskKernel()
    kernel.read_data(np.full((8, 8), 10.0), dict(FULL, source_file=source))
    kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    return kernel


@pytest.mark.skipif(os.name == "nt", reason="'..' after a symlink is POSIX traversal")
def test_a_relative_source_behind_a_symlink_keeps_dotdot_for_the_filesystem(
    tmp_path, monkeypatch
):
    (tmp_path / "rel-a").mkdir()
    (tmp_path / "rel-live" / "sub").mkdir(parents=True)
    symlink_or_skip(tmp_path / "rel-a" / "sub-link", "../rel-live/sub")
    raw = tmp_path / "rel-live" / "raw.h5"
    raw.write_bytes(b"original")
    monkeypatch.chdir(tmp_path)
    source = "rel-a/sub-link/../raw.h5"  # the file is rel-live/raw.h5, not rel-a/raw.h5
    kernel = _kernel_with_source(source)
    with pytest.raises(ExportCollisionError):
        kernel.save_partition(str(raw), replace=True)
    assert raw.read_bytes() == b"original"
    expected = os.path.join(os.getcwd(), source)
    assert kernel.build_partition_record().source_file == expected
    assert kernel.metadata["source_file"] == expected


def test_a_relative_source_is_bound_when_the_image_is_installed(tmp_path, monkeypatch):
    before, after = tmp_path / "before", tmp_path / "after"
    before.mkdir()
    after.mkdir()
    raw = before / "relative.h5"
    raw.write_bytes(b"original")
    monkeypatch.chdir(before)
    kernel = _kernel_with_source("relative.h5")
    monkeypatch.chdir(after)  # the working directory moves before saving
    with pytest.raises(ExportCollisionError):
        kernel.save_partition(str(raw), replace=True)
    assert raw.read_bytes() == b"original"
    assert kernel.build_partition_record().source_file == str(raw)


def test_a_retargeted_source_symlink_still_protects_the_original(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    real, other, alias = (
        tmp_path / "real.h5",
        tmp_path / "other.h5",
        tmp_path / "alias.h5",
    )
    real.write_bytes(b"original")
    other.write_bytes(b"other")
    symlink_or_skip(alias, real)
    kernel = _kernel_with_source(str(alias))
    alias.unlink()
    alias.symlink_to(other)  # the editor's source is retargeted after the install
    with pytest.raises(ExportCollisionError):
        kernel.save_partition(str(real), replace=True)
    with pytest.raises(ExportCollisionError):
        kernel.save_mask(str(real))
    assert real.read_bytes() == b"original"
    assert kernel.build_partition_record().source_file == str(alias)


@pytest.mark.parametrize(
    ("text", "rooted"),
    [
        ("C:\\raw.h5", True),
        ("c:/raw.h5", True),
        ("\\\\host\\share\\raw.h5", True),
        ("D:raw.h5", False),
        ("\\raw.h5", False),
        ("/raw.h5", False),
        ("raw.h5", False),
    ],
)
def test_only_a_fully_rooted_windows_source_is_kept_as_given(text, rooted):
    import ntpath

    from xpcsviewer.simplemask.simplemask_kernel import _is_rooted

    assert _is_rooted(text, ntpath) is rooted


def test_a_renamed_source_file_is_still_protected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "original.h5").write_bytes(b"source")
    kernel = _kernel_with_source(str(tmp_path / "original.h5"))
    (tmp_path / "original.h5").rename(tmp_path / "renamed.h5")
    with pytest.raises(ExportCollisionError):
        kernel.save_partition(str(tmp_path / "renamed.h5"), replace=True)
    with pytest.raises(ExportCollisionError):
        kernel.save_mask(str(tmp_path / "renamed.h5"))
    assert (tmp_path / "renamed.h5").read_bytes() == b"source"


def test_a_new_install_forgets_the_previous_sources_identity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "old.h5").write_bytes(b"source")
    kernel = _kernel_with_source(str(tmp_path / "old.h5"))
    kernel.read_data(np.full((8, 8), 10.0), dict(FULL))  # no source this time
    kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    kernel.save_partition(str(tmp_path / "old.h5"), replace=True)  # free to replace
    kernel.clear_data()
    assert kernel.source_identities() == ()


@pytest.mark.parametrize(
    "spelling", ["C:\\data\\scan.h5", "C:/data/scan.h5", "\\\\server\\share\\scan.h5"]
)
def test_the_writer_accepts_drive_and_unc_sources(partitioned, tmp_path, spelling):
    record = dataclasses.replace(
        partitioned.build_partition_record(), source_file=spelling
    )
    write_partition_file(record, tmp_path / "p.h5")
    assert read_partition_file(tmp_path / "p.h5").source_file == spelling


@pytest.mark.parametrize("spelling", ["\\raw.h5", "D:raw.h5", "raw.h5", "\\\\server"])
def test_the_writer_and_the_versioned_reader_refuse_unrooted_sources(
    partitioned, tmp_path, spelling
):
    record = dataclasses.replace(
        partitioned.build_partition_record(), source_file=spelling
    )
    with pytest.raises(PartitionValidationError, match="source_file"):
        write_partition_file(record, tmp_path / "w.h5")
    partitioned.save_partition(str(tmp_path / "p.h5"))
    with h5py.File(tmp_path / "p.h5", "r+") as f:
        _replace_dataset(f["/qmap"], "source_file", spelling)
    with pytest.raises(PartitionValidationError, match="source_file"):
        read_partition_file(tmp_path / "p.h5")


# ------------------------------------------- layout version 2: reflection geometry

REFLECTION_KEYS = ("alpha_i_deg", "specular_x", "specular_y")


def _reflection_metadata():
    return {
        "stype": "Reflection",
        "bcx": 100.0,
        "bcy": 100.0,
        "det_dist": 5000.0,
        "pix_dim": 0.075,
        "energy": 10.0,
        "alpha_i_deg": 0.2,
        "specular_x": 105.0,
        "specular_y": 50.0,
    }


def _reflection_kernel(**extra):
    k = SimpleMaskKernel()
    k.read_data(np.full((120, 140), 10.0), _reflection_metadata() | extra)
    k.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)  # 2/3 does not nest
    return k


@pytest.fixture
def reflection_kernel():  # own name: the 8x8 `kernel` has no reflection geometry
    return _reflection_kernel()


@pytest.fixture
def reflection_file(reflection_kernel, tmp_path):
    path = tmp_path / "r.h5"
    write_partition_file(reflection_kernel.build_partition_record(), path)
    return path


def _with_geometry(record, **changes):
    return dataclasses.replace(record, geometry={**record.geometry, **changes})


def test_reflection_round_trip(reflection_kernel, tmp_path):
    rec = reflection_kernel.build_partition_record()
    write_partition_file(rec, tmp_path / "r.h5")
    back = read_partition_file(tmp_path / "r.h5")
    assert back.attrs["layout_version"] == 2 and back.geometry["stype"] == "Reflection"
    assert back.geometry["alpha_i_deg"] == 0.2
    assert (back.geometry["specular_x"], back.geometry["specular_y"]) == (105.0, 50.0)
    assert partition_digest(back) == partition_digest(rec)
    with h5py.File(tmp_path / "r.h5", "r") as f:
        for key, unit in zip(REFLECTION_KEYS, ("deg", "pixel", "pixel"), strict=True):
            assert f["/qmap"][key].dtype == np.float64
            assert f["/qmap"][key].attrs["unit"] == unit


def test_reflection_keys_are_kernel_metadata_names_and_centre_is_stored(
    reflection_kernel,
):
    rec = reflection_kernel.build_partition_record()
    for key in REFLECTION_KEYS:  # combine-report registers by the same name
        assert rec.geometry[key] == reflection_kernel.metadata[key]
    assert (
        rec.geometry["beam_center_x"],
        rec.geometry["beam_center_y"],
    ) == reflection_kernel.get_center()


def test_reflection_record_writes_no_swing_even_when_the_metadata_has_one():
    k = _reflection_kernel(swing_angle_horizontal=1.5, swing_angle_vertical=-0.5)
    geometry = k.build_partition_record().geometry
    assert geometry["swing_angle_horizontal"] == 0.0
    assert geometry["swing_angle_vertical"] == 0.0
    assert (geometry["beam_center_x"], geometry["beam_center_y"]) == (100.0, 100.0)


def test_transmission_still_writes_v1(partitioned, tmp_path):
    write_partition_file(partitioned.build_partition_record(), tmp_path / "t.h5")
    back = read_partition_file(tmp_path / "t.h5")
    assert back.attrs["layout_version"] == 1
    assert not set(REFLECTION_KEYS) & set(back.geometry)


def test_v1_reflection_refused(reflection_file):
    with h5py.File(reflection_file, "r+") as f:
        f["/qmap"].attrs["layout_version"] = 1  # but stores stype Reflection
    with pytest.raises(PartitionValidationError, match="layout_version"):
        read_partition_file(reflection_file)


def test_v1_reflection_without_the_keys_is_refused_by_its_version(reflection_file):
    with h5py.File(reflection_file, "r+") as f:
        f["/qmap"].attrs["layout_version"] = 1
        for key in REFLECTION_KEYS:
            f["/qmap"].pop(key, None)
    with pytest.raises(PartitionValidationError, match="layout_version"):
        read_partition_file(reflection_file)


@pytest.mark.parametrize("key", REFLECTION_KEYS)
def test_v2_reflection_missing_key_refused(reflection_file, key):
    with h5py.File(reflection_file, "r+") as f:
        del f["/qmap"][key]
    with pytest.raises(PartitionValidationError, match=key):
        read_partition_file(reflection_file)


@pytest.mark.parametrize("key", REFLECTION_KEYS)
def test_writer_refuses_reflection_record_without_the_key(
    reflection_kernel, tmp_path, key
):
    rec = reflection_kernel.build_partition_record()
    bare = dataclasses.replace(
        rec, geometry={k: v for k, v in rec.geometry.items() if k != key}
    )
    with pytest.raises(PartitionValidationError, match=rf"{key}.*Reflection"):
        write_partition_file(bare, tmp_path / "r.h5")
    assert not (tmp_path / "r.h5").exists()


@pytest.mark.parametrize("key", REFLECTION_KEYS)
def test_writer_refuses_a_transmission_record_with_a_reflection_key(
    partitioned, tmp_path, key
):
    rec = _with_geometry(partitioned.build_partition_record(), **{key: 0.2})
    with pytest.raises(PartitionValidationError, match=rf"{key}.*Reflection"):
        write_partition_file(rec, tmp_path / "t.h5")
    assert not (tmp_path / "t.h5").exists()


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("key", REFLECTION_KEYS)
def test_reader_refuses_a_transmission_file_with_a_reflection_key(
    partitioned, tmp_path, key, version
):
    write_partition_file(partitioned.build_partition_record(), tmp_path / "t.h5")
    with h5py.File(tmp_path / "t.h5", "r+") as f:
        f["/qmap"].attrs["layout_version"] = version
        f["/qmap"][key] = 0.2
    with pytest.raises(PartitionValidationError, match=rf"{key}.*Reflection"):
        read_partition_file(tmp_path / "t.h5")


def test_v2_transmission_without_reflection_keys_is_accepted(partitioned, tmp_path):
    write_partition_file(partitioned.build_partition_record(), tmp_path / "t.h5")
    with h5py.File(tmp_path / "t.h5", "r+") as f:
        f["/qmap"].attrs["layout_version"] = 2
    assert read_partition_file(tmp_path / "t.h5").geometry["stype"] == "Transmission"


BAD_REFLECTION_VALUES = [
    ("alpha_i_deg", np.nan),
    ("alpha_i_deg", np.inf),
    ("alpha_i_deg", 0.0),
    ("alpha_i_deg", 90.0),
    ("alpha_i_deg", -0.2),
    ("specular_x", np.nan),
    ("specular_x", -np.inf),
    ("specular_y", np.nan),
    ("specular_y", np.inf),
]


@pytest.mark.parametrize(("key", "value"), BAD_REFLECTION_VALUES)
def test_writer_refuses_a_bad_reflection_value(reflection_kernel, tmp_path, key, value):
    rec = _with_geometry(reflection_kernel.build_partition_record(), **{key: value})
    with pytest.raises(PartitionValidationError, match=rf"{key}: must"):
        write_partition_file(rec, tmp_path / "r.h5")
    assert not (tmp_path / "r.h5").exists()


@pytest.mark.parametrize(("key", "value"), BAD_REFLECTION_VALUES)
def test_reader_refuses_a_bad_reflection_value(reflection_file, key, value):
    with h5py.File(reflection_file, "r+") as f:
        f["/qmap"][key][()] = value
    with pytest.raises(PartitionValidationError, match=rf"{key}: must"):
        read_partition_file(reflection_file)


@pytest.mark.parametrize("key", REFLECTION_KEYS)
@pytest.mark.parametrize("unit", ["rad", None])
def test_versioned_reflection_units_are_strict(reflection_file, key, unit):
    with h5py.File(reflection_file, "r+") as f:
        attrs = f["/qmap"][key].attrs
        if unit is None:
            del attrs["unit"]
        else:
            attrs["unit"] = unit
    with pytest.raises(PartitionValidationError, match=rf"{key}.*unit"):
        read_partition_file(reflection_file)


def test_a_missing_reflection_dataset_is_named_before_a_bad_unit(reflection_file):
    with h5py.File(reflection_file, "r+") as f:
        del f["/qmap"]["specular_x"]
        f["/qmap"]["alpha_i_deg"].attrs["unit"] = "rad"
    with pytest.raises(PartitionValidationError, match="specular_x"):
        read_partition_file(reflection_file)


def _make_versionless(q):
    del q.attrs["layout_version"], q.attrs["content_sha256"]


@pytest.mark.parametrize("key", REFLECTION_KEYS)
def test_versionless_reflection_refuses_a_different_unit(reflection_file, key):
    with h5py.File(reflection_file, "r+") as f:
        _make_versionless(f["/qmap"])
        f["/qmap"][key].attrs["unit"] = "rad"  # combine would relabel the number
    with pytest.raises(PartitionValidationError, match=rf"{key}.*unit"):
        read_partition_file(reflection_file)


def test_versionless_reflection_without_units_is_read(reflection_file):
    with h5py.File(reflection_file, "r+") as f:
        _make_versionless(f["/qmap"])
        for key in REFLECTION_KEYS:
            del f["/qmap"][key].attrs["unit"]
    back = read_partition_file(reflection_file)
    assert back.geometry["alpha_i_deg"] == 0.2


@pytest.mark.parametrize("key", REFLECTION_KEYS)
def test_digest_changes_with_each_reflection_key(reflection_kernel, key):
    rec = reflection_kernel.build_partition_record()
    moved = _with_geometry(rec, **{key: rec.geometry[key] + 1.0})
    assert partition_digest(moved) != partition_digest(rec)


def test_reflection_partition_in_a_result_file_is_not_restored(
    reflection_kernel, tmp_path
):
    result_path, _ = embed_partition_as_result(reflection_kernel, tmp_path)
    reader = XPCSResultReader(result_path)
    assert reader.partition_status == "invalid"
    assert "stype" in reader.partition_problem
    assert reader.get_scattering().shape == (120, 140)  # the image still opens


def test_dangling_reflection_link_in_a_result_file(reflection_kernel, tmp_path):
    result_path, _ = embed_partition_as_result(reflection_kernel, tmp_path)
    with h5py.File(result_path, "r+") as f:
        del f["/xpcs/qmap/alpha_i_deg"]
        f["/xpcs/qmap/alpha_i_deg"] = h5py.SoftLink("/nowhere")
    reader = XPCSResultReader(result_path)
    assert reader.partition_status == "invalid"
    # the reader's own link walk, which also checks that values are really stored
    assert "/xpcs/qmap/alpha_i_deg) in" in reader.partition_problem
    assert "dangling link" in reader.partition_problem
    assert reader.get_scattering().shape == (120, 140)
