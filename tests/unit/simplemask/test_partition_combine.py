import dataclasses
import itertools
import json
import os
import sys
from pathlib import Path

import h5py
import matplotlib.text
import numpy as np
import pytest

import xpcsviewer.simplemask.partition_file as partition_file
from tests.unit.simplemask.conftest import FULL
from xpcsviewer.fileIO.g2_regroup import read_g2_regroup
from xpcsviewer.simplemask.partition_combine import (
    _geometry_difference,
    combine_partition_files,
    combine_partition_records,
)
from xpcsviewer.simplemask.partition_file import (
    PartitionValidationError,
    partition_digest,
    read_partition_file,
    read_partition_with_inputs,
    validate_partition,
)
from xpcsviewer.simplemask.reader.io_utils import file_ids
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel
from xpcsviewer.utils.export_guard import ExportCollisionError

from .partition_helpers import (
    dim1_centres,
    make_labeled_record,
    make_record,
    make_versionless,
    with_image,
)

# source names given to combine_partition_records
SRC = ["a.h5", "b.h5"]


REFLECTION = {"alpha_i_deg": 0.2, "specular_x": 105.0, "specular_y": 50.0}


def pair(**second_geometry):
    """Two disjoint inputs; the second takes the geometry overrides."""
    return [
        make_record(cols=slice(0, 4), n0=2),
        make_record(cols=slice(4, 8), n0=3, **second_geometry),
    ]


def refused(records, pattern):
    """The rule must raise PartitionValidationError; returns the message."""
    with pytest.raises(PartitionValidationError, match=pattern) as e:
        combine_partition_records(records, SRC)
    return str(e.value)


def with_options(rec, **options):
    """partition_options is a JSON attr; project 04 adds phi_offset, symmetry_fold,
    per_group."""
    base = json.loads(rec.attrs.get("partition_options", "{}"))
    return dataclasses.replace(
        rec, attrs=dict(rec.attrs, partition_options=json.dumps(base | options))
    )


def labelled(*cells, shape=(8, 8)):
    """cells: (row, col, label) triples -> uint8 label map."""
    m = np.zeros(shape, np.uint8)
    for r, c, v in cells:
        m[r, c] = v
    return m


def test_two_halves_combine_exactly(tmp_path, save):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    out = combine_partition_files([a, b], tmp_path / "c.h5")
    assert out.dynamic_num_pts == (5, 1)
    assert np.array_equal(
        out.dynamic_index_mapping,
        np.r_[
            read_partition_file(a).dynamic_index_mapping,
            read_partition_file(b).dynamic_index_mapping + 2,
        ],
    )
    validate_partition(read_partition_file(tmp_path / "c.h5"))


def test_index_mapping_with_two_dim1_bins(tmp_path, save):
    a = save(make_record(cols=slice(0, 4), n0=2, n1=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3, n1=2), "b.h5")
    out = combine_partition_files([a, b], tmp_path / "c.h5")
    ia, ib = (
        read_partition_file(p).dynamic_index_mapping.astype(np.int64) for p in (a, b)
    )
    assert out.dynamic_num_pts == (5, 2)
    # b's grid index 3 -> (1 + 2) * 2 + 1 = 7
    np.testing.assert_array_equal(
        out.dynamic_index_mapping, np.r_[ia, (ib // 2 + 2) * 2 + ib % 2]
    )
    # still indexes the [n0, n1] grid
    assert out.dynamic_index_mapping.max() < 5 * 2
    validate_partition(read_partition_file(tmp_path / "c.h5"))


def test_three_inputs_middle_has_unoccupied_bin(tmp_path, save):
    def one(name, row, labels, **kw):
        m = np.zeros((8, 8), np.uint8)
        m[row, : len(labels)] = labels
        return save(make_labeled_record(m, **kw), name)

    a = one("a.h5", 0, [1, 2])  # K=2, n0=2
    b = one("b.h5", 1, [1, 2], n0=3, index_mapping=np.array([0, 2]))  # bin 1 empty
    c = one("c.h5", 2, [1])  # K=1, n0=1
    out = combine_partition_files([a, b, c], tmp_path / "abc.h5")
    assert out.dynamic_num_pts == (6, 1)
    # offsets by K: 0, 2, 4
    assert out.dynamic_roi_map[0, 0] == 1
    assert out.dynamic_roi_map[1, 1] == 4
    assert out.dynamic_roi_map[2, 0] == 5
    # offsets by n0: 0, 2, 5
    np.testing.assert_array_equal(out.dynamic_index_mapping, [0, 1, 2, 4, 5])
    validate_partition(read_partition_file(tmp_path / "abc.h5"))


def test_labels_cross_the_uint8_boundary(tmp_path, save):
    am = np.zeros((20, 20), np.uint8)
    am.flat[:200] = np.arange(1, 201)
    bm = np.zeros((20, 20), np.uint8)
    bm.flat[200:400] = np.arange(1, 201)  # b label 56 + 200 = 256
    a, b = save(make_labeled_record(am), "a.h5"), save(make_labeled_record(bm), "b.h5")
    out = combine_partition_files([a, b], tmp_path / "c.h5")
    expected = np.where(
        am > 0, am.astype(np.int64), np.where(bm > 0, bm.astype(np.int64) + 200, 0)
    )
    np.testing.assert_array_equal(out.dynamic_roi_map, expected)
    assert out.dynamic_roi_map.dtype == np.uint16 and out.dynamic_roi_map.max() == 400
    back = read_partition_file(tmp_path / "c.h5")
    np.testing.assert_array_equal(back.static_roi_map, expected)
    np.testing.assert_array_equal(back.dynamic_index_mapping, np.arange(400))
    validate_partition(back)
    # digest is over values, not the reduced dtype
    assert back.attrs["content_sha256"] == partition_digest(back)


def test_small_combined_labels_stay_uint8(tmp_path, save):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    out = combine_partition_files([a, b], tmp_path / "c.h5")
    assert out.dynamic_roi_map.dtype == np.uint8


def test_full_mask_with_a_nonempty_second_input_is_refused(tmp_path, save):
    # every pixel valid
    full = save(
        make_labeled_record(np.arange(1, 65, dtype=np.uint8).reshape(8, 8)), "full.h5"
    )
    other = save(make_record(cols=slice(0, 4), n0=2), "other.h5")  # 32 valid pixels
    with pytest.raises(PartitionValidationError, match=r"32 pixels") as err:
        combine_partition_files([full, other], tmp_path / "c.h5")
    assert "full.h5" in str(err.value) and "other.h5" in str(err.value)
    assert not (tmp_path / "c.h5").exists()


def test_overlap_is_refused_with_count(tmp_path, save):
    a = save(
        make_labeled_record(labelled((0, 0, 1), (0, 1, 2), (0, 2, 3), (0, 3, 4))),
        "a.h5",
    )
    # the same four pixels
    b = save(
        make_labeled_record(labelled((0, 0, 1), (0, 1, 1), (0, 2, 1), (0, 3, 1))),
        "b.h5",
    )
    with pytest.raises(PartitionValidationError, match=r"4 pixels") as err:
        combine_partition_files([a, b], tmp_path / "c.h5")
    assert "a.h5" in str(err.value) and "b.h5" in str(err.value)
    assert not (tmp_path / "c.h5").exists()


def test_blemish_conflict_is_refused(tmp_path, save):
    a = make_labeled_record(labelled((0, 0, 1), (0, 1, 2)))
    b = make_labeled_record(labelled((1, 0, 1), (1, 1, 2)))
    bad = b.blemish.copy()
    bad[0, 0] = 0  # b's blemish marks pixel (0, 0), which a's mask keeps, as bad
    pa, pb = save(a, "a.h5"), save(dataclasses.replace(b, blemish=bad), "b.h5")
    with pytest.raises(PartitionValidationError, match=r"1 pixels") as err:
        combine_partition_files([pa, pb], tmp_path / "c.h5")
    assert all(w in str(err.value) for w in ("a.h5", "b.h5", "blemish"))
    assert not (tmp_path / "c.h5").exists()


@pytest.mark.parametrize(
    "field,value",
    [("energy_kev", 9.0), ("stype", "Reflection"), ("swing_angle_horizontal", 1.0)],
)
def test_geometry_mismatch_is_refused(field, value):
    first = pair()[0].geometry[field]
    # a Reflection record is only valid with its three keys
    extra = REFLECTION if value == "Reflection" else {}
    msg = refused(pair(**{field: value}, **extra), field)
    # names the field, both files, both values
    assert "a.h5" in msg and "b.h5" in msg
    assert str(first) in msg and str(value) in msg


def reflection_pair(**second_geometry):
    return [
        make_record(cols=slice(0, 4), n0=2, stype="Reflection", **REFLECTION),
        make_record(
            cols=slice(4, 8),
            n0=3,
            **{"stype": "Reflection", **REFLECTION, **second_geometry},
        ),
    ]


def test_two_reflection_partitions_combine_and_write_version_2(tmp_path, save):
    a, b = (save(r, f"{i}.h5") for i, r in enumerate(reflection_pair()))
    combine_partition_files([a, b], tmp_path / "c.h5")
    out = read_partition_file(tmp_path / "c.h5")
    assert out.attrs["layout_version"] == 2
    assert {k: out.geometry[k] for k in REFLECTION} == REFLECTION


def test_reflection_specular_mismatch_is_refused_by_name():
    msg = refused(reflection_pair(specular_x=106.0), "specular_x")
    assert "105.0" in msg and "106.0" in msg


def test_reflection_and_transmission_files_are_refused_by_stype(tmp_path, save):
    reflection, _ = reflection_pair()
    a = save(make_record(cols=slice(4, 8), n0=3), "a.h5")
    b = save(reflection, "b.h5")
    with pytest.raises(PartitionValidationError, match="stype"):
        combine_partition_files([a, b], tmp_path / "c.h5")


def test_geometry_key_in_one_input_only_is_a_mismatch():
    # the frozen validator rejects unknown geometry fields, so the key-set rule is
    # tested on the comparison helper with plain dicts
    base = dict(pair()[0].geometry)
    extra = base | {"incident_angle": 0.2}  # stand-in for a project 06 field
    for a, b in ((base, extra), (extra, base)):
        assert "incident_angle" in _geometry_difference(a, b)
    assert _geometry_difference(base, dict(base)) is None


@pytest.mark.parametrize("key,value", [("phi_offset", 10.0), ("symmetry_fold", 2)])
def test_different_phi_offset_or_fold_refused(key, value):
    a, b = pair()
    refused([a, with_options(b, **{key: value})], key)
    # an absent key reads as the default (0.0, 1), so a one-sided key differs too
    refused([with_options(a, **{key: value}), b], key)


def test_ellipse_or_per_group_input_refused():
    a, b = pair()
    ellipse = [dataclasses.replace(r, map_names=("eq", "ephi")) for r in (a, b)]
    assert "a.h5" in refused(ellipse, "ellipse")
    assert "b.h5" in refused([a, with_options(b, per_group=True)], "per-group")


def test_different_dim1_binning_is_refused():
    a = make_record(cols=slice(0, 4), n0=2, n1=2)
    other_count = make_record(cols=slice(4, 8), n0=3, n1=3)
    v0, v1 = make_record(cols=slice(4, 8), n0=3, n1=2).dynamic_v_list
    other_values = dataclasses.replace(
        make_record(cols=slice(4, 8), n0=3, n1=2), dynamic_v_list=(v0, v1 + 0.5)
    )
    for b in (other_count, other_values):
        msg = refused([a, b], r"dynamic dim-1")
        assert "a.h5" in msg and "b.h5" in msg


def test_different_shape_or_map_names_refused():
    a, b = pair()
    refused([a, make_record(cols=slice(4, 8), n0=3, shape=(16, 16))], "shape")
    refused([a, dataclasses.replace(b, map_names=("x", b.map_names[1]))], "map_names")
    refused([a, dataclasses.replace(b, map_units=("x", b.map_units[1]))], "map_units")


def test_single_input_is_refused(tmp_path, save):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    with pytest.raises(PartitionValidationError, match="at least two"):
        combine_partition_files([a], tmp_path / "c.h5")
    assert not (tmp_path / "c.h5").exists()


def test_blemish_is_and_mask_is_or(tmp_path, save):
    a = make_labeled_record(labelled((0, 0, 1), (0, 1, 2)))
    b = make_labeled_record(labelled((1, 0, 1), (1, 1, 2)))
    ba, bb = a.blemish.copy(), b.blemish.copy()
    ba[5, 5] = 0
    bb[6, 6] = 0  # bad pixels outside both masks
    pa = save(dataclasses.replace(a, blemish=ba), "a.h5")
    pb = save(dataclasses.replace(b, blemish=bb), "b.h5")
    out = combine_partition_files([pa, pb], tmp_path / "c.h5")
    np.testing.assert_array_equal(out.mask, a.mask | b.mask)
    np.testing.assert_array_equal(out.blemish, ba & bb)
    assert out.mask.sum() == 4 and out.blemish[5, 5] == 0 and out.blemish[6, 6] == 0


# a generator is spent by the reads: the guard must see a materialized copy
@pytest.mark.parametrize("as_iterable", [list, iter])
def test_output_aliasing_input_is_refused(tmp_path, save, as_iterable):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    link = tmp_path / "link.h5"
    link.symlink_to(a)
    before = a.read_bytes()
    with pytest.raises(ExportCollisionError):
        combine_partition_files(as_iterable([a, b]), link, replace=True)
    assert a.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.h5", "b.h5", "link.h5"]


def test_existing_output_needs_replace(tmp_path, save):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    out = tmp_path / "c.h5"
    out.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        combine_partition_files([a, b], out)
    assert out.read_bytes() == b"old" and not list(tmp_path.glob(".*.tmp"))
    combine_partition_files([a, b], out, replace=True)
    assert read_partition_file(out).dynamic_num_pts == (5, 1)


def test_publish_contract(tmp_path, save, monkeypatch):
    """No-clobber by default, no confirmed_identity (CLI --overwrite is a blanket
    instruction), inputs protected."""
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    # 01 Task 5 imports publish_file by name into partition_file
    calls, real = [], partition_file.publish_file

    def spy(destination, write, **kw):
        calls.append(kw)
        return real(destination, write, **kw)

    monkeypatch.setattr(partition_file, "publish_file", spy)
    combine_partition_files([a, b], tmp_path / "c.h5")
    combine_partition_files([a, b], tmp_path / "c.h5", replace=True)
    assert [c["replace"] for c in calls] == [False, True]
    assert all(c.get("confirmed_identity") is None for c in calls)
    assert all(sorted(c["input_paths"]) == sorted([str(a), str(b)]) for c in calls)


def test_generator_input_is_still_protected_at_staging(tmp_path, save, monkeypatch):
    """A generator for `inputs` is materialised once; an alias of an input made while
    the output is staged is refused."""
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    before = Path(a).read_bytes()
    out = tmp_path / "c.h5"
    real = partition_file.publish_file

    def spy(destination, write, **kw):
        def write_then_alias(tmp):
            write(tmp)
            os.link(a, destination)  # an alias of input a appears while c.h5 is staged

        return real(destination, write_then_alias, **kw)

    monkeypatch.setattr(partition_file, "publish_file", spy)
    with pytest.raises(ExportCollisionError):
        combine_partition_files((p for p in (a, b)), out)
    assert Path(a).read_bytes() == before and not list(tmp_path.glob(".*.tmp"))


def test_provenance_attrs(tmp_path, save):
    ra = make_record(cols=slice(0, 4), n0=2)
    ra = dataclasses.replace(
        ra,
        attrs=dict(ra.attrs, source_frames='{"begin": 0, "end": 10, "total": 10}'),
    )
    a = save(ra, "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    combine_partition_files([a, b], tmp_path / "c.h5")
    attrs = read_partition_file(tmp_path / "c.h5").attrs
    assert json.loads(attrs["partition_options"])["mode"] == "combined"
    entries = json.loads(attrs["combined_from"])
    assert [e["path"] for e in entries] == [str(a), str(b)]
    assert entries[0]["source_frames"] == ra.attrs["source_frames"]
    assert "source_frames" not in entries[1]
    assert "source_frames" not in attrs  # not inherited from an input
    # the writer requires one; every value is read from the inputs
    assert json.loads(attrs["geometry_source"]) == dict.fromkeys(
        ("bcx", "bcy", "det_dist", "pix_dim", "energy"), "file"
    )
    assert entries[0]["geometry_source"] == ra.attrs["geometry_source"]
    assert (
        entries[1]["geometry_source"] == read_partition_file(b).attrs["geometry_source"]
    )


def test_stored_frame_note_follows_the_kept_scattering(tmp_path, save):
    unknown = "averaged frame range unknown"
    a = save(with_image(make_record(cols=slice(0, 4), n0=2), unknown), "a.h5")
    b = save(with_image(make_record(cols=slice(4, 8), n0=3)), "b.h5")
    out = combine_partition_files([a, b], tmp_path / "c.h5")
    back = read_partition_file(tmp_path / "c.h5")  # through 01's writer and reader
    # input 0's scattering is kept, so is its note
    assert out.frame_note == back.frame_note == unknown
    entries = json.loads(back.attrs["combined_from"])
    assert entries[0]["source_frame_note"] == unknown
    assert "source_frame_note" not in entries[1]
    # scattering that differs between inputs is dropped, and the note with it; the
    # entry still records it
    c = save(
        dataclasses.replace(
            with_image(make_record(cols=slice(4, 8), n0=3)),
            scattering=np.full((8, 8), 20.0),
        ),
        "c2.h5",
    )
    combine_partition_files([a, c], tmp_path / "d.h5")
    dropped = read_partition_file(tmp_path / "d.h5")
    assert dropped.scattering is None and dropped.frame_note == ""
    first = json.loads(dropped.attrs["combined_from"])[0]
    assert first["source_frame_note"] == unknown


def test_no_stored_frame_note_stays_empty(tmp_path, save):
    a = save(with_image(make_record(cols=slice(0, 4), n0=2)), "a.h5")
    b = save(with_image(make_record(cols=slice(4, 8), n0=3)), "b.h5")
    combine_partition_files([a, b], tmp_path / "c.h5")
    back = read_partition_file(tmp_path / "c.h5")
    assert back.scattering is not None and back.frame_note == ""
    entries = json.loads(back.attrs["combined_from"])
    assert all("source_frame_note" not in e for e in entries)


# 01 forbids the pair on disk (D9); combine reads through 01's reader
def test_input_carrying_range_and_note_is_refused(tmp_path, save):
    ra = make_record(cols=slice(0, 4), n0=2)
    a = save(
        dataclasses.replace(
            ra,
            attrs=dict(ra.attrs, source_frames='{"begin": 0, "end": 10, "total": 10}'),
        ),
        "a.h5",
    )
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    with h5py.File(a, "r+") as f:
        f["/qmap"].attrs["source_frame_note"] = "averaged frame range unknown"
    with pytest.raises(
        PartitionValidationError, match="source_frames.*source_frame_note"
    ):
        combine_partition_files([a, b], tmp_path / "c.h5")
    assert not (tmp_path / "c.h5").exists()


def test_combined_digest_is_its_own(tmp_path, save):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    ra, rb = read_partition_file(a), read_partition_file(b)
    out = combine_partition_files([a, b], tmp_path / "c.h5")
    # versioned: the reader recomputes and checks the digest
    back = read_partition_file(tmp_path / "c.h5")
    assert (
        back.attrs["content_sha256"] == partition_digest(back) == partition_digest(out)
    )
    theirs = (ra.attrs["content_sha256"], rb.attrs["content_sha256"])
    assert back.attrs["content_sha256"] not in theirs
    entries = json.loads(back.attrs["combined_from"])
    assert [e["content_sha256"] for e in entries] == list(theirs)
    assert back.length_unit_source == "file"


def test_regroup_reads_combined_file(tmp_path, save, synthetic_g2_source):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    out = combine_partition_files([a, b], tmp_path / "c.h5")
    # `synthetic_g2_source`: partition-save Task 5 conftest fixture; same call as
    # 01's test_regroup_reads_saved_file
    got = read_g2_regroup(synthetic_g2_source, tmp_path / "c.h5")
    # one regrouped bin per occupied label
    assert got.dynamic_bin_ids.size == out.dynamic_index_mapping.size


def test_upstream_layout_input_needs_declared_unit(tmp_path, save):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    make_versionless(b)  # metres, no unit attrs, no layout_version, no digest
    with pytest.raises(PartitionValidationError, match="length_unit"):
        combine_partition_files([a, b], tmp_path / "c.h5")
    assert not (tmp_path / "c.h5").exists()
    combine_partition_files([a, b], tmp_path / "c.h5", length_unit="m")
    back = read_partition_file(tmp_path / "c.h5")
    entries = json.loads(back.attrs["combined_from"])
    assert [e["length_unit_source"] for e in entries] == [
        "file",
        "assumed by caller: m",
    ]
    # computed: the file has none
    assert entries[1]["content_sha256"] == partition_digest(
        read_partition_file(b, length_unit="m")
    )
    assert back.attrs["content_sha256"] == partition_digest(back)


# ----------------------------------------------------------------------------
# Step 3b: link targets, the reader's inventory, layout versions
# ----------------------------------------------------------------------------


def _linked(tmp_path, save, name="linked.h5", target="t.h5", **record_kw):
    """A file whose /qmap is an external link to /qmap of a saved partition."""
    t = save(make_record(cols=slice(0, 4), n0=2, **record_kw), target)
    path = tmp_path / name
    with h5py.File(path, "w") as f:
        f["/qmap"] = h5py.ExternalLink(t.name, "/qmap")
    return path, t


def test_plain_file_lists_only_itself(tmp_path, save):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    record, paths, ids, complete = read_partition_with_inputs(a)
    assert paths == (str(a),) and ids == file_ids([a]) and complete is True
    assert partition_digest(record) == partition_digest(read_partition_file(a))


def test_inventory_lists_external_link_targets(tmp_path, save):
    linked, target = _linked(tmp_path, save)
    record, paths, ids, complete = read_partition_with_inputs(linked)
    assert paths[0] == str(linked) and str(target) in paths and complete
    assert ids[0] == file_ids([linked])[0] and file_ids([target])[0] in ids
    assert partition_digest(record) == partition_digest(read_partition_file(target))


def test_inventory_lists_external_link_to_a_single_dataset(tmp_path, save):
    a = save(with_image(make_record(cols=slice(0, 4), n0=2)), "a.h5")
    image = tmp_path / "image.h5"
    with h5py.File(image, "w") as f:
        f["scattering"] = np.full((8, 8), 10.0, np.float32)
    with h5py.File(a, "r+") as f:
        del f["/qmap/scattering"]
        f["/qmap/scattering"] = h5py.ExternalLink(image.name, "/scattering")
    record, paths, _, complete = read_partition_with_inputs(a)
    assert str(image) in paths and complete and record.scattering is not None


def test_virtual_dataset_under_local_group_is_incomplete(tmp_path, save):
    a = save(with_image(make_record(cols=slice(0, 4), n0=2)), "a.h5")
    source = tmp_path / "vsource.h5"
    with h5py.File(source, "w") as f:
        f["img"] = np.full((8, 8), 10.0, np.float32)
    with h5py.File(a, "r+") as f:
        del f["/qmap/scattering"]
        layout = h5py.VirtualLayout(shape=(8, 8), dtype="f4")
        layout[...] = h5py.VirtualSource(source.name, "img", shape=(8, 8))
        f["/qmap"].create_virtual_dataset("scattering", layout)
    _, _, _, complete = read_partition_with_inputs(a)
    assert complete is False


def test_unused_dangling_extension_link_is_ignored(tmp_path, save):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    with h5py.File(a, "r+") as f:
        f["/qmap/extra"] = h5py.ExternalLink("nowhere.h5", "/x")
    assert read_partition_with_inputs(a)[3] is True
    out = combine_partition_files([a, b], tmp_path / "c.h5", replace=True)
    assert out.dynamic_num_pts == (5, 1)


def test_missing_qmap_or_dangling_dataset_names_the_file(tmp_path, save):
    bare = tmp_path / "bare.h5"
    with h5py.File(bare, "w") as f:
        f["other"] = 1
    with pytest.raises(PartitionValidationError, match="bare.h5"):
        read_partition_with_inputs(bare)
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    with h5py.File(a, "r+") as f:
        del f["/qmap/mask"]
        f["/qmap/mask"] = h5py.ExternalLink("nowhere.h5", "/mask")
    with pytest.raises(PartitionValidationError, match=r"a\.h5.*mask") as err:
        read_partition_with_inputs(a)
    assert not isinstance(err.value, KeyError)


def test_every_dataset_the_parser_reads_is_inventoried(tmp_path, save, monkeypatch):
    a = save(with_image(make_record(cols=slice(0, 4), n0=2)), "a.h5")
    asked = set()
    real = partition_file._get

    def spy(group, name):
        asked.add(name)
        return real(group, name)

    monkeypatch.setattr(partition_file, "_get", spy)
    read_partition_file(a)
    assert asked == set(partition_file._PARTITION_DATASETS)


def test_every_dataset_of_a_reflection_file_is_inventoried(tmp_path, save, monkeypatch):
    a = save(with_image(reflection_pair()[0]), "a.h5")
    asked = set()
    real = partition_file._get

    def spy(group, name):
        asked.add(name)
        return real(group, name)

    monkeypatch.setattr(partition_file, "_get", spy)
    read_partition_file(a)
    assert asked == set(partition_file._PARTITION_DATASETS) | set(REFLECTION)


def test_a_file_behind_a_reflection_dataset_is_listed(tmp_path, save):
    a = save(reflection_pair()[0], "a.h5")
    with h5py.File(a, "r") as src, h5py.File(tmp_path / "angle.h5", "w") as dst:
        src.copy("/qmap/alpha_i_deg", dst, name="alpha_i_deg")
    with h5py.File(a, "r+") as f:
        del f["/qmap/alpha_i_deg"]
        f["/qmap/alpha_i_deg"] = h5py.ExternalLink("angle.h5", "/alpha_i_deg")
    paths = read_partition_with_inputs(a).paths
    assert str(tmp_path / "angle.h5") in paths


def _after_parse(monkeypatch, action):
    """Run ``action()`` right after the parser returns, before the identity check."""
    real = partition_file.parse_partition_group

    def parse(*args, **kwargs):
        record = real(*args, **kwargs)
        action()
        return record

    monkeypatch.setattr(partition_file, "parse_partition_group", parse)


_RENAME_OPEN = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows refuses to rename or replace a file that is open (WinError 32), "
    "so an input cannot be swapped under the reader there",
)


@_RENAME_OPEN
def test_input_renamed_onto_output_right_after_open_is_refused(
    tmp_path, save, monkeypatch
):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    out = tmp_path / "c.h5"
    out.write_bytes(b"old")
    real, fired = h5py.File, []

    def opened_then_renamed(name, *args, **kwargs):
        handle = real(name, *args, **kwargs)
        if Path(name) == a and not fired:
            fired.append(1)
            os.replace(a, out)
        return handle

    monkeypatch.setattr(h5py, "File", opened_then_renamed)
    with pytest.raises(PartitionValidationError, match="a.h5"):
        combine_partition_files([a, b], out, replace=True)
    assert fired


@_RENAME_OPEN
def test_input_renamed_onto_output_after_the_read_is_refused(
    tmp_path, save, monkeypatch
):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    out = tmp_path / "c.h5"
    out.write_bytes(b"old")
    _after_parse(monkeypatch, lambda: os.path.exists(a) and os.replace(a, out))
    with pytest.raises(PartitionValidationError, match="a.h5"):
        combine_partition_files([a, b], out, replace=True)
    assert not list(tmp_path.glob(".*.tmp"))


@_RENAME_OPEN
def test_backing_file_renamed_onto_output_after_the_read_is_refused(
    tmp_path, save, monkeypatch
):
    linked, target = _linked(tmp_path, save)
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    out = tmp_path / "c.h5"
    out.write_bytes(b"old")
    _after_parse(
        monkeypatch, lambda: os.path.exists(target) and os.replace(target, out)
    )
    with pytest.raises(PartitionValidationError, match="linked.h5"):
        combine_partition_files([linked, b], out, replace=True)


@_RENAME_OPEN
def test_names_swapped_between_inventory_and_check_are_refused(
    tmp_path, save, monkeypatch
):
    linked, target = _linked(tmp_path, save)
    spare = tmp_path / "spare"

    def swap():
        os.rename(linked, spare)
        os.rename(target, linked)
        os.rename(spare, target)

    _after_parse(monkeypatch, swap)
    with pytest.raises(PartitionValidationError, match="linked.h5"):
        read_partition_with_inputs(linked)


def test_linked_backing_file_is_protected_from_the_output(tmp_path, save):
    linked, target = _linked(tmp_path, save)
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    before = target.read_bytes()
    with pytest.raises(ExportCollisionError):
        combine_partition_files([linked, b], target, replace=True)
    assert target.read_bytes() == before


def test_new_output_name_carries_the_target_identity(tmp_path, save, monkeypatch):
    linked, target = _linked(tmp_path, save)
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    calls, real = [], partition_file.publish_file

    def spy(destination, write, **kw):
        calls.append(kw)
        return real(destination, write, **kw)

    monkeypatch.setattr(partition_file, "publish_file", spy)
    combine_partition_files([linked, b], tmp_path / "new.h5")
    assert file_ids([target])[0] in calls[0]["input_identities"]
    assert str(target) in calls[0]["input_paths"]
    assert str(linked) in calls[0]["input_paths"]


def test_incomplete_input_list_forbids_replace(tmp_path, save):
    a = save(with_image(make_record(cols=slice(0, 4), n0=2)), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    source = tmp_path / "vsource.h5"
    with h5py.File(source, "w") as f:
        f["img"] = np.full((8, 8), 10.0, np.float32)
    with h5py.File(a, "r+") as f:
        del f["/qmap/scattering"]
        layout = h5py.VirtualLayout(shape=(8, 8), dtype="f4")
        layout[...] = h5py.VirtualSource(source.name, "img", shape=(8, 8))
        f["/qmap"].create_virtual_dataset("scattering", layout)
    out = tmp_path / "c.h5"
    out.write_bytes(b"old")
    with pytest.raises(PartitionValidationError, match="a.h5"):
        combine_partition_files([a, b], out, replace=True)
    assert out.read_bytes() == b"old"
    combine_partition_files([a, b], tmp_path / "fresh.h5")  # no replace: fine


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Win32 collapses 'alias/..' lexically before the file system sees it, so "
    "the spelling opens a.h5, not other/a.h5 as POSIX does through the link",
)
def test_each_spelling_is_read_as_given(tmp_path, save):
    (tmp_path / "other" / "sub").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(tmp_path / "other" / "sub")
    one = make_record(cols=slice(0, 4), n0=2)
    two = make_record(cols=slice(4, 8), n0=3)
    # alias/../a.h5 is other/a.h5; the lexically collapsed spelling is a.h5
    partition_file.write_partition_file(one, tmp_path / "other" / "a.h5")
    partition_file.write_partition_file(two, tmp_path / "a.h5")
    spelled = str(tmp_path / "alias" / ".." / "a.h5")
    record, paths, _, _ = read_partition_with_inputs(spelled)
    assert partition_digest(record) == partition_digest(one)
    assert paths[0] == spelled
    collapsed, paths, _, _ = read_partition_with_inputs(tmp_path / "a.h5")
    assert partition_digest(collapsed) == partition_digest(two)


def test_bytes_source_frames_round_trips(tmp_path, save):
    ra = make_record(cols=slice(0, 4), n0=2)
    text = '{"begin": 0, "end": 10, "total": 10}'
    a = save(dataclasses.replace(ra, attrs=dict(ra.attrs, source_frames=text)), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    with h5py.File(a, "r+") as f:  # a fixed-length string reads back as bytes
        f["/qmap"].attrs.create("source_frames", np.bytes_(text))
        assert isinstance(f["/qmap"].attrs["source_frames"], bytes)
    combine_partition_files([a, b], tmp_path / "c.h5")
    entries = json.loads(read_partition_file(tmp_path / "c.h5").attrs["combined_from"])
    assert entries[0]["source_frames"] == text


def test_array_valued_geometry_source_is_refused(tmp_path, save):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    with h5py.File(a, "r+") as f:
        f["/qmap"].attrs["geometry_source"] = np.array([1, 2, 3])
    with pytest.raises(
        PartitionValidationError, match="a.h5: attribute geometry_source"
    ):
        combine_partition_files([a, b], tmp_path / "c.h5")
    assert not (tmp_path / "c.h5").exists()


# ----------------------------------------------------------------------------
# Step 3c: compatibility inputs the reader lets through
# ----------------------------------------------------------------------------


def _without_geometry(rec, *names):
    return dataclasses.replace(
        rec, geometry={k: v for k, v in rec.geometry.items() if k not in names}
    )


def test_missing_stype_or_swing_is_refused_naming_file_and_field(tmp_path, save):
    a, b = pair()
    msg = refused(
        [_without_geometry(a, "stype"), _without_geometry(b, "stype")], "stype"
    )
    assert "a.h5" in msg and "missing" in msg
    msg = refused(
        [a, _without_geometry(b, "swing_angle_vertical")], "swing_angle_vertical"
    )
    assert "b.h5" in msg
    # through files: upstream files may lack them (versionless, so no digest)
    pa, pb = save(a, "a.h5"), save(b, "b.h5")
    for p in (pa, pb):
        make_versionless(p)
    with h5py.File(pb, "r+") as f:
        del f["/qmap"].attrs["stype"]
    with pytest.raises(PartitionValidationError, match="b.h5.*stype"):
        combine_partition_files([pa, pb], tmp_path / "c.h5", length_unit="m")
    assert not (tmp_path / "c.h5").exists()


def _kernel_strip(tmp_path, name, keep, **options):
    kernel = SimpleMaskKernel()
    kernel.read_data(np.full((8, 8), 10.0), dict(FULL))
    mask_file = tmp_path / f"{name}-mask.h5"
    with h5py.File(mask_file, "w") as f:
        f["qmap/mask"] = keep.astype(np.uint8)
    assert kernel.load_mask(str(mask_file), "/qmap/mask")
    kernel.compute_partition(dq_num=2, sq_num=2, dp_num=1, sp_num=1, **options)
    return kernel.build_partition_record()


def _halves():
    left = np.zeros((8, 8), np.uint8)
    left[:, :4] = 1
    return left, 1 - left


def test_kernel_bool_symmetry_fold_is_refused(tmp_path):
    left, right = _halves()
    bad = _kernel_strip(tmp_path, "l", left, mode="x-y", symmetry_fold=True)
    good = _kernel_strip(tmp_path, "r", right, mode="x-y")
    assert json.loads(bad.attrs["partition_options"])["symmetry_fold"] is True
    msg = refused([bad, good], "symmetry_fold")
    assert "a.h5" in msg


def test_null_options_combine_with_explicit_defaults(tmp_path, save):
    left, right = _halves()
    nulls = _kernel_strip(
        tmp_path, "l", left, mode="x-y", phi_offset=None, symmetry_fold=None
    )
    explicit = _kernel_strip(
        tmp_path, "r", right, mode="x-y", phi_offset=0.0, symmetry_fold=1
    )
    opts = json.loads(nulls.attrs["partition_options"])
    assert opts["phi_offset"] is None and opts["symmetry_fold"] is None
    np.testing.assert_array_equal(nulls.dynamic_v_list[1], explicit.dynamic_v_list[1])
    a, b = save(nulls, "a.h5"), save(explicit, "b.h5")
    out = combine_partition_files([a, b], tmp_path / "c.h5")
    back = json.loads(read_partition_file(tmp_path / "c.h5").attrs["partition_options"])
    assert back == {"mode": "combined", "phi_offset": 0.0, "symmetry_fold": 1}
    assert out.dynamic_num_pts == (4, 1)
    np.testing.assert_array_equal(out.mask, (left | right).astype(np.uint8))


def test_kernel_strips_with_equal_dim1_combine(tmp_path, save):
    left, right = _halves()
    a = _kernel_strip(tmp_path, "l", left, mode="x-y")
    b = _kernel_strip(tmp_path, "r", right, mode="x-y")
    np.testing.assert_array_equal(a.dynamic_v_list[1], b.dynamic_v_list[1])
    np.testing.assert_array_equal(a.static_v_list[1], b.static_v_list[1])
    out = combine_partition_files([save(a, "a.h5"), save(b, "b.h5")], tmp_path / "c.h5")
    validate_partition(read_partition_file(tmp_path / "c.h5"))
    assert out.dynamic_num_pts == (4, 1)


def test_kernel_q_phi_regions_with_different_phi_extrema_are_refused(tmp_path):
    rows, cols = np.mgrid[0:8, 0:8]
    radius = np.hypot(rows - 4.0, cols - 4.0)
    inner, outer = (radius >= 1) & (radius < 2.5), radius >= 2.5
    a = _kernel_strip(tmp_path, "i", inner, mode="q-phi")
    b = _kernel_strip(tmp_path, "o", outer, mode="q-phi")
    assert not np.allclose(a.dynamic_v_list[1], b.dynamic_v_list[1], rtol=1e-9, atol=0)
    assert "dynamic dim-1 bins differ" in refused([a, b], r"dynamic dim-1 bins differ")
    left, right = _halves()
    c = _kernel_strip(tmp_path, "l", left, mode="q-phi")
    d = _kernel_strip(tmp_path, "r", right, mode="q-phi")
    refused([c, d], r"dynamic dim-1 bins differ")


@pytest.mark.parametrize(
    "path,kept",
    [
        ("C:\\scan.h5", "C:\\scan.h5"),  # drive-rooted: kept on Linux too
        ("\\\\server\\share\\scan.h5", "\\\\server\\share\\scan.h5"),  # UNC
        ("scan.h5", ""),  # a relative legacy path is not carried over
        ("\\scan.h5", ""),  # a single leading backslash is not rooted
    ],
)
def test_source_file_rule(path, kept):
    records = [dataclasses.replace(r, source_file=path) for r in pair()]
    assert combine_partition_records(records, SRC).source_file == kept
    differing = [records[0], dataclasses.replace(records[1], source_file="/other.h5")]
    assert combine_partition_records(differing, SRC).source_file == ""


@pytest.mark.parametrize("count", [1, 3])
def test_records_and_sources_must_pair_up(count):
    with pytest.raises(ValueError):
        combine_partition_records(pair(), [f"{i}.h5" for i in range(count)])
    with pytest.raises(ValueError):
        combine_partition_records(pair()[:1], ["a.h5"])


def test_invalid_input_record_is_refused_naming_the_file():
    b = pair()[1]
    bad = dataclasses.replace(
        make_labeled_record(labelled((0, 0, 1)), n0=2),
        dynamic_index_mapping=np.array([2]),  # n0 * n1 = 2: index 2 is off the grid
    )
    msg = refused([bad, b], "dynamic_index_mapping")
    assert msg.startswith("a.h5")


@pytest.mark.parametrize("key", ["per_group", "symmetry_fold"])
def test_duplicate_option_key_is_refused_naming_the_file(key):
    a, b = pair()
    text = f'{{"{key}": true, "{key}": false}}'
    msg = refused(
        [a, dataclasses.replace(b, attrs=dict(b.attrs, partition_options=text))], key
    )
    assert "b.h5" in msg


def _with_options_text(rec, text):
    return dataclasses.replace(rec, attrs=dict(rec.attrs, partition_options=text))


@pytest.mark.parametrize(
    "text",
    [
        "[1, 2]",
        "null",
        "{",
        '{"per_group": "yes"}',
        '{"per_group": null}',
        '{"phi_offset": NaN}',
        '{"phi_offset": Infinity}',
        '{"phi_offset": true}',
        '{"phi_offset": "1"}',
        '{"symmetry_fold": 0}',
        '{"symmetry_fold": 1.5}',
        '{"symmetry_fold": true}',
        "[" * 2000 + "]" * 2000,
        '{"phi_offset": ' + "1" * 401 + "}",
    ],
)
def test_malformed_partition_options_are_refused(text):
    a, b = pair()
    msg = refused([a, _with_options_text(b, text)], "partition_options")
    assert "b.h5" in msg


def test_array_valued_partition_options_is_refused():
    a, b = pair()
    bad = dataclasses.replace(
        b, attrs=dict(b.attrs, partition_options=np.array([1, 2]))
    )
    assert "b.h5" in refused([a, bad], "partition_options")


def test_absent_options_read_as_defaults():
    a, b = pair()
    bare = dataclasses.replace(
        b, attrs={k: v for k, v in b.attrs.items() if k != "partition_options"}
    )
    out = combine_partition_records([a, bare], SRC)
    assert json.loads(out.attrs["partition_options"]) == {
        "mode": "combined",
        "phi_offset": 0.0,
        "symmetry_fold": 1,
    }
    entry = json.loads(out.attrs["combined_from"])[1]
    assert entry["partition_options"] == "{}"


def test_fixed_length_string_options_round_trip_and_bad_ones_leave_no_output(
    tmp_path, save
):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    defaults = '{"phi_offset": 0.0, "symmetry_fold": 1, "per_group": false}'
    with h5py.File(b, "r+") as f:
        f["/qmap"].attrs.create("partition_options", np.bytes_(defaults))
    combine_partition_files([a, b], tmp_path / "ok.h5")
    for text in ("[" * 2000 + "]" * 2000, '{"phi_offset": ' + "1" * 401 + "}"):
        with h5py.File(b, "r+") as f:
            f["/qmap"].attrs.create("partition_options", np.bytes_(text))
        with pytest.raises(PartitionValidationError, match="b.h5"):
            combine_partition_files([a, b], tmp_path / "bad.h5")
        assert not (tmp_path / "bad.h5").exists()
        assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("n1", [1, 2, 3])
def test_fixtures_share_centres_per_width_and_validate(n1):
    a = make_record(cols=slice(0, 4), n0=2, n1=n1)
    b = make_record(cols=slice(4, 8), n0=3, n1=n1)
    validate_partition(a)
    validate_partition(b)
    np.testing.assert_array_equal(a.dynamic_v_list[1], dim1_centres(n1))
    np.testing.assert_array_equal(b.dynamic_v_list[1], a.dynamic_v_list[1])
    assert a.blemish.all() and b.blemish.all()


def test_close_is_symmetric_across_orders():
    a, b = pair()
    # 1.0 apart, within 1e-9 * 1000000000.5: the verdict must not depend on the order
    low = dataclasses.replace(
        a, geometry=dict(a.geometry, detector_distance_m=999999999.5)
    )
    high = dataclasses.replace(
        b, geometry=dict(b.geometry, detector_distance_m=1000000000.5)
    )
    for first, second in ((low, high), (high, low)):
        assert _geometry_difference(first.geometry, second.geometry) is None
        out = combine_partition_records([first, second], SRC)
        assert (
            out.geometry["detector_distance_m"] == first.geometry["detector_distance_m"]
        )


def test_float16_centres_combine_with_float64_in_both_orders():
    a = make_record(cols=slice(0, 4), n0=2, n1=2)
    b = make_record(cols=slice(4, 8), n0=3, n1=2)
    narrow = np.array([10.0, 15.0], np.float16)
    wide = np.array([10.0 + 1e-10, 15.0], np.float64)
    a16 = dataclasses.replace(a, dynamic_v_list=(a.dynamic_v_list[0], narrow))
    b64 = dataclasses.replace(b, dynamic_v_list=(b.dynamic_v_list[0], wide))
    for records in ([a16, b64], [b64, a16]):
        out = combine_partition_records(records, SRC)
        assert out.dynamic_v_list[1].dtype == np.float64
        assert out.dynamic_num_pts == (5, 2)


def _three_strips():
    return [
        make_record(cols=slice(c0, c1), n0=1) for c0, c1 in ((0, 3), (3, 6), (6, 8))
    ]


def test_dim1_centres_are_compared_pairwise_not_against_the_first():
    strips = _three_strips()
    centres = (1.0, 1.0 + 0.75e-9, 1.0 - 0.75e-9)
    records = [
        dataclasses.replace(
            r,
            dynamic_v_list=(r.dynamic_v_list[0], np.array([c])),
            static_v_list=(r.static_v_list[0], np.array([c])),
        )
        for r, c in zip(strips, centres, strict=True)
    ]
    for order in itertools.permutations(records):
        with pytest.raises(PartitionValidationError, match="dim-1 bins differ"):
            combine_partition_records(list(order), ["a.h5", "b.h5", "c.h5"])


def test_geometry_numbers_are_compared_pairwise_not_against_the_first():
    energies = (1.0, 1.0 + 0.75e-9, 1.0 - 0.75e-9)
    records = [
        dataclasses.replace(r, geometry=dict(r.geometry, energy_kev=e))
        for r, e in zip(_three_strips(), energies, strict=True)
    ]
    for order in itertools.permutations(records):
        with pytest.raises(PartitionValidationError, match="energy_kev"):
            combine_partition_records(list(order), ["a.h5", "b.h5", "c.h5"])


def _legacy_scattering(save, tmp_path, value):
    """Two versionless inputs holding the same float64 scattering ``value``."""
    paths = []
    for name, cols, n0 in (("a.h5", slice(0, 4), 2), ("b.h5", slice(4, 8), 3)):
        path = save(with_image(make_record(cols=cols, n0=n0)), name)
        make_versionless(path)
        with h5py.File(path, "r+") as f:
            del f["/qmap/scattering"]
            f["/qmap/scattering"] = np.full((8, 8), value, np.float64)
        paths.append(path)
    return paths


@pytest.mark.parametrize("value", [1e-50, 1e40])
def test_scattering_that_does_not_fit_float32_is_refused(tmp_path, save, value):
    a, b = _legacy_scattering(save, tmp_path, value)
    with pytest.raises(
        PartitionValidationError, match="scattering does not fit float32"
    ):
        combine_partition_files([a, b], tmp_path / "c.h5", length_unit="m")
    assert not (tmp_path / "c.h5").exists()


def test_scattering_that_fits_float32_is_kept_as_float32(tmp_path, save):
    a, b = _legacy_scattering(save, tmp_path, 1e30)
    out = combine_partition_files([a, b], tmp_path / "c.h5", length_unit="m")
    assert out.scattering.dtype == np.float32
    np.testing.assert_array_equal(out.scattering, np.full((8, 8), np.float32(1e30)))
    back = read_partition_file(tmp_path / "c.h5")
    assert back.scattering.dtype == np.float32


def test_scattering_equality_is_nan_aware():
    a, b = pair()
    image = np.full((8, 8), 10.0)
    image[0, 0] = np.nan
    other = image.copy()
    other[1, 1] = np.nan
    a = dataclasses.replace(a, scattering=image, frame_note="note")
    same = dataclasses.replace(b, scattering=image.copy())
    kept = combine_partition_records([a, same], SRC)
    assert kept.scattering is not None and np.isnan(kept.scattering[0, 0])
    assert kept.frame_note == "note"
    moved = dataclasses.replace(b, scattering=other)
    dropped = combine_partition_records([a, moved], SRC)
    assert dropped.scattering is None and dropped.frame_note == ""


def test_asymmetric_prefixes_round_trip(tmp_path, save):
    def labels(cells):
        m = np.zeros((8, 8), np.uint8)
        for (r, c), v in cells.items():
            m[r, c] = v
        return m

    def build(dyn_cells, stat_cells, dyn_grid, stat_grid, dyn_map, stat_map, d0, s0):
        dyn, stat = labels(dyn_cells), labels(stat_cells)
        base = make_record(cols=slice(0, 4), n0=1)
        return dataclasses.replace(
            base,
            mask=(dyn > 0).astype(np.uint8),
            dynamic_roi_map=dyn,
            static_roi_map=stat,
            dynamic_num_pts=dyn_grid,
            static_num_pts=stat_grid,
            dynamic_v_list=(np.array(d0, np.float64), dim1_centres(dyn_grid[1])),
            static_v_list=(np.array(s0, np.float64), dim1_centres(stat_grid[1])),
            dynamic_index_mapping=np.array(dyn_map),
            static_index_mapping=np.array(stat_map),
        )

    a = build(
        {(0, 0): 1, (0, 1): 1, (0, 2): 2, (0, 3): 3},
        {(0, 0): 1, (0, 1): 2, (0, 2): 3, (0, 3): 4},
        (3, 2),
        (4, 3),
        [0, 2, 5],
        [1, 4, 7, 11],
        [0.5, 1.5, 2.5],
        [0.0, 1.0, 2.0, 3.0],
    )
    b = build(
        {(1, 0): 1, (1, 1): 2, (1, 2): 2, (1, 3): 3, (1, 4): 3},
        {(1, 0): 1, (1, 1): 2, (1, 2): 3, (1, 3): 4, (1, 4): 5},
        (2, 2),
        (3, 3),
        [0, 1, 3],
        [0, 2, 3, 6, 8],
        [10.0, 11.0],
        [20.0, 21.0, 22.0],
    )
    pa, pb = save(a, "a.h5"), save(b, "b.h5")
    combine_partition_files([pa, pb], tmp_path / "c.h5")
    back = read_partition_file(tmp_path / "c.h5")
    assert back.dynamic_num_pts == (5, 2) and back.static_num_pts == (7, 3)
    np.testing.assert_array_equal(back.dynamic_index_mapping, [0, 2, 5, 6, 7, 9])
    np.testing.assert_array_equal(
        back.static_index_mapping, [1, 4, 7, 11, 12, 14, 15, 18, 20]
    )
    np.testing.assert_array_equal(back.dynamic_roi_map[0, :4], [1, 1, 2, 3])
    np.testing.assert_array_equal(back.dynamic_roi_map[1, :5], [4, 5, 5, 6, 6])
    np.testing.assert_array_equal(back.static_roi_map[0, :4], [1, 2, 3, 4])
    np.testing.assert_array_equal(back.static_roi_map[1, :5], [5, 6, 7, 8, 9])
    np.testing.assert_array_equal(back.dynamic_v_list[0], [0.5, 1.5, 2.5, 10.0, 11.0])
    np.testing.assert_array_equal(back.dynamic_v_list[1], dim1_centres(2))
    np.testing.assert_array_equal(
        back.static_v_list[0], [0.0, 1.0, 2.0, 3.0, 20.0, 21.0, 22.0]
    )
    np.testing.assert_array_equal(back.static_v_list[1], dim1_centres(3))


def test_input_with_a_labelled_pixel_bad_in_its_own_blemish_is_refused():
    good = make_labeled_record(labelled((1, 0, 1), (1, 1, 2)))
    own = make_labeled_record(labelled((0, 0, 1), (0, 1, 2)))
    bad = own.blemish.copy()
    bad[0, 0] = 0  # a labelled, valid pixel that the input's own blemish rejects
    broken = dataclasses.replace(own, blemish=bad)
    for records, where in (([broken, good], "a.h5"), ([good, broken], "b.h5")):
        with pytest.raises(PartitionValidationError, match=r"1 pixels.*blemish") as err:
            combine_partition_records(records, SRC)
        assert f"valid in {where} are bad in the blemish of {where}" in str(err.value)


def _with_range(rec, text):
    return dataclasses.replace(rec, attrs=dict(rec.attrs, source_frames=text))


def test_source_frames_follow_the_kept_image(tmp_path, save):
    ten = '{"begin": 0, "end": 10, "total": 10}'
    five = '{"begin": 0, "end": 5, "total": 10}'
    first = with_image(make_record(cols=slice(0, 4), n0=2))
    second = with_image(make_record(cols=slice(4, 8), n0=3))
    other_image = dataclasses.replace(second, scattering=np.full((8, 8), 20.0))

    def combined(name, a, b):
        pa, pb = save(a, f"{name}-a.h5"), save(b, f"{name}-b.h5")
        combine_partition_files([pa, pb], tmp_path / f"{name}.h5")
        return read_partition_file(tmp_path / f"{name}.h5")

    same = combined("same", _with_range(first, ten), _with_range(second, ten))
    assert same.scattering is not None and same.attrs["source_frames"] == ten
    other = combined("image", _with_range(first, ten), _with_range(other_image, ten))
    assert other.scattering is None and "source_frames" not in other.attrs
    ranges = combined("range", _with_range(first, ten), _with_range(second, five))
    assert ranges.scattering is not None and "source_frames" not in ranges.attrs
    # the entries keep each input's own range either way
    entries = json.loads(ranges.attrs["combined_from"])
    assert [e["source_frames"] for e in entries] == [ten, five]


def test_layout_version_must_agree_where_both_state_one():
    a, b = pair()

    def versioned(rec, version):
        return dataclasses.replace(rec, attrs=dict(rec.attrs, layout_version=version))

    msg = refused([versioned(a, 1), versioned(b, 2)], "layout_version")
    assert "a.h5" in msg and "b.h5" in msg
    for records in ([versioned(a, 1), b], [a, versioned(b, 1)]):
        assert combine_partition_records(records, SRC).dynamic_num_pts == (5, 1)


# ----------------------------------------------------------------------------
# Review follow-ups: refusals that no earlier test guarded
# ----------------------------------------------------------------------------


def test_blemish_conflict_in_the_reverse_direction_is_refused(tmp_path, save):
    a = make_labeled_record(labelled((0, 0, 1), (0, 1, 2)))
    b = make_labeled_record(labelled((1, 0, 1), (1, 1, 2)))
    bad = a.blemish.copy()
    bad[1, 0] = 0  # a's blemish marks pixel (1, 0), which b's mask keeps, as bad
    pa, pb = save(dataclasses.replace(a, blemish=bad), "a.h5"), save(b, "b.h5")
    with pytest.raises(PartitionValidationError, match=r"1 pixels") as err:
        combine_partition_files([pa, pb], tmp_path / "c.h5")
    assert "1 pixels valid in b.h5 are bad in the blemish of a.h5" in str(err.value)
    assert not (tmp_path / "c.h5").exists()
    assert not list(tmp_path.glob(".*.tmp"))


def test_dangling_symlink_output_is_refused_without_replace(tmp_path, save):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    target = tmp_path / "elsewhere.h5"  # does not exist: the link dangles
    out = tmp_path / "c.h5"
    out.symlink_to(target)
    with pytest.raises(FileExistsError):
        combine_partition_files([a, b], out)
    assert not target.exists() and out.is_symlink()
    assert not list(tmp_path.glob(".*.tmp"))


def test_input_count_is_checked_before_any_input_is_opened(tmp_path):
    with pytest.raises(PartitionValidationError, match="at least two"):
        combine_partition_files([tmp_path / "missing.h5"], tmp_path / "c.h5")


def test_hard_link_aliases_swapped_during_the_read_are_refused(
    tmp_path, save, monkeypatch
):
    """Listed ids are [A, A, B, B] before and [A, B, A, B] after; no dedup may hide it."""
    src = save(make_record(cols=slice(0, 4), n0=2), "src.h5")
    record = read_partition_file(src)
    first, second = tmp_path / "first.h5", tmp_path / "second.h5"
    with h5py.File(first, "w") as f:
        f["mask"], f["blemish"] = record.mask, record.blemish
    with h5py.File(second, "w") as f:
        f["dynamic_roi_map"] = record.dynamic_roi_map
        f["static_roi_map"] = record.static_roi_map
    names = {}
    for key, source in (("a1", first), ("a2", first), ("b1", second), ("b2", second)):
        names[key] = tmp_path / f"{key}.h5"
        os.link(source, names[key])
    first.unlink()
    second.unlink()
    outer = save(make_record(cols=slice(0, 4), n0=2), "outer.h5")
    with h5py.File(outer, "r+") as f:
        for dataset, key in (
            ("mask", "a1"),
            ("blemish", "a2"),
            ("dynamic_roi_map", "b1"),
            ("static_roi_map", "b2"),
        ):
            del f["/qmap"][dataset]
            f["/qmap"][dataset] = h5py.ExternalLink(names[key].name, f"/{dataset}")
    other = save(make_record(cols=slice(4, 8), n0=3), "other.h5")
    assert read_partition_with_inputs(outer)[3] is True
    fired = []

    def swap():  # a2 and b1 trade places: the inode order becomes A, B, A, B
        if not fired:
            fired.append(1)
            spare = tmp_path / "spare"
            os.rename(names["a2"], spare)
            os.rename(names["b1"], names["a2"])
            os.rename(spare, names["b1"])

    _after_parse(monkeypatch, swap)
    with pytest.raises(PartitionValidationError, match="outer.h5"):
        combine_partition_files([outer, other], tmp_path / "c.h5")
    assert fired and not (tmp_path / "c.h5").exists()


def test_asymmetric_prefixes_first_input_has_unoccupied_grid_bins(tmp_path, save):
    """Like the asymmetric round trip, but the first input has K < n0 in both
    prefixes, so labels (offset by K) and grid indices (offset by n0) differ."""

    def labels(cells):
        m = np.zeros((8, 8), np.uint8)
        for (r, c), v in cells.items():
            m[r, c] = v
        return m

    def build(dyn_cells, stat_cells, dyn_grid, stat_grid, dyn_map, stat_map, d0, s0):
        dyn, stat = labels(dyn_cells), labels(stat_cells)
        return dataclasses.replace(
            make_record(cols=slice(0, 4), n0=1),
            mask=(dyn > 0).astype(np.uint8),
            dynamic_roi_map=dyn,
            static_roi_map=stat,
            dynamic_num_pts=dyn_grid,
            static_num_pts=stat_grid,
            dynamic_v_list=(np.array(d0, np.float64), dim1_centres(dyn_grid[1])),
            static_v_list=(np.array(s0, np.float64), dim1_centres(stat_grid[1])),
            dynamic_index_mapping=np.array(dyn_map),
            static_index_mapping=np.array(stat_map),
        )

    a = build(  # dynamic K=3 on a (4, 2) grid, static K=4 on a (5, 3) grid
        {(0, 0): 1, (0, 1): 1, (0, 2): 2, (0, 3): 3},
        {(0, 0): 1, (0, 1): 2, (0, 2): 3, (0, 3): 4},
        (4, 2),
        (5, 3),
        [0, 2, 5],
        [1, 4, 7, 11],
        [0.5, 1.5, 2.5, 3.5],
        [0.0, 1.0, 2.0, 3.0, 4.0],
    )
    b = build(  # dynamic K=3 on a (2, 2) grid, static K=5 on a (3, 3) grid
        {(1, 0): 1, (1, 1): 2, (1, 2): 2, (1, 3): 3, (1, 4): 3},
        {(1, 0): 1, (1, 1): 2, (1, 2): 3, (1, 3): 4, (1, 4): 5},
        (2, 2),
        (3, 3),
        [0, 1, 3],
        [0, 2, 3, 6, 8],
        [10.0, 11.0],
        [20.0, 21.0, 22.0],
    )
    combine_partition_files([save(a, "a.h5"), save(b, "b.h5")], tmp_path / "c.h5")
    back = read_partition_file(tmp_path / "c.h5")
    assert back.dynamic_num_pts == (6, 2) and back.static_num_pts == (8, 3)
    # grid indices shift by n0 = 4 and 5, labels by K = 3 and 4
    # dynamic b: g -> (g // 2 + 4) * 2 + g % 2; static b: g -> (g // 3 + 5) * 3 + g % 3
    np.testing.assert_array_equal(back.dynamic_index_mapping, [0, 2, 5, 8, 9, 11])
    np.testing.assert_array_equal(
        back.static_index_mapping, [1, 4, 7, 11, 15, 17, 18, 21, 23]
    )
    np.testing.assert_array_equal(back.dynamic_roi_map[0, :4], [1, 1, 2, 3])
    np.testing.assert_array_equal(back.dynamic_roi_map[1, :5], [4, 5, 5, 6, 6])
    np.testing.assert_array_equal(back.static_roi_map[0, :4], [1, 2, 3, 4])
    np.testing.assert_array_equal(back.static_roi_map[1, :5], [5, 6, 7, 8, 9])
    np.testing.assert_array_equal(
        back.dynamic_v_list[0], [0.5, 1.5, 2.5, 3.5, 10.0, 11.0]
    )
    np.testing.assert_array_equal(
        back.static_v_list[0], [0.0, 1.0, 2.0, 3.0, 4.0, 20.0, 21.0, 22.0]
    )


# ------------------------------------------------- review round 2


def test_differently_formatted_equal_frame_ranges_are_kept_and_reported(tmp_path, save):
    from xpcsviewer.simplemask.partition_report import build_report_figure

    ten = '{"begin": 0, "end": 10, "total": 10}'
    shuffled = '{"total":10,"end":10,"begin":0}'
    first = _with_range(with_image(make_record(cols=slice(0, 4), n0=2)), ten)
    second = _with_range(with_image(make_record(cols=slice(4, 8), n0=3)), shuffled)
    pa, pb = save(first, "fa.h5"), save(second, "fb.h5")
    combine_partition_files([pa, pb], tmp_path / "fc.h5")
    out = read_partition_file(tmp_path / "fc.h5")
    assert out.scattering is not None
    assert out.attrs["source_frames"] == ten  # one canonical form
    entries = json.loads(out.attrs["combined_from"])
    assert [e["source_frames"] for e in entries] == [ten, shuffled]  # as stored
    fig = build_report_figure(
        out,
        scattering=None,
        image_registration=None,
        registration_note=None,
        image_note=None,
        crop_half_size=100,
        orientation="landscape",
        title=None,
    )
    text = "\n".join(t.get_text() for t in fig.findobj(matplotlib.text.Text))
    assert "no frame range recorded" not in text
    assert "frames [0, 10) of 10" in text


def test_unreadable_frame_ranges_are_refused_not_compared_as_text():
    first = _with_range(with_image(make_record(cols=slice(0, 4), n0=2)), "not json")
    second = _with_range(with_image(make_record(cols=slice(4, 8), n0=3)), "not json")
    with pytest.raises(PartitionValidationError, match="source_frames"):
        combine_partition_records([first, second], SRC)


def test_genuinely_different_frame_ranges_still_drop_the_range():
    ten = '{"begin": 0, "end": 10, "total": 10}'
    other = '{"total":10,"end":5,"begin":0}'
    first = _with_range(with_image(make_record(cols=slice(0, 4), n0=2)), ten)
    second = _with_range(with_image(make_record(cols=slice(4, 8), n0=3)), other)
    assert "source_frames" not in combine_partition_records([first, second], SRC).attrs


@pytest.mark.parametrize("spelling", ["/", "/."])
def test_combine_destination_spelled_as_a_directory_is_refused(
    tmp_path, save, spelling
):
    a = save(make_record(cols=slice(0, 4), n0=2), "a.h5")
    b = save(make_record(cols=slice(4, 8), n0=3), "b.h5")
    link, target = tmp_path / "c.h5", tmp_path / "c.target"
    os.symlink(target, link)
    with pytest.raises(ValueError, match="spelled as a directory"):
        combine_partition_files([a, b], f"{link}{spelling}")
    assert not target.exists()


# ------------------------------------------------- review round 3


def _with_pixels(rec, dtype, value, other=10):
    image = np.full(rec.mask.shape, other, dtype)
    image[0, 0] = value
    return dataclasses.replace(rec, scattering=image)


def test_integer_and_float_images_are_not_equal_after_lossy_promotion():
    a = make_record(cols=slice(0, 4), n0=2)
    b = make_record(cols=slice(4, 8), n0=3)
    big = np.uint64(2**53 + 1)
    first = _with_pixels(a, np.uint64, big)
    second = _with_pixels(b, np.float64, float(2**53), other=10.0)
    assert combine_partition_records([first, second], SRC).scattering is None
    assert combine_partition_records([second, first], SRC).scattering is None


@pytest.mark.parametrize(
    ("dtype_a", "dtype_b", "value_a", "value_b", "kept"),
    [
        (np.uint64, np.float64, 4, 4.0, True),
        (np.int64, np.float64, -3, -3.0, True),
        (np.uint64, np.float64, 4, 4.5, False),
        (np.float64, np.float64, np.nan, np.nan, True),
        (np.float64, np.float32, 0.5, 0.5, True),
        (np.float64, np.float64, 0.1, 0.1 + 1e-12, False),
        (np.float64, np.float64, np.inf, np.inf, True),
        (np.uint64, np.float64, 4, np.nan, False),
        (np.uint64, np.float64, 2**64 - 1, 2.0**64, False),
        (np.int32, np.int64, 7, 7, True),
        (np.int64, np.uint64, 2**53 + 1, 2**53, False),
        (np.int64, np.uint64, 9, 9, True),
    ],
)
def test_mixed_dtype_image_equality_is_exact(dtype_a, dtype_b, value_a, value_b, kept):
    a = make_record(cols=slice(0, 4), n0=2)
    b = make_record(cols=slice(4, 8), n0=3)
    other = 10
    first = _with_pixels(a, dtype_a, value_a, other=other)
    second = _with_pixels(b, dtype_b, value_b, other=other)
    out = combine_partition_records([first, second], SRC)
    assert (out.scattering is not None) is kept


# ------------------------------------------------- review round 4

LD = np.longdouble
needs_extended = pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= 52, reason="longdouble is no wider than float64"
)


@needs_extended
@pytest.mark.parametrize(
    ("dtype_a", "value_a", "value_b", "kept"),
    [
        (np.uint64, 2**53, LD(2**53), True),
        (np.uint64, 2**53, LD(2**53) + LD(1), False),
        (np.uint64, 2**53 + 1, LD(2**53) + LD(1), True),
        (np.uint64, 2**64 - 1, LD(2**64) - LD(1), True),
        (np.uint64, 2**64 - 1, LD(2**64), False),
        (np.uint64, 2**64 - 1, LD(2**64) + LD(1), False),
        (np.int64, -(2**53) - 1, -LD(2**53) - LD(1), True),
        (np.int64, -(2**53) - 1, -LD(2**53), False),
        (np.int64, -3, LD(-3), True),
        (np.int64, -(2**63), -LD(2**63), True),
        (np.int64, 2**63 - 1, LD(2**63), False),
        (np.int64, 2**63 - 1, LD(2**63) - LD(1), True),
        (np.uint64, 4, LD(4) + LD("0.5"), False),
        (np.uint64, 4, LD("1e400"), False),
        (np.uint64, 0, LD("-0.0"), True),
        (np.int64, 4, LD("nan"), False),
    ],
)
def test_integer_against_extended_precision_images_is_exact(
    dtype_a, value_a, value_b, kept
):
    a = make_record(cols=slice(0, 4), n0=2)
    b = make_record(cols=slice(4, 8), n0=3)
    first = _with_pixels(a, dtype_a, value_a, other=10)
    second = _with_pixels(b, np.longdouble, value_b, other=10)
    for records in ([first, second], [second, first]):
        out = combine_partition_records(records, SRC)
        assert (out.scattering is not None) is kept


# ------------------------------------------------- review round 5


def _swap_after_inventory(monkeypatch, action):
    """Run ``action()`` between the inventory and the per-path snapshot."""
    real = partition_file._inventory

    def inventory(*args, **kwargs):
        listed = real(*args, **kwargs)
        action()
        return listed

    monkeypatch.setattr(partition_file, "_inventory", inventory)


def test_ids_cover_a_linked_dataset_swapped_after_the_listing(
    tmp_path, save, monkeypatch
):
    a = save(with_image(make_record(cols=slice(0, 4), n0=2)), "a.h5")
    image, spare, keep = (tmp_path / n for n in ("image.h5", "spare.h5", "keepA.h5"))
    for path in (image, spare):  # same content, different inodes
        with h5py.File(path, "w") as f:
            f["scattering"] = np.full((8, 8), 10.0, np.float32)
    with h5py.File(a, "r+") as f:
        del f["/qmap/scattering"]
        f["/qmap/scattering"] = h5py.ExternalLink(image.name, "/scattering")
    os.link(image, keep)  # keeps inode A alive and distinct from B
    (inode_a,) = file_ids([image])
    (inode_b,) = file_ids([spare])
    _swap_after_inventory(monkeypatch, lambda: os.replace(spare, image))
    _, paths, ids, _ = read_partition_with_inputs(a)
    assert str(image) in paths
    assert inode_b in ids  # the file the path names when it is read
    assert inode_a in ids  # and the one the listing saw


@_RENAME_OPEN
def test_a_path_swapped_during_the_read_is_still_refused(tmp_path, save, monkeypatch):
    linked, target = _linked(tmp_path, save)
    spare = tmp_path / "spare.h5"
    _after_parse(monkeypatch, lambda: os.replace(target, spare))
    with pytest.raises(PartitionValidationError, match="renamed or replaced"):
        read_partition_with_inputs(linked)


@pytest.mark.parametrize(
    ("value_a", "value_b", "differs"),
    [
        (np.int64(2**53 + 1), np.float64(2**53), True),
        (np.float64(2**53), np.int64(2**53 + 1), True),
        (np.uint64(2**64 - 1), np.float64(2.0**64), True),
        (np.int64(2**53), np.float64(2**53), False),
        (np.int64(0), np.float64(-0.0), False),
        (0.5, np.float32(0.5), False),
        (np.float64(0.5), np.float64(0.5000001), True),
    ],
)
def test_exact_swing_angles_compare_without_numpy_promotion(value_a, value_b, differs):
    key = "swing_angle_horizontal"
    base = {"stype": "Transmission", "swing_angle_vertical": 0.0}
    found = _geometry_difference(base | {key: value_a}, base | {key: value_b})
    assert (found == key) is differs
    assert found in (None, key)


def test_other_exact_fields_are_unchanged_by_the_scalar_conversion():
    base = {"swing_angle_horizontal": 0.0, "swing_angle_vertical": 0.0}
    same = base | {"stype": np.str_("Transmission")}
    assert _geometry_difference(same, base | {"stype": "Transmission"}) is None
    assert _geometry_difference(same, base | {"stype": "Reflection"}) == "stype"
    assert _geometry_difference(base | {"stype": True}, base | {"stype": 1}) is None


# ------------------------------------------------- review round 7


def test_phi_offsets_differing_beyond_float_precision_are_refused():
    a, b = pair()
    big = 2**53
    msg = refused(
        [with_options(a, phi_offset=big), with_options(b, phi_offset=big + 1)],
        "phi_offset",
    )
    assert "a.h5" in msg and "b.h5" in msg
    # an int and a float that differ by one unit of the integer
    refused(
        [with_options(a, phi_offset=big + 1), with_options(b, phi_offset=float(big))],
        "phi_offset",
    )


def test_equal_huge_integer_phi_offsets_are_kept_exactly():
    a, b = pair()
    big = 2**53 + 1
    out = combine_partition_records(
        [with_options(a, phi_offset=big), with_options(b, phi_offset=big)], SRC
    )
    assert json.loads(out.attrs["partition_options"])["phi_offset"] == big
    same = combine_partition_records(
        [with_options(a, phi_offset=3), with_options(b, phi_offset=3.0)], SRC
    )
    assert json.loads(same.attrs["partition_options"])["phi_offset"] == 3


# ------------------------------------------------- review round 9


def _counts_as(rec, dtype):
    return dataclasses.replace(
        rec,
        dynamic_num_pts=tuple(dtype(n) for n in rec.dynamic_num_pts),
        static_num_pts=tuple(dtype(n) for n in rec.static_num_pts),
    )


@pytest.mark.parametrize("dtype", [np.uint64, np.int32, np.uint8, np.int64])
def test_numpy_integer_bin_counts_combine_like_python_ints(tmp_path, dtype):
    plain = combine_partition_records(pair(), SRC)
    a, b = pair()
    out = combine_partition_records([_counts_as(a, dtype), _counts_as(b, dtype)], SRC)
    validate_partition(out)
    for prefix in ("dynamic", "static"):
        got = getattr(out, f"{prefix}_index_mapping")
        want = getattr(plain, f"{prefix}_index_mapping")
        assert got.dtype == np.int64 and np.array_equal(got, want)
        assert getattr(out, f"{prefix}_num_pts") == getattr(plain, f"{prefix}_num_pts")
        assert all(type(n) is int for n in getattr(out, f"{prefix}_num_pts"))
    path = tmp_path / "c.h5"
    partition_file.write_partition_file(out, path)
    assert np.array_equal(
        read_partition_file(path).dynamic_index_mapping, plain.dynamic_index_mapping
    )


# Underflow and overflow in the tolerance test are expected, never errors.
@pytest.mark.parametrize("state", ["ignore", "raise"])
def test_dim1_centres_compare_under_any_numpy_error_state(state):
    from xpcsviewer.simplemask.partition_combine import _all_close

    sub = np.array([1e-310, 2e-310])
    nudged, doubled = sub * (1 + 1e-12), sub * 2  # built under the default state
    with np.errstate(all=state):
        assert _all_close(sub, sub.copy())
        assert _all_close(sub, nudged)
        assert not _all_close(sub, doubled)
        assert not _all_close(np.array([1e308]), np.array([-1e308]))
        assert not _all_close(np.array([np.nan]), np.array([1.0]))
        assert not _all_close(np.array([np.inf]), np.array([1.0]))
        assert _all_close(np.array([np.inf]), np.array([np.inf]))
        assert _all_close(np.array([1.7e308]), np.array([1.7e308]))


_EXTREME = [1e308, -1e308, 1e-310, 5e-324, 0.0, np.nan, np.inf, -np.inf, 1.7e38, 3e39]


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64, np.uint64])
def test_combine_gives_the_same_answer_under_strict_numpy_errors(dtype):
    a, b = pair()
    for value in _EXTREME:
        if np.dtype(dtype).kind in "iu" and not np.isfinite(value):
            continue
        if np.dtype(dtype).kind in "iu" and not (0 <= value < 2**63):
            continue
        for other in (np.float64, np.float32, dtype):
            ra = _with_pixels(a, dtype, value)
            rb = _with_pixels(b, other, value)
            outcomes = []
            for state in ("ignore", "raise"):
                with np.errstate(all=state):
                    try:
                        out = combine_partition_records([ra, rb], SRC)
                        outcomes.append(
                            (
                                None
                                if out.scattering is None
                                else out.scattering.tobytes()
                            )
                        )
                    except PartitionValidationError as exc:
                        outcomes.append(str(exc))
            assert outcomes[0] == outcomes[1], (dtype, other, value)


def test_geometry_comparison_is_the_same_under_strict_numpy_errors():
    for x, y in [(1e308, -1e308), (1e-310, 1e-310), (5e-324, 0.0), (np.nan, 1.0)]:
        ga, gb = {"det_dist": np.float64(x)}, {"det_dist": np.float64(y)}
        with np.errstate(all="ignore"):
            want = _geometry_difference(ga, gb)
        with np.errstate(all="raise"):
            assert _geometry_difference(ga, gb) == want


# ------------------------------------------------- review round 10

_LOW = 2.0**-1045
_NEXT = _LOW + 2.0**-1074  # relative difference 1.86e-9: outside the 1e-9 rule


@pytest.mark.parametrize("state", ["ignore", "raise"])
def test_subnormal_centres_are_compared_by_relative_difference(state):
    from xpcsviewer.simplemask.partition_combine import _all_close, _close

    assert _NEXT != _LOW and (_NEXT - _LOW) / _NEXT > 1e-9
    with np.errstate(all=state):
        assert not _all_close(np.array([_LOW]), np.array([_NEXT]))
        assert not _all_close(np.array([_NEXT]), np.array([_LOW]))
        assert _all_close(np.array([_LOW]), np.array([_LOW]))
        # truly within 1e-9, and just outside it, at an ordinary scale
        assert _all_close(np.array([1.0]), np.array([1.0 + 0.9e-9]))
        assert not _all_close(np.array([1.0]), np.array([1.0 + 1.2e-9]))
        # a subnormal pair far inside the tolerance cannot exist (one ulp is 1.86e-9
        # at best), so equal values are the only accepted ones
        assert _all_close(np.array([0.0]), np.array([-0.0]))
        assert not _all_close(np.array([0.0]), np.array([5e-324]))
        assert not _all_close(np.array([np.inf]), np.array([1.0]))
    assert not _close(_LOW, _NEXT) and not _close(_NEXT, _LOW)
    assert _close(1.0, 1.0 + 0.9e-9) and not _close(1.0, 1.0 + 1.2e-9)
    assert _close(0.0, -0.0) and not _close(0.0, 5e-324)


def test_geometry_difference_uses_the_same_relative_rule_at_the_boundary():
    for a, b in ((_LOW, _NEXT), (1.0, 1.0 + 1.2e-9)):
        assert _geometry_difference({"det_dist": a}, {"det_dist": b}) == "det_dist"
        assert _geometry_difference({"det_dist": np.float64(a)}, {"det_dist": b}) == (
            "det_dist"
        )
    assert _geometry_difference({"det_dist": 1.0}, {"det_dist": 1.0 + 0.9e-9}) is None


# ------------------------------------------------- review round 11


def _narrow_grid(half: int, dtype):
    """A valid 16 x 16 grid whose last occupied bin is index 255: the count product
    overflows every 8-bit dtype. ``half`` 0 or 1 picks the strip of a 5 x 102 mask."""
    labels = np.zeros((5, 102), np.uint8)
    block = np.arange(1, 256, dtype=np.uint8).reshape(5, 51)
    labels[:, 51 * half : 51 * (half + 1)] = block
    rec = make_labeled_record(labels, n0=256, index_mapping=np.arange(1, 256))
    axes = (np.arange(16, dtype=np.float64) + 16 * half, dim1_centres(16))
    grid = (dtype(16), dtype(16))
    return dataclasses.replace(
        rec,
        dynamic_num_pts=grid,
        static_num_pts=grid,
        dynamic_v_list=axes,
        static_v_list=axes,
        dynamic_index_mapping=np.arange(1, 256, dtype=dtype),
        static_index_mapping=np.arange(1, 256, dtype=dtype),
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.uint16, np.int32, np.uint64])
def test_narrow_integer_counts_and_indices_validate_without_wrapping(dtype):
    validate_partition(_narrow_grid(0, dtype))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int32])
def test_narrow_dtype_records_combine_end_to_end(tmp_path, dtype):
    a, b = _narrow_grid(0, dtype), _narrow_grid(1, dtype)
    out = combine_partition_records([a, b], SRC)
    validate_partition(out)
    assert out.dynamic_num_pts == (32, 16)
    got = out.dynamic_index_mapping
    assert got.dtype == np.int64
    assert np.array_equal(
        got, np.concatenate([np.arange(1, 256), np.arange(1, 256) + 256])
    )
    path = tmp_path / "c.h5"
    partition_file.write_partition_file(out, path)
    assert np.array_equal(read_partition_file(path).dynamic_index_mapping, got)


def test_truly_out_of_range_narrow_indices_are_still_refused():
    rec = _narrow_grid(0, np.uint8)
    for bad in (256, 300):
        mapping = np.arange(1, 256, dtype=np.uint16)
        mapping[-1] = bad  # 16 x 16 = 256 bins: valid indices are 0..255
        with pytest.raises(PartitionValidationError, match="values must lie"):
            validate_partition(dataclasses.replace(rec, dynamic_index_mapping=mapping))


# ------------------------------------------------- review round 15


def _with_centre(rec, centre):
    return dataclasses.replace(
        rec,
        dynamic_v_list=(rec.dynamic_v_list[0], np.array([centre])),
        static_v_list=(rec.static_v_list[0], np.array([centre])),
    )


@needs_extended
@pytest.mark.parametrize(
    ("centre_a", "centre_b", "same"),
    [
        (LD("1e-400"), LD("2e-400"), False),  # both read 0.0 in float64: 50% apart
        (LD("1e-300"), LD("1e-300") * (LD(1) + LD("1e-12")), True),
        (LD("1e-300"), LD("1e-300"), True),
    ],
)
def test_extended_range_dim1_centres_are_compared_in_extended_precision(
    centre_a, centre_b, same
):
    a, b = pair()
    a, b = _with_centre(a, centre_a), _with_centre(b, centre_b)
    if not same:
        refused([a, b], "dim-1 bins differ")
        return
    combined = combine_partition_records([a, b], SRC)
    for centres in (combined.dynamic_v_list[1], combined.static_v_list[1]):
        assert centres.dtype == np.float64
        assert centres == pytest.approx(1e-300, rel=1e-9, abs=0)


@needs_extended
def test_equal_centres_that_float64_cannot_hold_are_refused_not_zeroed():
    a, b = pair()
    a, b = _with_centre(a, LD("1e-400")), _with_centre(b, LD("1e-400"))
    message = refused([a, b], "does not fit float64")
    assert "\n" not in message
    assert "dim-1 centres" in message and "a.h5" in message


@needs_extended
@pytest.mark.parametrize("value", [LD("1e-310"), LD("1e-320") * (LD(1) + LD("1e-3"))])
def test_subnormal_centres_are_refused(value):
    # round 18: a nonzero value below the float64 normal range cannot be stored
    # with the combiner's relative accuracy, so it is refused (was: kept in 1e-9)
    a, b = pair()
    a, b = _with_centre(a, value), _with_centre(b, value)
    refused([a, b], "below the float64 normal range")


@needs_extended
def test_dim0_centres_are_not_zeroed_either():
    a, b = pair()
    first = np.array(a.dynamic_v_list[0], dtype=np.longdouble)
    first[0] = LD("1e-400")
    a = dataclasses.replace(a, dynamic_v_list=(first, a.dynamic_v_list[1]))
    assert "dim-0 centres" in refused([a, b], "does not fit float64")


@needs_extended
@pytest.mark.parametrize(
    ("value_b", "same"),
    [
        (LD("2e-400"), False),
        (LD("1e-400") * (LD(1) + LD("1e-12")), True),
    ],
)
def test_extended_range_geometry_numbers_are_compared_in_extended_precision(
    value_b, same
):
    # called directly: the readers validate named fields in float64 before this
    result = _geometry_difference({"extra": LD("1e-400")}, {"extra": value_b})
    assert (result is None) is same


# ------------------------------------------------- review round 17


@needs_extended
@pytest.mark.parametrize(
    ("value", "kept"),
    [
        (LD("1e-300"), True),
        (LD("1e-310"), False),  # round 18: subnormal is refused, not kept
        (LD("1e-320") * (LD(1) + LD("1e-3")), False),
    ],
)
def test_subnormal_centres_ignore_a_callers_underflow_trap(value, kept):
    a, b = pair()
    a, b = _with_centre(a, value), _with_centre(b, value)
    with np.errstate(all="raise"):
        if kept:
            combine_partition_records([a, b], SRC)
        else:
            refused([a, b], "does not fit float64")


@needs_extended
def test_the_validator_ignores_a_callers_underflow_trap():
    a, _ = pair()
    a = _with_centre(a, LD("1e-310"))
    with np.errstate(all="raise"):
        validate_partition(a)  # no FloatingPointError


@needs_extended
def test_the_writer_ignores_a_callers_underflow_trap(tmp_path):
    a, _ = pair()
    a = _with_centre(a, LD("1e-310"))  # a standalone file may hold it
    with np.errstate(all="raise"):
        partition_file.write_partition_file(a, tmp_path / "a.h5")
    got = read_partition_file(tmp_path / "a.h5").dynamic_v_list[1]
    assert got[0] == pytest.approx(1e-310, rel=1e-9, abs=0)


@needs_extended
def test_the_combiner_and_the_writer_ignore_a_callers_underflow_trap(tmp_path):
    a, b = pair()
    a, b = _with_centre(a, LD("1e-300")), _with_centre(b, LD("1e-300"))
    with np.errstate(all="raise"):
        combined = combine_partition_records([a, b], SRC)
        partition_file.write_partition_file(combined, tmp_path / "c.h5")
    got = read_partition_file(tmp_path / "c.h5").dynamic_v_list[1]
    assert got[0] == pytest.approx(1e-300, rel=1e-9, abs=0)


@needs_extended
@pytest.mark.parametrize("reverse", [False, True])
def test_a_shared_centre_must_stay_within_tolerance_of_every_input(reverse):
    """Both inputs agree within 1e-9 and both round to x in float64, but x is
    1.5e-9 from the second: refused in either order, never order dependent."""
    x = LD(np.float64(1e-315))
    centres = [x * (1 + 0.75e-9), x * (1 + 1.5e-9)]
    a, b = pair()
    pair_ = [_with_centre(a, centres[0]), _with_centre(b, centres[1])]
    if reverse:
        pair_.reverse()
    refused(pair_, "does not fit float64")


@pytest.mark.parametrize("reverse", [False, True])
def test_a_normal_float64_pair_within_tolerance_is_unaffected(reverse):
    a, b = pair()
    pair_ = [_with_centre(a, 1.0), _with_centre(b, 1.0 * (1 + 0.5e-9))]
    if reverse:
        pair_.reverse()
    combined = combine_partition_records(pair_, SRC)
    assert combined.dynamic_v_list[1] == pytest.approx(1.0, rel=1e-9)


# ------------------------------------------------- review round 18

_TINY = np.finfo(np.float64).tiny


@needs_extended
@pytest.mark.parametrize("reverse", [False, True])
def test_a_subnormal_pair_gets_the_same_refusal_in_either_order(reverse):
    a_value = LD(np.ldexp(1.0, -1045))
    ulp = LD(np.ldexp(1.0, -1074))
    pair_ = [
        _with_centre(r, v)
        for r, v in zip(pair(), (a_value, a_value + LD(17) / 32 * ulp), strict=True)
    ]
    if reverse:
        pair_.reverse()
    with np.errstate(all="raise"):
        refused(pair_, "below the float64 normal range")


@pytest.mark.parametrize("value", [1e-310, 5e-324, np.ldexp(1.0, -1045)])
def test_float64_subnormal_centres_are_refused_too(value):
    a, b = pair()
    with np.errstate(all="raise"):
        refused([_with_centre(a, value), _with_centre(b, value)], "normal range")


@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("prefix", ["dynamic", "static"])
def test_every_centre_table_refuses_a_subnormal_value(prefix, dim):
    a, b = pair()
    tables = list(getattr(a, f"{prefix}_v_list"))
    tables[dim] = tables[dim].copy()
    tables[dim][-1] = 1e-310
    a = dataclasses.replace(a, **{f"{prefix}_v_list": tuple(tables)})
    if dim == 1:  # the dim-1 tables of the inputs must agree to get past that check
        other = (getattr(b, f"{prefix}_v_list")[0], tables[1])
        b = dataclasses.replace(b, **{f"{prefix}_v_list": other})
    message = refused([a, b], "below the float64 normal range")
    assert "a.h5" in message and f"dim{dim}" in message.replace("-", "")


def test_the_combiners_own_conversion_refuses_a_subnormal_value():
    # the readers' validator refuses first; this is the combiner's own guard
    from xpcsviewer.simplemask.partition_combine import _as_float64

    with pytest.raises(PartitionValidationError, match="normal range"):
        _as_float64(np.array([1.0, 1e-310]), "a.h5", "dynamic dim-1 centres")
    assert _as_float64(np.array([0.0, _TINY]), "a.h5", "x").tolist() == [0.0, _TINY]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("centre", [0.0, 2.3e-308, 1e-300])
def test_zero_and_normal_extremes_are_accepted_in_either_order(centre, reverse):
    assert 0.0 == centre or centre > _TINY
    a, b = pair()
    pair_ = [_with_centre(a, centre), _with_centre(b, centre * (1 + 0.5e-9))]
    if reverse:
        pair_.reverse()
    with np.errstate(all="raise"):
        combined = combine_partition_records(pair_, SRC)
    assert combined.dynamic_v_list[1][0] == pytest.approx(centre, rel=1e-9, abs=0)


# ------------------------------------------------- review round 19


def _outcomes(centres, strips):
    """(accepted?, emitted dim-1 tables as bytes) for every order of the inputs."""
    results = set()
    for order in itertools.permutations(range(len(centres))):
        records = [_with_centre(strips[i], centres[i]) for i in order]
        try:
            combined = combine_partition_records(
                records, [f"{i}.h5" for i in range(len(records))]
            )
        except PartitionValidationError:
            results.add((False, b""))
            continue
        results.add(
            (
                True,
                combined.dynamic_v_list[1].tobytes()
                + combined.static_v_list[1].tobytes(),
            )
        )
    return results


@needs_extended
@pytest.mark.parametrize(
    "centres",
    [
        (LD(1), LD("1.000000001")),  # 0.99999999e-9 apart; the 2nd rounds outward
        (LD(1), LD(1) + LD("0.6e-9"), LD("1.000000001")),  # a chain of three
        (LD("1.000000001"), LD("1.0000000005"), LD(1)),
    ],
)
def test_the_emitted_dim_1_table_does_not_depend_on_the_input_order(centres):
    strips = _three_strips()
    results = _outcomes(centres, strips)
    assert len(results) == 1  # one outcome in every order
    ((accepted, table),) = results
    assert accepted
    # the smallest input, rounded once to float64
    assert np.frombuffer(table, np.float64)[0] == 1.0


@needs_extended
@pytest.mark.parametrize(
    "centres",
    [(LD(1), LD("1.0000000011")), (LD(1), LD(1) + LD("0.5e-9"), LD("1.0000000011"))],
)
def test_a_pair_just_outside_the_tolerance_is_refused_in_every_order(centres):
    assert _outcomes(centres, _three_strips()) == {(False, b"")}


@pytest.mark.parametrize(
    "centres",
    [
        (1.0, 1.0 + 0.9e-9),
        (1.0, 1.0 + 0.5e-9, 1.0 + 0.99e-9),
        (-2.0, -2.0 * (1 + 0.9e-9)),
    ],
)
def test_float64_tables_are_order_independent_too(centres):
    results = _outcomes(centres, _three_strips())
    assert len(results) == 1 and next(iter(results))[0]


def test_negative_centres_emit_the_smallest_magnitude_with_the_sign_kept():
    a, b = pair()
    combined = combine_partition_records(
        [_with_centre(a, -1.0 * (1 + 0.9e-9)), _with_centre(b, -1.0)], SRC
    )
    assert combined.dynamic_v_list[1][0] == -1.0


@pytest.mark.parametrize(
    "ellipse",
    [("eq", "ephi"), ("ephi", "eq"), ("eq", "phi"), ("q", "ephi"), ("phi", "eq")],
)
def test_ellipse_names_are_refused_in_any_order_or_position(ellipse):
    a, b = pair()
    records = [dataclasses.replace(r, map_names=ellipse) for r in (a, b)]
    assert "a.h5" in refused(records, "ellipse")


def test_one_ellipse_input_among_legal_ones_is_refused_naming_it():
    a, b = pair()
    b = dataclasses.replace(b, map_names=("ephi", "eq"))
    assert "b.h5" in refused([a, b], "ellipse")


# ------------------------------------------------- review round 20


@pytest.mark.parametrize(
    "dtype", [np.float64, pytest.param(np.longdouble, marks=needs_extended)]
)
@pytest.mark.parametrize("zeros", [(0.0, -0.0), (0.0, -0.0, 0.0), (-0.0, -0.0, 0.0)])
def test_signed_zero_centres_emit_the_same_table_whichever_input_holds_which(
    dtype, zeros
):
    strips = _three_strips()[: len(zeros)]
    names = [f"{i}.h5" for i in range(len(zeros))]
    tables, digests = set(), set()
    for signs in itertools.permutations(zeros):  # which input holds -0.0
        records = [
            _with_centre(r, dtype(z)) for r, z in zip(strips, signs, strict=True)
        ]
        combined = combine_partition_records(records, names)
        table = combined.dynamic_v_list[1]
        assert not np.signbit(table).any()  # +0.0, whichever input came first
        tables.add(table.tobytes() + combined.static_v_list[1].tobytes())
        digests.add(partition_digest(combined))
    assert len(tables) == 1
    assert len(digests) == 1, "the digest encodes the zero's sign bit"
    # and the argument order itself never changes the table
    for order in itertools.permutations(range(len(zeros))):
        records = [_with_centre(strips[i], dtype(zeros[i])) for i in order]
        got = combine_partition_records(records, [names[i] for i in order])
        assert got.dynamic_v_list[1].tobytes() in {t[:8] for t in tables}


def test_colliding_basenames_are_named_by_their_full_source(tmp_path):
    """``run1/q.h5`` and ``run2/q.h5`` must not both read "q.h5" in a message."""
    overlapping = [
        make_record(cols=slice(0, 4), n0=2),
        make_record(cols=slice(0, 4), n0=3),
    ]
    with pytest.raises(PartitionValidationError, match=r"pixels valid in both") as err:
        combine_partition_records(overlapping, ["run1/q.h5", "run2/q.h5"])
    assert "run1/q.h5 and run2/q.h5" in str(err.value)
    with pytest.raises(PartitionValidationError) as err:
        combine_partition_records(pair(energy_kev=9.0), ["run1/q.h5", "run2/q.h5"])
    assert "in run1/q.h5 vs" in str(err.value) and "in run2/q.h5" in str(err.value)


def test_only_the_colliding_basenames_are_widened():
    records = [
        make_record(cols=slice(0, 4), n0=2),
        make_record(cols=slice(4, 8), n0=3),
        make_record(cols=slice(0, 4), n0=2),
    ]
    with pytest.raises(PartitionValidationError, match=r"pixels valid in both") as err:
        combine_partition_records(records, ["run1/q.h5", "run2/q.h5", "x/c.h5"])
    assert str(err.value).endswith("both run1/q.h5 and c.h5")  # c.h5 is unique


# ------------------------------------------------- review-pr: what was left out


def test_the_combined_record_says_when_it_drops_the_image_or_the_range():
    ten = '{"begin": 0, "end": 10, "total": 10}'
    five = '{"begin": 0, "end": 5, "total": 10}'
    first = _with_range(with_image(make_record(cols=slice(0, 4), n0=2)), ten)
    second = _with_range(with_image(make_record(cols=slice(4, 8), n0=3)), ten)

    def note(a, b):
        return combine_partition_records([a, b], SRC).attrs.get("combine_note")

    assert note(first, second) is None  # kept, range agreed
    differs = dataclasses.replace(second, scattering=np.full((8, 8), 20.0))
    assert note(first, differs) == (
        "scattering image not kept (the inputs' images differ or are missing); "
        "source_frames omitted"
    )
    assert note(first, _with_range(second, five)) == (
        "source_frames omitted (the inputs' frame ranges differ or are missing)"
    )
    # one input without an image: dropped, and said so
    bare = dataclasses.replace(second, scattering=None)
    assert "scattering image not kept" in note(first, bare)


def test_no_note_when_no_input_had_an_image_or_a_range():
    plain = [
        make_record(cols=slice(0, 4), n0=2),
        make_record(cols=slice(4, 8), n0=3),
    ]
    assert "combine_note" not in combine_partition_records(plain, SRC).attrs
    images_only = [with_image(r) for r in plain]
    assert "combine_note" not in combine_partition_records(images_only, SRC).attrs


def test_the_note_is_stored_in_the_file(tmp_path, save):
    first = with_image(make_record(cols=slice(0, 4), n0=2))
    second = dataclasses.replace(
        with_image(make_record(cols=slice(4, 8), n0=3)),
        scattering=np.full((8, 8), 7.0),
    )
    a, b = save(first, "a.h5"), save(second, "b.h5")
    out = combine_partition_files([a, b], tmp_path / "c.h5")
    back = read_partition_file(tmp_path / "c.h5")
    assert out.attrs["combine_note"] == back.attrs["combine_note"]
    assert "scattering image not kept" in back.attrs["combine_note"]


# ------------------------------------------------- review-pr: four inputs, by hand


def _strip_input(i, k_dyn, n0, grid_dyn, k_stat, grid_stat):
    """Input ``i``: columns 2i..2i+2 of an 8 x 8 detector, n1 = 2, valid pixels
    labelled by raster rank, except the top-left one (masked; blemish bad for
    even ``i`` only)."""
    mask = np.zeros((8, 8), np.uint8)
    mask[:, 2 * i : 2 * i + 2] = 1
    mask[0, 2 * i] = 0
    valid = np.flatnonzero(mask.ravel())

    def labels(k):
        out = np.zeros(64, np.uint8)
        out[valid] = 1 + np.arange(len(valid)) * k // len(valid)
        return out.reshape(8, 8)

    blemish = np.ones((8, 8), np.uint8)
    if i % 2 == 0:
        blemish[0, 2 * i] = 0
    base = make_record(slice(0, 8), 1)
    dim1 = dim1_centres(2)
    axis0 = np.arange(n0, dtype=np.float64) + 10 * i
    return dataclasses.replace(
        base,
        mask=mask,
        blemish=blemish,
        dynamic_roi_map=labels(k_dyn),
        static_roi_map=labels(k_stat),
        dynamic_num_pts=(n0, 2),
        static_num_pts=(2 * n0, 2),
        dynamic_v_list=(axis0, dim1),
        static_v_list=(np.arange(2 * n0, dtype=np.float64) / 2 + 10 * i, dim1),
        dynamic_index_mapping=np.asarray(grid_dyn),
        static_index_mapping=np.asarray(grid_stat),
    )


def test_four_inputs_with_unequal_counts_match_a_hand_built_expectation(tmp_path, save):
    ks, n0s = [2, 1, 3, 2], [2, 1, 3, 1]
    grid_dyn = [[0, 3], [1], [0, 2, 5], [0, 1]]
    # one static bin per dynamic bin, in the upper (even input) or lower (odd input)
    # half of its two rows, so the static grid has unoccupied bins
    grid_stat = [
        [(2 * (g // 2) + i % 2) * 2 + g % 2 for g in grid]
        for i, grid in enumerate(grid_dyn)
    ]
    ksl = ks
    records = [
        _strip_input(i, ks[i], n0s[i], grid_dyn[i], ksl[i], grid_stat[i])
        for i in range(4)
    ]
    paths = [save(r, f"{i}.h5") for i, r in enumerate(records)]
    combine_partition_files(paths, tmp_path / "c.h5")
    out = read_partition_file(tmp_path / "c.h5")
    validate_partition(out)

    for prefix, counts, grids, n_grid in (
        ("dynamic", ks, grid_dyn, n0s),
        ("static", ksl, grid_stat, [2 * n for n in n0s]),
    ):
        want_map = np.zeros((8, 8), np.int64)
        want_index, label_base, row_base = [], 0, 0
        for i, rec in enumerate(records):
            own = getattr(rec, f"{prefix}_roi_map").astype(np.int64)
            for r in range(8):
                for c in range(8):
                    if own[r, c]:
                        want_map[r, c] = own[r, c] + label_base
            want_index += [(g // 2 + row_base) * 2 + g % 2 for g in grids[i]]
            label_base += counts[i]
            row_base += n_grid[i]
        np.testing.assert_array_equal(getattr(out, f"{prefix}_roi_map"), want_map)
        np.testing.assert_array_equal(
            getattr(out, f"{prefix}_index_mapping"), want_index
        )
        assert getattr(out, f"{prefix}_num_pts") == (row_base, 2)
        axis0, axis1 = getattr(out, f"{prefix}_v_list")
        np.testing.assert_array_equal(
            axis0, np.concatenate([getattr(r, f"{prefix}_v_list")[0] for r in records])
        )
        np.testing.assert_array_equal(axis1, dim1_centres(2))

    want_mask = np.zeros((8, 8), np.uint8)
    want_blemish = np.ones((8, 8), np.uint8)
    for r in records:
        want_mask |= r.mask
        want_blemish &= r.blemish
    np.testing.assert_array_equal(out.mask, want_mask)
    np.testing.assert_array_equal(out.blemish, want_blemish)
    assert out.blemish[0, 0] == 0 and out.blemish[0, 2] == 1  # AND, not OR
    assert out.blemish[0, 4] == 0 and out.blemish[0, 6] == 1


def test_combined_entry_keeps_that_an_input_never_had_its_options():
    a, b = pair()
    attrs = {k: v for k, v in b.attrs.items() if k != "partition_options"}
    b = dataclasses.replace(
        b, attrs={**attrs, "restored_unknown": ["partition_options"]}
    )
    first, second = json.loads(
        combine_partition_records([a, b], SRC).attrs["combined_from"]
    )
    assert "restored_unknown" not in first
    assert second["restored_unknown"] == ["partition_options"]
