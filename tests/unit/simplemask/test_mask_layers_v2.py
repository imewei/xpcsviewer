import json

import h5py
import numpy as np
import pytest

from xpcsviewer.simplemask.area_mask import EmptyMaskError, MaskAssemble, MaskList
from xpcsviewer.simplemask.partition_file import read_partition_file


def _blemish_file(tmp_path, name="b.h5", zeros=((0, 1),)):
    keep = np.ones((2, 3), np.uint8)
    for r, c in zeros:
        keep[r, c] = 0
    with h5py.File(tmp_path / name, "w") as f:
        f["qmap/mask"] = keep
    return str(tmp_path / name)


def _blemish(ma, tmp_path, name="b.h5", zeros=((0, 1),)):
    ma.evaluate(
        "mask_blemish", fname=_blemish_file(tmp_path, name, zeros), key="/qmap/mask"
    )
    return ma.apply("mask_blemish", blemish_source=f"{name}:/qmap/mask")


def _threshold(ma, low):
    ma.evaluate("mask_threshold", low=low, high=100, low_enable=True, high_enable=False)
    return ma.apply("mask_threshold")


def test_looser_threshold_restores_pixels():
    ma = MaskAssemble((1, 3), np.array([[1.0, 5.0, 9.0]]))
    assert _threshold(ma, 4).tolist() == [[False, True, True]]
    assert _threshold(ma, 0).all()


def test_blemish_is_applied_layer_and_undoable(tmp_path):
    ma = MaskAssemble((2, 3), np.ones((2, 3)))
    _blemish(ma, tmp_path)
    assert not ma.blemish[0, 1] and ma.blemish.sum() == 5
    assert ma.blemish_sources() == ("b.h5:/qmap/mask",)
    ma.redo_undo("undo")
    assert ma.blemish.all() and ma.blemish_sources() == ()
    ma.redo_undo("redo")
    assert not ma.blemish[0, 1] and ma.blemish_sources() == ("b.h5:/qmap/mask",)


def test_evaluated_but_unapplied_blemish_is_not_reported(tmp_path):
    ma = MaskAssemble((2, 3), np.ones((2, 3)))
    ma.evaluate("mask_blemish", fname=_blemish_file(tmp_path), key="/qmap/mask")
    assert ma.blemish.all() and ma.blemish_sources() == ()


def test_blemish_without_source_is_refused(tmp_path):
    ma = MaskAssemble((2, 3), np.ones((2, 3)))
    ma.evaluate("mask_blemish", fname=_blemish_file(tmp_path), key="/qmap/mask")
    with pytest.raises(ValueError, match="source"):
        ma.apply("mask_blemish")


def test_apply_leaving_no_valid_pixel_raises_and_leaves_no_trace():
    ma = MaskAssemble((1, 3), np.array([[1.0, 5.0, 9.0]]))
    ma.evaluate("mask_threshold", low=100, high=1e8, low_enable=True, high_enable=False)
    before = (
        ma.mask_ptr,
        ma.revision,
        len(ma.mask_record),
        len(ma.layer_record),
        len(ma.side_record),
    )
    with pytest.raises(EmptyMaskError):
        ma.apply("mask_threshold", group_labels=np.ones((1, 3), np.int32))
    assert (
        ma.mask_ptr,
        ma.revision,
        len(ma.mask_record),
        len(ma.layer_record),
        len(ma.side_record),
    ) == before
    assert ma.get_mask().all() and ma.current_group_labels() is None


def test_apply_none_is_a_read_even_when_the_current_mask_is_all_false():
    ma = MaskAssemble((1, 3), np.array([[1.0, 5.0, 9.0]]))
    ma.mask_record[0] = np.zeros(
        (1, 3), dtype=bool
    )  # a restored all-false state, as a loaded partition can leave
    before = (
        ma.mask_ptr,
        ma.revision,
        len(ma.mask_record),
        len(ma.layer_record),
        len(ma.side_record),
    )
    assert not ma.apply(None).any()
    assert (
        ma.mask_ptr,
        ma.revision,
        len(ma.mask_record),
        len(ma.layer_record),
        len(ma.side_record),
    ) == before


def test_combined_with_previews_without_pushing():
    ma = MaskAssemble((1, 3), np.array([[1.0, 5.0, 9.0]]))
    ma.evaluate("mask_threshold", low=4, high=100, low_enable=True, high_enable=False)
    assert ma.combined_with("mask_threshold").tolist() == [[False, True, True]]
    assert ma.mask_ptr == 0 and ma.get_mask().all()


def test_mask_list_rejects_negative_and_out_of_bounds():
    for bad in ([[-1], [0]], [[0], [-1]], [[2], [0]], [[0], [2]]):
        with pytest.raises(ValueError):
            MaskList((2, 2)).evaluate(zero_loc=np.array(bad))
    ok = MaskList((2, 2))
    ok.evaluate(zero_loc=np.array([[0], [1]]))
    assert not ok.get_mask()[0, 1] and ok.get_mask().sum() == 3


def _draw(ma, excluded, labels):
    arr = np.zeros((2, 3), bool)
    for r, c in excluded:
        arr[r, c] = True
    ma.evaluate("mask_draw", arr=arr)
    return ma.apply("mask_draw", group_labels=labels)


L1 = np.array([[1, 1, 0], [0, 0, 0]], np.int32)
L2 = np.array([[0, 0, 0], [2, 2, 1]], np.int32)


def test_group_labels_follow_undo():
    ma = MaskAssemble((2, 3), np.ones((2, 3)))
    _draw(ma, [(1, 2)], L1)
    _draw(ma, [(0, 0)], L2)
    assert np.array_equal(ma.current_group_labels(), L2)
    ma.redo_undo("undo")
    assert np.array_equal(ma.current_group_labels(), L1)
    ma.redo_undo("undo")
    assert ma.current_group_labels() is None


def test_group_labels_follow_redo_and_reset():
    ma = MaskAssemble((2, 3), np.ones((2, 3)))
    _draw(ma, [(1, 2)], L1)
    _draw(ma, [(0, 0)], L2)
    ma.redo_undo("undo")
    ma.redo_undo("redo")
    assert np.array_equal(ma.current_group_labels(), L2)
    ma.redo_undo("reset")
    assert ma.current_group_labels() is None


def test_new_labels_under_identical_mask_push_state():
    ma = MaskAssemble((2, 3), np.ones((2, 3)))
    _draw(ma, [(1, 2)], L1)
    ptr, rev = ma.mask_ptr, ma.revision
    _draw(ma, [(1, 2)], L2)  # same combined mask
    assert ma.mask_ptr == ptr + 1 and ma.revision > rev
    assert np.array_equal(ma.current_group_labels(), L2)
    ma.redo_undo("undo")
    assert np.array_equal(ma.current_group_labels(), L1)


def test_apply_without_labels_keeps_previous_labels():
    ma = MaskAssemble((2, 3), np.ones((2, 3)))
    _draw(ma, [(1, 2)], L1)
    _draw(ma, [(0, 0)], None)
    assert np.array_equal(ma.current_group_labels(), L1)


def test_stored_labels_are_a_copy_and_validated():
    ma = MaskAssemble((2, 3), np.ones((2, 3)))
    labels = L1.copy()
    _draw(ma, [(1, 2)], labels)
    labels[:] = 9
    assert np.array_equal(ma.current_group_labels(), L1)
    with pytest.raises(ValueError, match="shape"):
        _draw(ma, [(0, 0)], np.ones((3, 3), np.int32))


def test_second_blemish_file_with_no_new_pixels_is_recorded(tmp_path):
    ma = MaskAssemble((2, 3), np.ones((2, 3)))
    _blemish(ma, tmp_path, "b1.h5")
    ptr, rev = ma.mask_ptr, ma.revision
    _blemish(ma, tmp_path, "b2.h5")  # the same pixel again
    assert ma.blemish_sources() == ("b1.h5:/qmap/mask", "b2.h5:/qmap/mask")
    assert ma.mask_ptr == ptr + 1 and ma.revision > rev


def test_revision_moves_on_undo_redo_reset_only_when_state_changes():
    ma = MaskAssemble((1, 3), np.array([[1.0, 5.0, 9.0]]))
    r0 = ma.revision
    ma.redo_undo("undo")
    assert ma.revision == r0  # nothing to undo
    _threshold(ma, 4)
    r1 = ma.revision
    assert r1 > r0
    ma.redo_undo("undo")
    r2 = ma.revision
    assert r2 > r1
    ma.redo_undo("undo")
    assert ma.revision == r2  # already at the seed
    ma.redo_undo("redo")
    r3 = ma.revision
    assert r3 > r2
    ma.redo_undo("redo")
    assert ma.revision == r3  # nothing to redo
    ma.redo_undo("reset")
    r4 = ma.revision
    assert r4 > r3
    ma.redo_undo("reset")
    assert ma.revision == r4


# --- Task 4: kernel preview/apply, drawing commit, partition blemish ---

PARTITION = dict(dq_num=2, sq_num=2, dp_num=1, sp_num=1)
LOW4 = dict(low=4.0, high=1e9, low_enable=True, high_enable=False)  # excludes 1, 2, 3
K1 = np.zeros((4, 4), np.int32)
K1[0, 0] = 1
K2 = np.zeros((4, 4), np.int32)
K2[3, 3] = 1


def _draw_one(kernel4, labels):  # excludes pixel (1, 1) with the given labels
    arr = np.zeros((4, 4), bool)
    arr[1, 1] = True
    kernel4.preview_layer("mask_draw", arr=arr)
    return kernel4.apply_layer("mask_draw", group_labels=labels)


def _px(r, c):  # one pixel of the 4x4 fixture
    m = np.zeros((4, 4), bool)
    m[r, c] = True
    return m


def test_preview_does_not_change_mask_or_partition(kernel4_with_partition):
    k = kernel4_with_partition
    before, rev, ptr = k.mask.copy(), k.mask_kernel.revision, k.mask_kernel.mask_ptr
    preview = k.preview_layer("mask_threshold", **LOW4)
    assert preview.sum() == 13 and not preview.all()
    assert np.array_equal(k.mask, before) and k.mask_kernel.revision == rev
    assert k.mask_kernel.mask_ptr == ptr and k.new_partition is not None


def test_apply_layer_invalidates_partition(kernel4_with_partition):
    k = kernel4_with_partition
    k.preview_layer("mask_threshold", **LOW4)
    assert k.apply_layer("mask_threshold").sum() == 13
    assert k.new_partition is None


def test_apply_layer_result_is_not_the_history_array(kernel4):
    kernel4.preview_layer("mask_threshold", **LOW4)
    returned = kernel4.apply_layer("mask_threshold")
    returned[:] = True
    kernel4.mask[:] = True
    assert kernel4.mask_kernel.get_mask().sum() == 13
    assert kernel4.mask_kernel.mask_record[kernel4.mask_kernel.mask_ptr].sum() == 13


def test_label_change_under_identical_mask_invalidates_partition(kernel4):
    _draw_one(kernel4, K1)
    kernel4.compute_partition(**PARTITION)
    assert kernel4.new_partition is not None
    _draw_one(kernel4, K2)
    assert kernel4.new_partition is None


def test_blemish_change_under_identical_mask_invalidates_partition(
    kernel4_with_blemish, tmp_path
):
    k = kernel4_with_blemish
    k.compute_partition(**PARTITION)
    assert k.new_partition is not None
    assert k.load_blemish(
        str(tmp_path / "b.h5"), "/qmap/mask", source="again.h5:/qmap/mask"
    )  # same pixel, new source
    assert k.new_partition is None
    assert k.blemish_sources() == ("b.h5:/qmap/mask", "again.h5:/qmap/mask")


def test_undo_after_compute_invalidates_partition(kernel4_with_partition):
    k = kernel4_with_partition
    k.preview_layer("mask_threshold", **LOW4)
    k.apply_layer("mask_threshold")
    k.compute_partition(**PARTITION)
    assert k.new_partition is not None
    k.mask_action("undo")
    assert k.new_partition is None


def test_installed_partition_survives_a_noop_apply_but_not_a_real_one(kernel4):
    part = kernel4.compute_partition(**PARTITION)
    kernel4.invalidate_partition()
    assert kernel4.new_partition is None and kernel4._partition_revision is None
    kernel4._install_partition(part)  # the path 06's restore_partition takes
    assert kernel4._partition_revision == kernel4.mask_kernel.revision
    kernel4.mask_apply()
    kernel4.mask_action("undo")  # nothing to undo: the revision does not move
    assert kernel4.new_partition is part
    _draw_one(kernel4, K1)
    assert kernel4.new_partition is None


def test_partition_blemish_is_applied_blemish(kernel4_with_blemish):
    blemish = kernel4_with_blemish.compute_partition(**PARTITION)["blemish"]
    assert not blemish[0, 0] and blemish.sum() == 15


def test_unapplied_blemish_is_all_valid_in_partition(kernel4, tmp_path):
    with h5py.File(tmp_path / "b.h5", "w") as f:
        f["mask"] = np.eye(4, dtype=np.uint8)  # would mask the 12 off-diagonal pixels
    kernel4.preview_layer("mask_blemish", fname=str(tmp_path / "b.h5"), key="mask")
    assert kernel4.compute_partition(**PARTITION)["blemish"].all()  # never applied


def test_bad_blemish_file_changes_nothing(kernel4, tmp_path):
    (tmp_path / "bad.h5").write_bytes(b"not an hdf5 file")
    ptr, rev = kernel4.mask_kernel.mask_ptr, kernel4.mask_kernel.revision
    bad = str(tmp_path / "bad.h5")
    assert kernel4.load_blemish(bad, "/qmap/mask", source="bad.h5:/qmap/mask") is False
    assert kernel4.blemish_sources() == ()
    assert (kernel4.mask_kernel.mask_ptr, kernel4.mask_kernel.revision) == (ptr, rev)


def test_load_mask_all_zero_returns_false_and_changes_nothing(kernel4, tmp_path):
    with h5py.File(tmp_path / "z.h5", "w") as f:
        f["mask"] = np.zeros((4, 4), np.uint8)
    ptr, rev = kernel4.mask_kernel.mask_ptr, kernel4.mask_kernel.revision
    before = kernel4.mask.copy()
    assert kernel4.load_mask(str(tmp_path / "z.h5")) is False
    assert (kernel4.mask_kernel.mask_ptr, kernel4.mask_kernel.revision) == (ptr, rev)
    assert np.array_equal(kernel4.mask, before)


def test_commit_drawing_refusal_leaves_no_trace(kernel4_with_partition):
    k = kernel4_with_partition
    ptr, rev = k.mask_kernel.mask_ptr, k.mask_kernel.revision
    with pytest.raises(EmptyMaskError):
        k.commit_drawing([("exclusive", np.ones((4, 4), bool))])
    assert (k.mask_kernel.mask_ptr, k.mask_kernel.revision) == (ptr, rev)
    assert k.mask.all() and k.new_partition is not None


def test_drawing_layer_order_within_one_call_does_not_matter(kernel4):
    forward = kernel4.drawing_layer(
        [("exclusive", _px(0, 0)), ("exclusive", _px(1, 1)), ("erase", _px(0, 0))]
    )
    reverse = kernel4.drawing_layer(
        [("erase", _px(0, 0)), ("exclusive", _px(1, 1)), ("exclusive", _px(0, 0))]
    )
    assert np.array_equal(forward, reverse)
    assert forward[0, 0] and not forward[1, 1] and forward.sum() == 15


def test_drawing_layer_erase_lifts_the_previous_draw_layer(kernel4):
    kernel4.commit_drawing([("exclusive", _px(0, 0))])
    layer = kernel4.drawing_layer([("erase", _px(0, 0)), ("exclusive", _px(1, 1))])
    assert layer[0, 0] and not layer[1, 1] and layer.sum() == 15


def test_drawing_layer_inclusive_keeps_its_region_and_exclusive_still_cuts(kernel4):
    region = np.zeros((4, 4), bool)
    region[:2, :2] = True
    layer = kernel4.drawing_layer([("inclusive", region), ("exclusive", _px(0, 0))])
    expected = region.copy()
    expected[0, 0] = False
    assert np.array_equal(layer, expected)
    assert kernel4.drawing_layer([]).all()  # nothing drawn: nothing excluded


def test_commit_drawing_is_one_history_state(kernel4):
    ptr, rev = kernel4.mask_kernel.mask_ptr, kernel4.mask_kernel.revision
    kernel4.commit_drawing([("exclusive", _px(1, 1))])
    assert kernel4.mask_kernel.mask_ptr == ptr + 1
    assert kernel4.mask_kernel.revision == rev + 1
    assert not kernel4.mask[1, 1]


# --- Task 7: blemish sources in the saved partition ---


def test_saved_partition_records_blemish_sources(kernel4_with_blemish, tmp_path):
    kernel4_with_blemish.compute_partition(**PARTITION)
    kernel4_with_blemish.save_partition(str(tmp_path / "p.h5"))
    attrs = read_partition_file(tmp_path / "p.h5").attrs
    assert json.loads(attrs["blemish_sources"]) == ["b.h5:/qmap/mask"]


def test_no_blemish_records_empty_list(kernel4, tmp_path):
    kernel4.compute_partition(**PARTITION)
    kernel4.save_partition(str(tmp_path / "p.h5"))
    assert read_partition_file(tmp_path / "p.h5").attrs["blemish_sources"] == "[]"


@pytest.mark.parametrize(
    ("labels", "match"),
    [
        (np.array([[1, -1, 0], [0, 0, 0]], np.int32), "negative"),
        (np.array([[1, 3, 0], [0, 0, 0]], np.int32), "contiguous"),
        (np.array([[2, 2, 0], [0, 0, 0]], np.int32), "contiguous"),
    ],
)
def test_group_labels_must_be_zero_or_contiguous_from_one(labels, match):
    ma = MaskAssemble((2, 3), np.ones((2, 3)))
    ma.evaluate("mask_draw", arr=np.array([[False, True, False], [False] * 3]))
    state = (ma.mask_ptr, ma.revision, len(ma.mask_record), len(ma.side_record))
    with pytest.raises(ValueError, match=match):
        ma.apply("mask_draw", group_labels=labels)
    assert (
        ma.mask_ptr,
        ma.revision,
        len(ma.mask_record),
        len(ma.side_record),
    ) == state
    assert ma.get_mask().all() and ma.current_group_labels() is None


def test_valid_group_labels_with_gaps_in_position_are_accepted():
    ma = MaskAssemble((2, 3), np.ones((2, 3)))
    _draw(ma, [(0, 2)], np.array([[2, 0, 1], [0, 2, 0]], np.int32))
    assert ma.current_group_labels().tolist() == [[2, 0, 1], [0, 2, 0]]


@pytest.mark.parametrize("target", ["mask_threshold", "mask_blemish", None])
def test_group_labels_are_refused_for_a_target_other_than_draw(kernel4, target):
    kernel4.preview_layer("mask_threshold", **LOW4)
    before = kernel4.mask.copy()
    with pytest.raises(ValueError, match="mask_draw"):
        kernel4.mask_apply(target, group_labels=K1)
    with pytest.raises(ValueError, match="mask_draw"):
        kernel4.apply_layer("mask_threshold", group_labels=K1)
    np.testing.assert_array_equal(kernel4.mask, before)
    assert kernel4.group_labels() is None
