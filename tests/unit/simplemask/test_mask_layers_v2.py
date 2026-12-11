import h5py
import numpy as np
import pytest

from xpcsviewer.simplemask.area_mask import EmptyMaskError, MaskAssemble, MaskList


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
