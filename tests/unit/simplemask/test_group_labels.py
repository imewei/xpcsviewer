import numpy as np

from xpcsviewer.simplemask.rasterize import label_inclusive_groups


def _box(r0, r1, c0, c1, shape=(4, 4)):
    m = np.zeros(shape, bool)
    m[r0:r1, c0:c1] = True
    return m


A, B = _box(0, 2, 0, 2), _box(2, 4, 2, 4)


def test_disjoint_inclusive_rois_numbered_in_creation_order():
    labels = label_inclusive_groups([B, A])  # B was drawn first
    assert labels.dtype == np.int32
    assert (labels[B] == 1).all() and (labels[A] == 2).all()
    assert (labels[~(A | B)] == 0).all()


def test_overlapping_inclusive_rois_merge_into_one_group():
    a = np.zeros((1, 6), bool)
    a[0, 0:3] = True
    b = np.zeros((1, 6), bool)
    b[0, 2:5] = True
    c = np.zeros((1, 6), bool)
    c[0, 5] = True
    assert label_inclusive_groups([a, b, c]).tolist() == [[1, 1, 1, 1, 1, 2]]


def test_merged_group_is_numbered_by_its_first_member():
    # a and b are disjoint; the later `bridge` joins them, z stays alone
    a = np.zeros((1, 7), bool)
    a[0, 0:2] = True
    z = np.zeros((1, 7), bool)
    z[0, 6] = True
    b = np.zeros((1, 7), bool)
    b[0, 3:5] = True
    bridge = np.zeros((1, 7), bool)
    bridge[0, 1:4] = True
    labels = label_inclusive_groups([a, z, b, bridge])
    assert labels.tolist() == [[1, 1, 1, 1, 1, 0, 2]]


def test_group_labels_are_not_masked(kernel4):
    kernel4.commit_drawing([("inclusive", A), ("inclusive", B)])
    kernel4.commit_drawing([("exclusive", B)])  # no inclusive shape: labels kept
    labels = kernel4.group_labels()
    assert labels.max() == 2
    assert (labels == 2).any()
    assert not kernel4.mask[labels == 2].any()
    assert kernel4.mask[labels == 1].all()


def test_group_excluded_in_the_same_apply_keeps_its_label(kernel4):
    kernel4.commit_drawing([("inclusive", A), ("inclusive", B), ("exclusive", B)])
    labels = kernel4.group_labels()
    assert set(np.unique(labels)) == {0, 1, 2}
    assert not kernel4.mask[B].any()
    assert kernel4.mask[A].all()


def test_group_labels_returns_a_copy(kernel4):
    kernel4.commit_drawing([("inclusive", A)])
    kernel4.group_labels()[:] = 99
    assert kernel4.group_labels().max() == 1


def test_group_labels_dtype_and_shape(kernel4):
    kernel4.commit_drawing([("inclusive", A), ("inclusive", B)])
    labels = kernel4.group_labels()
    assert labels.dtype == np.int32
    assert labels.shape == kernel4.shape
    assert set(np.unique(labels)) == {0, 1, 2}


def test_apply_without_inclusive_keeps_previous_labels(kernel4):
    kernel4.commit_drawing([("inclusive", A)])
    first = kernel4.group_labels()
    kernel4.commit_drawing([("exclusive", B)])
    assert np.array_equal(kernel4.group_labels(), first)


def test_undo_restores_previous_labels(kernel4):
    # Inclusive shapes of successive Applies intersect (the draw layer keeps only
    # what every inclusive Apply kept), so the second shape must overlap A.
    wide = _box(0, 4, 0, 2)
    kernel4.commit_drawing([("inclusive", A)])
    first = kernel4.group_labels()
    kernel4.commit_drawing([("inclusive", wide)])  # same mask, new labels
    assert not np.array_equal(kernel4.group_labels(), first)
    kernel4.mask_action("undo")
    assert np.array_equal(kernel4.group_labels(), first)
    kernel4.mask_action("undo")
    assert kernel4.group_labels() is None


def test_no_inclusive_returns_none(kernel4):
    assert kernel4.group_labels() is None
    kernel4.commit_drawing([("exclusive", A)])
    assert kernel4.group_labels() is None


def test_labels_and_layer_are_one_history_state(kernel4):
    ptr, rev = kernel4.mask_kernel.mask_ptr, kernel4.mask_kernel.revision
    kernel4.commit_drawing([("inclusive", A)])
    assert (kernel4.mask_kernel.mask_ptr, kernel4.mask_kernel.revision) == (
        ptr + 1,
        rev + 1,
    )


def test_no_shapes_give_an_empty_int32_array():
    labels = label_inclusive_groups([])
    assert labels.dtype == np.int32 and labels.shape == (0, 0)


def test_touching_but_not_overlapping_shapes_stay_separate_groups():
    a = np.zeros((1, 6), bool)
    a[0, 0:3] = True
    b = np.zeros((1, 6), bool)
    b[0, 3:6] = True  # shares an edge with a, no pixel
    assert label_inclusive_groups([a, b]).tolist() == [[1, 1, 1, 2, 2, 2]]
