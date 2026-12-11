import h5py
import numpy as np
import PIL.Image
import pytest
import tifffile

from xpcsviewer.simplemask.mask_io import MaskFileError, list_mask_datasets, read_mask

SHAPE = (2, 3)
VALUES = np.array([[0, 1, 2], [3, 0, 1]], np.uint8)
KEEP = [[False, True, True], [True, False, True]]


def _h5(path, **datasets):  # keys use "__" for "/": qmap__mask -> /qmap/mask
    with h5py.File(path, "w") as f:
        for name, data in datasets.items():
            f.create_dataset(name.replace("__", "/"), data=data)
    return str(path)


def test_tiff_lzw_written_by_pillow_loads(tmp_path):
    PIL.Image.fromarray(VALUES).save(tmp_path / "m.tif", compression="tiff_lzw")
    keep, transposed = read_mask(str(tmp_path / "m.tif"), SHAPE)
    assert keep.tolist() == KEEP and keep.dtype == bool and not transposed


def test_hdf5_one_by_h_by_w_is_squeezed(tmp_path):
    path = _h5(tmp_path / "m.h5", mask=VALUES[None])
    assert list_mask_datasets(path, SHAPE) == ["/mask"]
    keep, transposed = read_mask(path, SHAPE)
    assert keep.tolist() == KEEP and not transposed


def test_exact_transpose_is_swapped_and_reported(tmp_path):
    path = _h5(tmp_path / "m.h5", mask=VALUES.T)
    keep, transposed = read_mask(path, SHAPE)
    assert keep.tolist() == KEEP and transposed


def test_wrong_shape_is_rejected(tmp_path):
    path = _h5(tmp_path / "m.h5", mask=np.ones((5, 5), np.uint8))
    with pytest.raises(MaskFileError, match="shape"):
        read_mask(path, SHAPE)


def test_nonfinite_mask_is_rejected(tmp_path):
    bad = VALUES.astype(float)
    bad[0, 0] = np.nan
    with pytest.raises(MaskFileError, match="non-finite"):
        read_mask(_h5(tmp_path / "m.h5", mask=bad), SHAPE)


def test_multipage_tiff_is_rejected(tmp_path):
    p = tmp_path / "m.tif"
    tifffile.imwrite(p, np.zeros((2, *SHAPE), np.uint8), photometric="minisblack")
    with pytest.raises(MaskFileError, match="page"):
        read_mask(str(p), SHAPE)


def test_list_mask_datasets_prefers_qmap_mask(tmp_path):
    path = _h5(tmp_path / "m.h5", a=VALUES, qmap__mask=VALUES, b=np.ones((5, 5)))
    assert list_mask_datasets(path, SHAPE) == ["/qmap/mask", "/a"]


def test_string_dataset_rejected(tmp_path):
    path = _h5(tmp_path / "m.h5", mask=np.full(SHAPE, b"a", dtype="S1"))
    with pytest.raises(MaskFileError, match="dtype"):
        read_mask(path, SHAPE)


def test_two_candidates_without_dataset_raises(tmp_path):
    path = _h5(tmp_path / "m.h5", a=VALUES, b=VALUES)
    with pytest.raises(MaskFileError) as err:
        read_mask(path, SHAPE)
    assert "/a" in str(err.value) and "/b" in str(err.value)
    assert read_mask(path, SHAPE, dataset="/b")[0].tolist() == KEEP


def test_maskfile_evaluate_takes_tiff_and_single_dataset_without_key(tmp_path):
    from xpcsviewer.simplemask.area_mask import MaskFile

    tif = tmp_path / "m.tif"
    PIL.Image.fromarray(VALUES).save(tif)
    h5 = _h5(tmp_path / "m.h5", anything=VALUES)
    for path in (str(tif), h5):
        mask = MaskFile(shape=SHAPE)
        assert mask.evaluate(fname=path) is True
        assert mask.zero_loc.tolist() == [[0, 1], [0, 1]]


def test_maskfile_evaluate_refuses_ambiguous_file_and_clears_zero_loc(tmp_path):
    from xpcsviewer.simplemask.area_mask import MaskFile

    mask = MaskFile(shape=SHAPE)
    assert mask.evaluate(fname=_h5(tmp_path / "m.h5", a=VALUES, b=VALUES)) is False
    assert mask.zero_loc is None


def test_corrupt_lzw_tiff_is_a_mask_file_error_naming_the_file(tmp_path):
    side = 64
    img = np.random.default_rng(0).integers(0, 256, (side, side), dtype=np.uint8)
    p = tmp_path / "corrupt_mask.tif"
    PIL.Image.fromarray(img).save(p, compression="tiff_lzw")
    raw = bytearray(p.read_bytes())
    for i in range(10, 200):
        raw[i] ^= 0xFF
    p.write_bytes(bytes(raw))
    with pytest.raises(MaskFileError, match="corrupt_mask.tif"):
        read_mask(str(p), (side, side))
