import os
import time

import h5py
import numpy as np
import PIL.Image
import pytest
import tifffile

from xpcsviewer.simplemask import mask_io, simplemask_kernel
from xpcsviewer.simplemask.mask_io import MaskFileError, list_mask_datasets, read_mask
from xpcsviewer.utils.atomic_publish import file_identity
from xpcsviewer.utils.export_guard import ExportCollisionError

SHAPE = (2, 3)
VALUES = np.array([[0, 1, 2], [3, 0, 1]], np.uint8)
ASYMMETRIC = np.array([[1, 1, 0], [0, 1, 1]], np.uint8)  # zeros at (0, 2), (1, 0)
KEEP = [[False, True, True], [True, False, True]]

POSIX_ONLY = pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permission checks"
)
SYMLINKS = pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")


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


def test_list_mask_datasets_omits_dtypes_read_mask_refuses(tmp_path):
    path = _h5(
        tmp_path / "m.h5",
        a=np.full(SHAPE, b"a", dtype="S1"),
        b=VALUES,
        c=np.ones(SHAPE, complex),
    )
    assert list_mask_datasets(path, SHAPE) == ["/b"]


def test_linked_mask_at_a_preferred_path_is_listed(tmp_path):
    _h5(tmp_path / "data.h5", mask=VALUES)
    with h5py.File(tmp_path / "m.h5", "w") as f:
        f["mask"] = h5py.ExternalLink("data.h5", "/mask")
        f["broken"] = h5py.ExternalLink("absent.h5", "/mask")
    assert list_mask_datasets(str(tmp_path / "m.h5"), SHAPE) == ["/mask"]


def test_string_dataset_rejected(tmp_path):
    path = _h5(tmp_path / "m.h5", mask=np.full(SHAPE, b"a", dtype="S1"))
    with pytest.raises(MaskFileError, match="dtype"):
        read_mask(path, SHAPE)


def test_string_sibling_does_not_make_the_pick_ambiguous(tmp_path):
    path = _h5(tmp_path / "m.h5", mask=VALUES, s=np.full(SHAPE, b"a", dtype="S1"))
    assert list_mask_datasets(path, SHAPE) == ["/mask"]
    assert read_mask(path, SHAPE)[0].tolist() == KEEP  # same candidates as the chooser


def test_only_string_datasets_is_not_reported_as_several_candidates(tmp_path):
    path = _h5(
        tmp_path / "m.h5",
        a=np.full(SHAPE, b"a", dtype="S1"),
        b=np.full(SHAPE, b"b", dtype="S1"),
    )
    assert list_mask_datasets(path, SHAPE) == []
    with pytest.raises(MaskFileError, match="No mask dataset") as err:
        read_mask(path, SHAPE)
    assert "several" not in str(err.value)


def test_mismatched_hdf5_shape_is_refused_before_decoding(tmp_path, monkeypatch):
    path = _h5(tmp_path / "m.h5", big=np.ones((50, 50), np.uint8))

    def no_decode(self, args):
        raise AssertionError("dataset was decoded before the shape check")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", no_decode)
    with pytest.raises(MaskFileError, match=r"shape \(50, 50\).*does not match"):
        read_mask(path, SHAPE, dataset="/big")


def test_mismatched_tiff_shape_is_refused_before_decoding(tmp_path, monkeypatch):
    p = tmp_path / "m.tif"
    tifffile.imwrite(p, np.ones((50, 50), np.uint8))

    def no_decode(self, *args, **kwargs):
        raise AssertionError("TIFF was decoded before the shape check")

    monkeypatch.setattr(tifffile.TiffPage, "asarray", no_decode)
    with pytest.raises(MaskFileError, match=r"shape \(50, 50\).*does not match"):
        read_mask(str(p), SHAPE)


def test_miniswhite_tiff_is_refused_not_inverted(tmp_path):
    p = tmp_path / "m.tif"
    tifffile.imwrite(p, VALUES, photometric="miniswhite")
    with pytest.raises(MaskFileError, match="MINISWHITE"):
        read_mask(str(p), SHAPE)


def test_two_candidates_without_dataset_raises(tmp_path):
    path = _h5(tmp_path / "m.h5", a=VALUES, b=VALUES)
    with pytest.raises(MaskFileError) as err:
        read_mask(path, SHAPE)
    assert "/a" in str(err.value) and "/b" in str(err.value)
    assert read_mask(path, SHAPE, dataset="/b")[0].tolist() == KEEP


def test_maskfile_evaluate_takes_tiff_and_single_dataset_without_key(tmp_path):
    from xpcsviewer.simplemask.area_mask import MaskFile

    tif = tmp_path / "m.tif"
    PIL.Image.fromarray(ASYMMETRIC).save(tif)
    h5 = _h5(tmp_path / "m.h5", anything=ASYMMETRIC)
    for path in (str(tif), h5):
        mask = MaskFile(shape=SHAPE)
        assert mask.evaluate(fname=path) is True
        assert mask.zero_loc.tolist() == [[0, 1], [2, 0]]  # rows, then columns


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


def _bump_mtime(path):
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))


def test_failed_save_leaves_previous_file_intact(kernel4, tmp_path, monkeypatch):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")

    def boom(*args):
        raise OSError("disk full")

    monkeypatch.setattr(mask_io, "write_mask", boom)
    with pytest.raises(OSError, match="disk full"):
        kernel4.save_mask(str(dst), replace=True)
    assert dst.read_bytes() == b"old" and list(tmp_path.iterdir()) == [dst]


def test_save_without_replace_does_not_clobber(kernel4, tmp_path):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        kernel4.save_mask(str(dst), replace=False)
    assert dst.read_bytes() == b"old" and list(tmp_path.iterdir()) == [dst]


def test_default_save_still_overwrites(kernel4, tmp_path):  # PR #13 callers rely on it
    dst = tmp_path / "m.h5"
    kernel4.save_mask(str(dst))
    kernel4.save_mask(str(dst))
    with h5py.File(dst) as f:
        assert f["mask"].shape == (4, 4)


def test_tiff_export_is_uint8_one_is_valid_lzw(tmp_path):
    from xpcsviewer.simplemask.mask_io import write_mask

    write_mask(str(tmp_path / "m.tif"), np.array([[True, False]]), "tiff")
    with tifffile.TiffFile(tmp_path / "m.tif") as t:
        assert t.pages[0].compression == tifffile.COMPRESSION.LZW
        arr = t.asarray()
    assert arr.dtype == np.uint8 and arr.tolist() == [[1, 0]]


def test_tiff_export_ignores_the_temporary_name(tmp_path):
    from xpcsviewer.simplemask.mask_io import write_mask

    keep = np.array([[True, False, True]])
    write_mask(str(tmp_path / ".m.tif.0a1b.tmp"), keep, "tiff")
    assert tifffile.imread(tmp_path / ".m.tif.0a1b.tmp").tolist() == [[1, 0, 1]]


def test_saved_tiff_reads_back_through_read_mask(kernel4, tmp_path):
    kernel4.save_mask(str(tmp_path / "m.tif"), fmt="tiff")
    keep, transposed = read_mask(str(tmp_path / "m.tif"), (4, 4))
    assert keep.all() and not transposed


def test_hdf5_export_layout_unchanged(kernel4, tmp_path):
    kernel4.save_mask(str(tmp_path / "m.h5"))
    with h5py.File(tmp_path / "m.h5") as f:
        assert f["mask"].dtype == np.uint8 and f["mask"].compression == "lzf"
        assert tuple(f.attrs["shape"]) == (4, 4) and "version" in f.attrs


def test_save_mask_refuses_input_path(kernel4, tmp_path):
    raw = tmp_path / "raw.h5"
    raw.write_bytes(b"raw")
    with pytest.raises(ExportCollisionError):  # not converted to OSError
        kernel4.save_mask(str(raw), input_paths=[str(raw)])
    assert raw.read_bytes() == b"raw"


def test_confirmed_file_is_replaced(kernel4, tmp_path):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")
    kernel4.save_mask(str(dst), replace=True, confirmed_identity=file_identity(dst))
    with h5py.File(dst) as f:
        assert f["mask"].shape == (4, 4)


def test_file_changed_after_confirmation_is_not_replaced(kernel4, tmp_path):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")
    seen = file_identity(dst)
    _bump_mtime(dst)
    with pytest.raises(FileExistsError, match="changed after"):
        kernel4.save_mask(str(dst), replace=True, confirmed_identity=seen)
    assert dst.read_bytes() == b"old" and list(tmp_path.iterdir()) == [dst]


def test_confirmed_identity_needs_replace(kernel4, tmp_path):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")
    with pytest.raises(ValueError, match="replace=True"):
        kernel4.save_mask(
            str(dst), replace=False, confirmed_identity=file_identity(dst)
        )
    assert dst.read_bytes() == b"old" and list(tmp_path.iterdir()) == [dst]


def test_confirmed_file_deleted_is_not_recreated(kernel4, tmp_path):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")
    seen = file_identity(dst)
    dst.unlink()
    with pytest.raises(FileExistsError, match="changed after"):
        kernel4.save_mask(str(dst), replace=True, confirmed_identity=seen)
    assert list(tmp_path.iterdir()) == []


def test_confirmed_file_deleted_while_staging_is_not_recreated(
    kernel4, tmp_path, monkeypatch
):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")
    seen = file_identity(dst)
    real = mask_io.write_mask

    def write_then_delete(path, keep, fmt):
        real(path, keep, fmt)
        dst.unlink()

    monkeypatch.setattr(mask_io, "write_mask", write_then_delete)
    with pytest.raises(FileExistsError, match="changed after"):
        kernel4.save_mask(str(dst), replace=True, confirmed_identity=seen)
    assert list(tmp_path.iterdir()) == []  # no recreated file, no temporary file


@SYMLINKS
def test_confirmed_link_retargeted_is_not_followed(kernel4, tmp_path):
    first, second, link = (
        tmp_path / "first.h5",
        tmp_path / "second.h5",
        tmp_path / "link.h5",
    )
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    link.symlink_to(first)
    seen = file_identity(link)  # follows the link: the identity of first.h5
    link.unlink()
    link.symlink_to(second)
    with pytest.raises(FileExistsError, match="changed after"):
        kernel4.save_mask(str(link), replace=True, confirmed_identity=seen)
    assert (
        first.read_bytes() == b"first"
        and second.read_bytes() == b"second"
        and link.is_symlink()
    )


@SYMLINKS
@pytest.mark.parametrize("confirmed", [True, False])
def test_link_retargeted_while_staging_is_not_followed(
    kernel4, tmp_path, monkeypatch, confirmed
):
    first, second, link = (
        tmp_path / "first.h5",
        tmp_path / "second.h5",
        tmp_path / "link.h5",
    )
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    link.symlink_to(first)
    # None: only the publisher's link recheck can refuse
    seen = file_identity(link) if confirmed else None
    real = mask_io.write_mask

    def write_then_retarget(path, keep, fmt):
        real(path, keep, fmt)
        link.unlink()
        link.symlink_to(second)

    monkeypatch.setattr(mask_io, "write_mask", write_then_retarget)
    with pytest.raises(FileExistsError, match="changed after"):
        kernel4.save_mask(str(link), replace=True, confirmed_identity=seen)
    assert first.read_bytes() == b"first" and second.read_bytes() == b"second"
    assert link.is_symlink() and link.resolve() == second.resolve()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "first.h5",
        "link.h5",
        "second.h5",
    ]  # no temporary file


def test_name_seen_as_new_that_appears_while_staging_is_not_clobbered(
    kernel4, tmp_path, monkeypatch
):
    dst = tmp_path / "m.h5"
    real = mask_io.write_mask

    def write_then_appear(path, keep, fmt):
        real(path, keep, fmt)
        dst.write_bytes(b"theirs")

    monkeypatch.setattr(mask_io, "write_mask", write_then_appear)
    with pytest.raises(FileExistsError):
        kernel4.save_mask(str(dst), replace=False)
    assert dst.read_bytes() == b"theirs" and list(tmp_path.iterdir()) == [dst]


def test_generator_inputs_reach_the_claim_and_the_publisher(
    kernel4, tmp_path, monkeypatch
):
    raw = tmp_path / "raw.h5"
    raw.write_bytes(b"raw")
    from xpcsviewer.utils.atomic_publish import publish_file as real

    published = []

    def spy(*args, **kwargs):
        published.append(tuple(kwargs["input_paths"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(simplemask_kernel, "publish_file", spy)
    kernel4.save_mask(str(tmp_path / "m.h5"), input_paths=(p for p in [str(raw)]))
    assert published == [(str(raw),)]  # the generator was not used up by the claim
    with pytest.raises(ExportCollisionError):
        kernel4.save_mask(str(raw), input_paths=(p for p in [str(raw)]))
    assert raw.read_bytes() == b"raw"


def _read_only_folder(tmp_path, content=b"old"):
    # the file stays writable, as in a shared data folder
    folder = tmp_path / "shared"
    folder.mkdir()
    dst = folder / "m.h5"
    if content is not None:
        dst.write_bytes(content)
    folder.chmod(0o555)
    return folder, dst


@POSIX_ONLY
def test_in_place_fallback_honours_replace(kernel4, tmp_path):
    folder, dst = _read_only_folder(tmp_path)
    try:
        with pytest.raises(FileExistsError):
            kernel4.save_mask(str(dst), replace=False)
        assert dst.read_bytes() == b"old"
    finally:
        folder.chmod(0o755)


@POSIX_ONLY
def test_in_place_fallback_honours_confirmed_identity(kernel4, tmp_path):
    folder, dst = _read_only_folder(tmp_path)
    try:
        seen = file_identity(dst)
        _bump_mtime(dst)
        with pytest.raises(FileExistsError, match="changed after"):
            kernel4.save_mask(str(dst), replace=True, confirmed_identity=seen)
        assert dst.read_bytes() == b"old"
        kernel4.save_mask(str(dst), replace=True, confirmed_identity=file_identity(dst))
    finally:
        folder.chmod(0o755)
    with h5py.File(dst) as f:
        assert f["mask"].shape == (4, 4)


@POSIX_ONLY
def test_in_place_fallback_does_not_recreate_a_deleted_file(kernel4, tmp_path):
    folder, dst = _read_only_folder(tmp_path)
    try:
        seen = file_identity(dst)
        folder.chmod(0o755)
        dst.unlink()
        folder.chmod(0o555)
        with pytest.raises(FileExistsError, match="changed after"):
            kernel4.save_mask(str(dst), replace=True, confirmed_identity=seen)
        assert list(folder.iterdir()) == []
    finally:
        folder.chmod(0o755)


@POSIX_ONLY
def test_new_name_in_an_unwritable_directory_is_refused_and_creates_nothing(
    kernel4, tmp_path
):
    folder, _ = _read_only_folder(tmp_path, content=None)
    try:
        with pytest.raises(OSError):
            kernel4.save_mask(str(folder / "new.h5"), replace=False)
        assert list(folder.iterdir()) == []
    finally:
        folder.chmod(0o755)


@POSIX_ONLY
@SYMLINKS
def test_in_place_fallback_rechecks_a_link_retargeted_after_the_first_resolve(
    kernel4, tmp_path, monkeypatch
):
    folder = tmp_path / "shared"
    folder.mkdir()
    first, second = folder / "first.h5", folder / "second.h5"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    folder.chmod(0o555)  # files stay writable: the in-place fallback applies
    link = tmp_path / "link.h5"
    link.symlink_to(first)
    real_access = os.access
    retargeted = []

    def access_then_retarget(path, mode, *args, **kwargs):
        result = real_access(path, mode, *args, **kwargs)
        if str(path) == str(folder) and not retargeted:  # the directory check
            retargeted.append(path)
            link.unlink()
            link.symlink_to(second)
        return result

    monkeypatch.setattr(os, "access", access_then_retarget)
    try:
        with pytest.raises(FileExistsError, match="changed after"):
            kernel4.save_mask(str(link), replace=True)
    finally:
        folder.chmod(0o755)
    assert retargeted  # the fallback branch was reached
    assert first.read_bytes() == b"first" and second.read_bytes() == b"second"


def _blemish_file(path):
    keep = np.ones((4, 4), np.uint8)
    keep[0, 0] = 0
    with h5py.File(path, "w") as f:
        f["qmap/mask"] = keep
    return path


def test_save_mask_refuses_a_loaded_blemish_file_without_caller_inputs(
    kernel4, tmp_path
):
    blemish = _blemish_file(tmp_path / "b.h5")
    assert kernel4.load_blemish(str(blemish), "/qmap/mask", source="b.h5:/qmap/mask")
    before = blemish.read_bytes()
    with pytest.raises(ExportCollisionError):
        kernel4.save_mask(str(blemish), input_paths=())
    assert blemish.read_bytes() == before


def test_save_mask_still_replaces_the_loaded_mask_file(kernel4, tmp_path):
    loaded = _blemish_file(tmp_path / "loaded.h5")
    assert kernel4.load_mask(str(loaded), "/qmap/mask")
    kernel4.save_mask(str(loaded), input_paths=(), replace=True)
    with h5py.File(loaded) as f:
        assert "version" in f.attrs


@SYMLINKS
def test_save_mask_refuses_a_renamed_blemish_file(kernel4, tmp_path):
    blemish = _blemish_file(tmp_path / "b.h5")
    assert kernel4.load_blemish(str(blemish), "/qmap/mask", source="b.h5:/qmap/mask")
    renamed = tmp_path / "renamed.h5"
    blemish.rename(renamed)
    before = renamed.read_bytes()
    with pytest.raises(ExportCollisionError):
        kernel4.save_mask(str(renamed), input_paths=())
    assert renamed.read_bytes() == before


def test_save_mask_refuses_the_callers_input_identities(kernel4, tmp_path):
    other = tmp_path / "raw.h5"
    other.write_bytes(b"raw")
    renamed = tmp_path / "renamed.h5"
    ident = (other.stat().st_dev, other.stat().st_ino)
    other.rename(renamed)
    with pytest.raises(ExportCollisionError):
        kernel4.save_mask(str(renamed), input_identities=[ident])
    assert renamed.read_bytes() == b"raw"


def test_incomplete_blemish_discovery_refuses_replacing_but_saves_a_new_name(
    kernel4, tmp_path
):
    kernel4.blemish_inputs_complete = False
    existing = tmp_path / "existing.h5"
    existing.write_bytes(b"old")
    with pytest.raises(FileExistsError, match="cannot all be determined"):
        kernel4.save_mask(str(existing), replace=True)
    with pytest.raises(FileExistsError, match="cannot all be determined"):
        kernel4.save_mask(
            str(existing), replace=True, confirmed_identity=file_identity(existing)
        )
    assert existing.read_bytes() == b"old"
    kernel4.save_mask(str(tmp_path / "new.h5"), replace=True)
    with h5py.File(tmp_path / "new.h5") as f:
        assert f["mask"].shape == (4, 4)


def _undecodable_tiff(path, shape=SHAPE):
    """A valid single-page TIFF whose compression tag (259) is patched to 65000."""
    import struct

    tifffile.imwrite(path, np.ones(shape, np.uint8), byteorder="<")
    raw = bytearray(path.read_bytes())
    (ifd,) = struct.unpack_from("<I", raw, 4)
    (count,) = struct.unpack_from("<H", raw, ifd)
    for i in range(count):
        entry = ifd + 2 + 12 * i
        if struct.unpack_from("<H", raw, entry)[0] == 259:
            struct.pack_into("<H", raw, entry + 8, 65000)
            path.write_bytes(bytes(raw))
            return str(path)
    raise AssertionError("no compression tag")


def test_undecodable_tiff_is_a_mask_file_error_naming_the_file(tmp_path):
    path = _undecodable_tiff(tmp_path / "odd.tif")
    with pytest.raises(MaskFileError, match="Cannot read TIFF file .*odd.tif"):
        read_mask(path, SHAPE)


@pytest.mark.parametrize("stored", [(1, 6, 8), (1, 8, 6)])
def test_singleton_leading_datasets_are_offered_and_read_in_both_orientations(
    tmp_path, stored
):
    data = np.ones(stored, np.uint8)
    data[0, 0, 1] = 0
    path = _h5(tmp_path / "m.h5", m=data)
    assert list_mask_datasets(path, (6, 8)) == ["/m"]
    keep, transposed = read_mask(path, (6, 8))  # the one candidate, no key
    assert transposed == (stored == (1, 8, 6))
    assert keep.shape == (6, 8) and int(keep.sum()) == 47
    assert read_mask(path, (6, 8), dataset="/m")[1] == transposed


def test_null_dataspace_dataset_is_a_mask_file_error(tmp_path):
    with h5py.File(tmp_path / "m.h5", "w") as f:
        f.create_dataset("e", data=h5py.Empty("f"))
    with pytest.raises(MaskFileError, match="/e.*no data"):
        read_mask(str(tmp_path / "m.h5"), SHAPE, dataset="/e")


def test_read_mask_result_is_named(tmp_path):
    from xpcsviewer.simplemask.mask_io import MaskRead, write_mask

    write_mask(str(tmp_path / "m.tif"), np.ones((4, 4), bool), "tiff")
    result = read_mask(str(tmp_path / "m.tif"), (4, 4))
    assert isinstance(result, MaskRead)
    assert result.keep.all() and result.transposed is False


def test_a_refused_load_does_not_keep_the_previous_transposed_flag(kernel4, tmp_path):
    from xpcsviewer.simplemask.mask_io import write_mask

    kernel4.last_load_transposed = True  # as left by an earlier transposed load
    write_mask(str(tmp_path / "bad.tif"), np.ones((3, 5), bool), "tiff")
    assert kernel4.load_mask(str(tmp_path / "bad.tif"), None) is False
    assert kernel4.last_load_transposed is False


def test_square_asymmetric_mask_is_taken_as_written(tmp_path):
    keep = np.ones((4, 4), np.uint8)
    keep[0, 1] = 0  # (row 0, col 1); its transpose (1, 0) stays valid
    PIL.Image.fromarray(keep).save(tmp_path / "m.tif")
    for path in (str(tmp_path / "m.tif"), _h5(tmp_path / "m.h5", mask=keep)):
        result = read_mask(path, (4, 4))
        assert result.transposed is False
        assert not result.keep[0, 1] and result.keep[1, 0]


def test_negative_values_are_masked(tmp_path):
    data = np.array([[-1, 1, 2], [3, 0, 1]], np.int8)
    keep, _ = read_mask(_h5(tmp_path / "m.h5", mask=data), SHAPE)
    assert keep.tolist() == [[False, True, True], [True, False, True]]


def test_write_mask_refuses_an_unknown_format(tmp_path):
    with pytest.raises(ValueError, match="Unknown mask format"):
        mask_io.write_mask(str(tmp_path / "m.x"), np.ones((2, 2), bool), "bad")  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(
    os.name == "nt",
    reason="Python 3.12 st_ctime is the creation time on Windows, so a same-size "
    "rewrite with the mtime put back changes no identity field",
)
def test_a_mask_rewritten_in_place_with_its_mtime_restored_is_not_replaced(
    kernel4, tmp_path
):
    dst = tmp_path / "m.h5"
    dst.write_bytes(b"old")
    seen = file_identity(dst)
    before = os.stat(dst)
    time.sleep(0.05)  # ctime has the kernel's coarse tick granularity
    dst.write_bytes(b"NEW")
    os.utime(dst, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(FileExistsError, match="changed after"):
        kernel4.save_mask(str(dst), replace=True, confirmed_identity=seen)
    assert dst.read_bytes() == b"NEW" and list(tmp_path.iterdir()) == [dst]
