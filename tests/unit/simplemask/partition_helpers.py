"""Synthetic partition records and file edits for the combine tests.

``make_record`` and ``make_labeled_record`` build valid ``PartitionFile`` records
without the kernel (so the occupied bins are exact) and refuse to return one the
validator rejects, so an invalid fixture fails here and not inside the check
under test.
"""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Any

import h5py
import numpy as np

from xpcsviewer.simplemask.partition_file import PartitionFile, validate_partition
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

_GEOMETRY = {
    "beam_center_x": 3.5,
    "beam_center_y": 3.5,
    "pixel_size_m": 75e-6,
    "detector_distance_m": 5.0,
    "energy_kev": 10.0,
    "stype": "Transmission",
    "swing_angle_horizontal": 0.0,
    "swing_angle_vertical": 0.0,
}
_GEOMETRY_SOURCE = json.dumps(
    dict.fromkeys(("bcx", "bcy", "det_dist", "pix_dim", "energy"), "file"),
    sort_keys=True,
)


def dim1_centres(n1: int) -> np.ndarray:
    """The dim-1 bin centres of an ``n1``-wide grid: one fixed array per width.

    Two fixtures of equal width share them, so equal centres are a stated axis
    and not an accident of the bin counts.
    """
    return 10.0 + 5.0 * np.arange(n1, dtype=np.float64)


def _checked(record: PartitionFile) -> PartitionFile:
    validate_partition(record)
    assert record.blemish.all(), "fixtures start with no bad pixel"
    return record


def make_record(
    cols: slice,
    n0: int,
    n1: int = 1,
    *,
    shape: tuple[int, int] = (8, 8),
    **geometry_overrides: Any,
) -> PartitionFile:
    """A valid partition whose mask is the full-height strip ``cols``.

    Dynamic grid ``(n0, n1)``, static grid ``(2 * n0, n1)``; every bin is
    occupied (labels follow the raster order of the valid pixels), the static
    bins nest in the dynamic ones, swing 0 and ``stype="Transmission"``.
    """
    mask = np.zeros(shape, np.uint8)
    mask[:, cols] = 1
    rank = np.cumsum(mask.ravel()) - 1  # raster rank of each valid pixel
    n_valid = int(mask.sum())

    def labels(count: int) -> np.ndarray:
        found = np.where(mask.ravel() > 0, 1 + rank * count // n_valid, 0)
        return found.reshape(shape).astype(np.uint8)

    k_dyn, k_stat = n0 * n1, 2 * n0 * n1
    assert n_valid >= k_stat, "the strip is too narrow for every bin to be occupied"
    return _checked(
        PartitionFile(
            mask=mask,
            blemish=np.ones(shape, np.uint8),
            dynamic_roi_map=labels(k_dyn),
            static_roi_map=labels(k_stat),
            dynamic_num_pts=(n0, n1),
            static_num_pts=(2 * n0, n1),
            dynamic_v_list=(np.arange(n0, dtype=np.float64), dim1_centres(n1)),
            static_v_list=(np.arange(2 * n0, dtype=np.float64) / 2, dim1_centres(n1)),
            dynamic_index_mapping=np.arange(k_dyn),
            static_index_mapping=np.arange(k_stat),
            map_names=("q", "phi"),
            map_units=("1/A", "deg"),
            geometry=_GEOMETRY | geometry_overrides,
            source_file="/data/scan.h5",
            scattering=None,
            attrs={
                "partition_options": json.dumps({"mode": "q-phi"}),
                "geometry_source": _GEOMETRY_SOURCE,
            },
            length_unit_source="file",
        )
    )


def make_labeled_record(
    labels: np.ndarray,
    *,
    n0: int | None = None,
    index_mapping: Any = None,
    **geometry_overrides: Any,
) -> PartitionFile:
    """``make_record`` with ``labels`` (0 excluded, ``1..K``) as both maps.

    The dtype of ``labels`` is kept, ``mask = labels > 0``, the blemish is all
    ones, the grid is ``(n0 or K, 1)``, and axis 0 of both ``v_list`` tables is
    ``arange(n0 or K)`` as float64 (the reader wants floating tables).
    """
    labels = np.asarray(labels)
    k = int(labels.max())
    bins = n0 or k
    base = make_record(
        slice(0, labels.shape[1]), 1, shape=labels.shape, **geometry_overrides
    )
    mapping = np.arange(k) if index_mapping is None else np.asarray(index_mapping)
    axis0 = np.arange(bins, dtype=np.float64)
    return _checked(
        dataclasses.replace(
            base,
            mask=(labels > 0).astype(np.uint8),
            dynamic_roi_map=labels,
            static_roi_map=labels,
            dynamic_num_pts=(bins, 1),
            static_num_pts=(bins, 1),
            dynamic_v_list=(axis0, base.dynamic_v_list[1]),
            static_v_list=(axis0, base.static_v_list[1]),
            dynamic_index_mapping=mapping,
            static_index_mapping=mapping,
        )
    )


def make_versionless(path: Any) -> None:
    """Edit a saved file into what upstream writes: metres, no unit attributes on
    ``pixel_size`` and ``detector_distance``, no ``layout_version``,
    ``content_sha256`` or ``xpcsviewer_artifact`` attribute."""
    with h5py.File(path, "r+") as f:
        q = f["/qmap"]
        for name in ("pixel_size", "detector_distance"):
            del q[name].attrs["unit"]
        for attr in ("layout_version", "content_sha256", "xpcsviewer_artifact"):
            del q.attrs[attr]


def kernel_meta(rec: PartitionFile) -> dict[str, Any]:
    """What ``load_raw_average`` reports for the acquisition ``rec`` was built from
    (kernel units: millimetres, the unswung stored centre; swing 0)."""
    g = rec.geometry
    return {
        "bcx": g["beam_center_x"],
        "bcy": g["beam_center_y"],
        "pix_dim": g["pixel_size_m"] * 1e3,
        "det_dist": g["detector_distance_m"] * 1e3,
        "energy": g["energy_kev"],
        "stype": g["stype"],
        "swing_angle_horizontal": 0.0,
        "swing_angle_vertical": 0.0,
    }


SWUNG = {
    "bcx": 100,
    "bcy": 50,
    "det_dist": 5000.0,
    "pix_dim": 0.075,
    "energy": 10.0,
    "stype": "Transmission",
    "swing_angle_horizontal": 1.0,
    "swing_angle_vertical": -0.5,
}


def swung_record(record: PartitionFile) -> PartitionFile:
    """The same acquisition as ``SWUNG``; the file centre is on-image, as
    ``SimpleMaskKernel.compute_partition()`` writes it."""
    # Build the record with make_record(shape=(100, 200), ...): the geometry below
    # belongs to that acquisition.
    assert record.mask.shape == (100, 200)
    k = SimpleMaskKernel()
    k.read_data(np.ones((100, 200)), SWUNG)
    part = k.compute_partition()
    return dataclasses.replace(
        record,
        geometry=dict(record.geometry)
        | {
            "beam_center_x": part["beam_center_x"],
            "beam_center_y": part["beam_center_y"],
            "pixel_size_m": 75e-6,
            "detector_distance_m": 5.0,
            "energy_kev": 10.0,
            "swing_angle_horizontal": 1.0,
            "swing_angle_vertical": -0.5,
        },
    )


# Standing links whose target is a spelling the OS cannot open as a file: the
# publisher's realpath collapses it lexically and would create a regular file.
LINK_VARIANTS = ["missing/.", "missing/", "missing/..", "chain", "nodir/x.pdf"]


def standing_link(tmp_path: Any, name: str, variant: str) -> Any:
    """``tmp_path/name`` a symlink of the given ``LINK_VARIANTS`` kind; a regular file
    ``keep`` is written beside it. Returns the link."""
    from tests.unit.simplemask.conftest import symlink_or_skip

    (tmp_path / "keep").write_bytes(b"precious")
    link = tmp_path / name
    if variant == "chain":
        symlink_or_skip(tmp_path / "s1", "missing/.")
        symlink_or_skip(link, "s1")
    else:
        symlink_or_skip(link, variant)
    return link


DEEP_VARIANTS = ["parent39_final2", "parent41", "final41"]


def deep_links(tmp_path: Any, name: str, variant: str) -> Any:
    """A destination the OS cannot open for want of symlink traversals (ELOOP, the
    Linux limit is 40), while every probe of ``exists()`` just says "absent".

    ``parent39_final2``: 39 directory links, then ``name -> next -> new`` in the real
    directory; ``parent41``: 41 directory links to the real directory;
    ``final41``: a chain of 41 file links to an absent ``new``. A regular file
    ``keep`` is written in the real directory. Returns the destination spelling.
    Skips when this platform follows more than 40 links. Where the limit is lower
    (macOS 32) every variant is still refused, just by fewer links.
    """
    import errno

    import pytest

    from tests.unit.simplemask.conftest import symlink_or_skip

    real = tmp_path / "real"
    real.mkdir()
    (real / "keep").write_bytes(b"precious")

    def dir_chain(count: int) -> str:
        """``count`` links ``c0 -> c1 -> ... -> real``; returns ``c0``."""
        names = [f"c{i}" for i in range(count)]
        for i, link in enumerate(names):
            symlink_or_skip(tmp_path / link, names[i + 1] if i + 1 < count else "real")
        return names[0]

    probe = tmp_path / "probe"
    probe.mkdir()
    for i in range(41):
        symlink_or_skip(probe / f"p{i}", f"p{i + 1}" if i < 40 else ".")
    try:
        os.stat(probe / "p0")
    except OSError as exc:
        if exc.errno != errno.ELOOP:
            pytest.skip("symlink limit probe failed unexpectedly")
    else:
        pytest.skip("this platform's symlink limit is not 40")

    if variant == "parent39_final2":
        head = dir_chain(39)
        symlink_or_skip(real / "next.pdf", "new.pdf")
        symlink_or_skip(real / name, "next.pdf")
        return str(tmp_path / head / name)
    if variant == "parent41":
        return str(tmp_path / dir_chain(41) / name)
    for i in range(41):
        symlink_or_skip(tmp_path / (name if i == 0 else f"h{i}"), f"h{i + 1}")
    symlink_or_skip(tmp_path / "h41", "new.pdf")
    return str(tmp_path / name)


def symlink_limit(tmp_path: Any) -> int:
    """The most symlinks this platform follows in one path resolution, measured: a
    chain of that many links to a directory opens, one more fails with ELOOP.

    The limit is the OS's, not ours (Linux 40, macOS 32), so a test of "exactly the
    limit is valid, one more is refused" must use the measured number. Skips where
    it cannot be measured (no symlinks, or a link to ``.`` is not openable), where
    it exceeds 40 (there ``_MAX_LINK_HOPS`` and not the OS decides) and on Windows,
    whose reparse-point limit does not bound a chain of file links the way this
    directory probe says: a chain one longer than the probed limit still resolves.
    """
    import shutil
    import sys

    import pytest

    from tests.unit.simplemask.conftest import symlink_or_skip

    if sys.platform == "win32":
        pytest.skip("the directory probe does not predict where a file-link chain ends")
    top = 100
    probe = tmp_path / "limit_probe"
    probe.mkdir()
    try:
        for i in range(top):
            symlink_or_skip(probe / f"p{i}", f"p{i + 1}" if i < top - 1 else ".")
        for start in range(top):  # p<start> is a chain of top - start links
            try:
                os.stat(probe / f"p{start}")
            except OSError:
                continue
            limit = top - start
            break
        else:
            pytest.skip("cannot measure this platform's symlink limit")
    finally:
        shutil.rmtree(probe)
    if limit > 40:
        pytest.skip(f"the OS follows {limit} links; the 40-hop cap decides here")
    return limit


def final_chain(tmp_path: Any, name: str, hops: int, target: str) -> Any:
    """``name`` -> ``h1`` -> ... -> ``target``: ``hops`` links in all (see
    ``symlink_limit`` for how many the OS follows)."""
    from tests.unit.simplemask.conftest import symlink_or_skip

    names = [name] + [f"{name}.h{i}" for i in range(1, hops)]
    for link, to in zip(names, [*names[1:], target], strict=True):
        symlink_or_skip(tmp_path / link, to)
    return tmp_path / name


def case_clash_message(directory: Any) -> str:
    """What ``ExportGuard`` says about an output that differs from an input only in
    letter case, on the file system holding ``directory``.

    A case-insensitive volume (macOS and Windows defaults) makes the two names one
    existing file, so the guard reports it as the input file; a case-sensitive one
    has two distinct names and gets the letter-case refusal. Either way the write
    is refused, which the caller asserts separately.
    """
    import tempfile

    fd, probe = tempfile.mkstemp(prefix="CaseProbe", dir=directory)
    os.close(fd)
    try:
        twin = os.path.join(directory, os.path.basename(probe).swapcase())
        return "it is the input file" if os.path.exists(twin) else "letter case"
    finally:
        os.unlink(probe)


def with_image(rec: PartitionFile, note: str = "") -> PartitionFile:
    """``rec`` with a uniform scattering image and ``note`` as its frame note."""
    return dataclasses.replace(
        rec, scattering=np.full(rec.mask.shape, 10.0), frame_note=note
    )


def one_line(capsys: Any) -> None:
    """Assert that the captured stderr is exactly one line (no stray line breaks)."""
    err = capsys.readouterr().err
    assert err.endswith("\n") and err.count("\n") == 1 and "\r" not in err, repr(err)
