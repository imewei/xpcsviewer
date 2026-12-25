"""Opt-in checks of the raw-format readers against real detector files.

Set a variable to the path of a file to check its format; without it the test is
skipped. The values to compare with come from the acquisition log, not from the
reader:

* ``<NAME>_FRAMES``: the number of frames; 1 for a TIFF with one image.
* ``<NAME>_SHAPE``: ``rows,cols``, for IMM and TIFF; Rigaku sizes are fixed.

Timepix has its own check, in ``tests/unit/simplemask/reader/test_formats_timepix.py``.
"""

import os

import numpy as np
import pytest

from xpcsviewer.simplemask.raw_file_worker import load_raw_average
from xpcsviewer.simplemask.reader.formats.imm import ImmDataset

pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.mark.parametrize(
    "name,suffixes,shape",
    [
        ("XPCS_IMM_DENSE", (".imm",), None),
        ("XPCS_IMM_SPARSE", (".imm",), None),
        ("XPCS_RIGAKU_500K", (".bin",), (512, 1024)),
        ("XPCS_RIGAKU_3M", tuple(f".bin.00{n}" for n in range(6)), (1676, 2100)),
        ("XPCS_RIGAKU_BIX", (".bix",), (512, 448)),
        ("XPCS_TIFF", (".tif", ".tiff"), None),
    ],
)
def test_real_file(name, suffixes, shape):
    path = os.environ.get(name)
    if not path:
        pytest.skip(f"{name} is not set")
    # The reader goes by the file ending: another format must not pass here.
    assert path.lower().endswith(suffixes), f"{name} needs a {suffixes} file"
    if suffixes == (".imm",):
        assert ImmDataset(path).is_sparse == (name == "XPCS_IMM_SPARSE")
    frames, size = os.environ.get(f"{name}_FRAMES"), os.environ.get(f"{name}_SHAPE")
    if frames is None:
        pytest.fail(f"set {name}_FRAMES from the acquisition log")
    if shape is None:
        if size is None:
            pytest.fail(f"set {name}_SHAPE to rows,cols")
        shape = tuple(int(n) for n in size.split(","))

    tiff = name == "XPCS_TIFF"
    out = load_raw_average(path, "NativeFiles" if tiff else "APS_8IDI")
    image = out["scattering"]
    assert image.shape == shape
    assert image.dtype == np.float64
    assert np.isfinite(image).all()
    count = out["frame_count"]
    assert (1 if tiff and count is None else count) == int(frames)
    if not tiff:
        assert not out["metadata_is_placeholder"]  # the metadata file was found
        if name != "XPCS_IMM_SPARSE":  # its counts are signed
            assert (image >= 0).all()
