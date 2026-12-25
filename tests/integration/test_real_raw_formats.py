"""Opt-in checks of the raw-format readers against real detector files.

Set a variable to the path of a file to check its format; without it the test is
skipped. The values to compare with come from the acquisition log, not from the
reader:

* ``<NAME>_FRAMES``: the number of frames; for a TIFF with one image, leave it out.
* ``<NAME>_SHAPE``: ``rows,cols``, for IMM and TIFF; Rigaku sizes are fixed.

Timepix has its own check, in ``tests/unit/simplemask/reader/test_formats_timepix.py``.
"""

import os

import numpy as np
import pytest

from xpcsviewer.simplemask.raw_file_worker import load_raw_average

pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.mark.parametrize(
    "name,beamline,shape",
    [
        ("XPCS_IMM_DENSE", "APS_8IDI", None),
        ("XPCS_IMM_SPARSE", "APS_8IDI", None),
        ("XPCS_RIGAKU_500K", "APS_8IDI", (512, 1024)),
        ("XPCS_RIGAKU_3M", "APS_8IDI", (1676, 2100)),
        ("XPCS_RIGAKU_BIX", "APS_8IDI", (512, 448)),
        ("XPCS_TIFF", "NativeFiles", None),
    ],
)
def test_real_file(name, beamline, shape):
    path = os.environ.get(name)
    if not path:
        pytest.skip(f"{name} is not set")
    frames, size = os.environ.get(f"{name}_FRAMES"), os.environ.get(f"{name}_SHAPE")
    if frames is None and name != "XPCS_TIFF":
        pytest.fail(f"set {name}_FRAMES from the acquisition log")
    if shape is None:
        if size is None:
            pytest.fail(f"set {name}_SHAPE to rows,cols")
        shape = tuple(int(n) for n in size.split(","))

    out = load_raw_average(path, beamline)
    image = out["scattering"]
    assert image.shape == shape
    assert image.dtype == np.float64
    assert np.isfinite(image).all()
    assert out["frame_count"] == (None if frames is None else int(frames))
    if beamline == "APS_8IDI":
        assert (image >= 0).all()  # photon counts
        assert not out["metadata_is_placeholder"]  # the metadata file was found
