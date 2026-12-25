"""The recorded frame range is the averaged range, for every raw format."""

import numpy as np
import pytest

from tests.unit.simplemask.reader.conftest import write_gray
from xpcsviewer.simplemask.raw_file_worker import load_raw_average
from xpcsviewer.simplemask.reader.formats.rigaku import LAYOUT_500K, LAYOUT_BIX

N = 1200  # above the 1000-frame subset threshold


@pytest.fixture(params=["imm", "rigaku", "bix", "rigaku3m", "tiff"])
def stack_source(request, tmp_path, make_imm, make_rigaku, make_rigaku_3m):
    """(path, probe pixel, per-frame value at the probe) for an N-frame file."""
    values = np.arange(1, N + 1)
    events = [(f, 0, f + 1) for f in range(N)]
    frames = np.zeros((N, 2, 2), np.uint16)
    frames[:, 0, 0] = values
    kind = request.param
    if kind == "imm":
        path = make_imm(frames)
    elif kind == "rigaku":
        path = make_rigaku(events, LAYOUT_500K, name="a.bin")
    elif kind == "bix":
        path = make_rigaku(events, LAYOUT_BIX, name="a.bix")
    elif kind == "rigaku3m":  # module 5 sits in the top-left slot
        modules = {n: [(0, 0, 1)] for n in range(5)} | {5: events}
        path = make_rigaku_3m(modules) + ".000"
    else:
        path = str(tmp_path / "s.tif")
        write_gray(path, frames)
    return path, (0, 0), values


@pytest.mark.parametrize(
    "begin,num,expected",
    [
        (0, 0, (0, 1200)),
        (0, -1, (0, 1000)),
        (100, 50, (100, 150)),
        (1100, 500, (1100, 1200)),
    ],
)
def test_recorded_range_is_the_averaged_range(stack_source, begin, num, expected):
    path, probe, values = stack_source
    beamline = "NativeFiles" if path.endswith(".tif") else "APS_8IDI"
    out = load_raw_average(path, beamline, begin_idx=begin, num_frames=num)
    assert out["frame_range"] == expected and out["frame_count"] == N
    assert out["frame_note"] == ""  # the range is known: no reason to give
    assert out["scattering"][probe] == pytest.approx(
        values[expected[0] : expected[1]].mean()
    )


def test_single_image_tiff_records_no_range(tmp_path):
    path = tmp_path / "a.tif"
    write_gray(path, np.full((4, 3), 7, np.uint16))
    out = load_raw_average(str(path), "NativeFiles")
    assert out["frame_range"] is None and out["frame_count"] is None
    assert out["scattering"][0, 0] == 7
    assert out["frame_note"] == ""  # a real 2-D image, not an unknown range
