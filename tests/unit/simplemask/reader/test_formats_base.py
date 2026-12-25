"""The contract every format loader takes from ScatteringDataset."""

import pytest

from xpcsviewer.simplemask.reader.formats.base import ScatteringDataset


class _Loader(ScatteringDataset):
    def __init__(self, frame_count=None):
        super().__init__("x.imm")
        self.frame_count = frame_count

    def get_scattering(self, num_frames=-1, begin_idx=0, num_processes=None):
        raise NotImplementedError


def test_defaults():
    loader = _Loader()
    assert loader.frame_count is None
    assert loader.read_range is None
    assert loader.default_frame_average == 1
    assert loader.valid_pixels is None
    assert loader.notes == []
    assert loader.frame_note == ""
    assert loader.backing_files == ()


def test_notes_are_not_shared_between_loaders():
    first, second = _Loader(), _Loader()
    first.notes.append("x")
    assert second.notes == []


def test_default_get_frames_mean_refuses():
    with pytest.raises(ValueError, match="_Loader cannot browse frames"):
        _Loader(3).get_frames_mean(0, 1)


@pytest.mark.parametrize(
    "begin,end,expected", [(0, 1, 1), (1, 9, 3), (2, 3, 3), (0, 3, 3)]
)
def test_clamped_end_clamps_the_end(begin, end, expected):
    assert _Loader(3)._clamped_end(begin, end) == expected


@pytest.mark.parametrize("begin,end", [(-1, 1), (3, 4), (1, 1), (2, 1)])
def test_clamped_end_rejects_bad_begin_or_empty_range(begin, end):
    with pytest.raises(ValueError, match="outside"):
        _Loader(3)._clamped_end(begin, end)


def test_clamped_end_without_frame_count_raises():
    with pytest.raises(ValueError, match="cannot browse frames"):
        _Loader()._clamped_end(0, 1)
