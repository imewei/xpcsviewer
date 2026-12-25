"""The raw-source table behind the mask editor's file picker."""

import numpy as np
import pytest

from tests.unit.simplemask.conftest import _write_raw_scan
from xpcsviewer.simplemask import reader
from xpcsviewer.simplemask.reader import (
    RAW_SOURCES,
    SUPPORTED_BEAMLINES,
    RawSource,
    name_filter,
    source_for_filter,
)
from xpcsviewer.simplemask.reader.formats import get_format_loader
from xpcsviewer.simplemask.reader.formats.rigaku import LAYOUT_BIX
from xpcsviewer.simplemask.reader.formats.timepix import TimepixDataset


def test_table_offers_each_raw_format():
    suffixes = (".h5", ".hdf5", ".hdf")
    assert RAW_SOURCES == (
        RawSource("APS 8-ID-I HDF5", "APS_8IDI", suffixes),
        RawSource("APS 9-ID-D HDF5 (reflection)", "APS_9IDD", suffixes),
        RawSource("APS 8-ID-I IMM", "APS_8IDI", (".imm",)),
        RawSource(
            "APS 8-ID-I Rigaku",
            "APS_8IDI",
            (".bin", *(f".bin.00{i}" for i in range(6)), ".bix"),
        ),
        RawSource(
            "APS 8-ID-I Timepix (optional package)", "APS_8IDI", (".tpx", ".tpx.000")
        ),
        RawSource(
            "TIFF image (enter geometry by hand)", "NativeFiles", (".tif", ".tiff")
        ),
    )


def test_every_source_suffix_dispatches(
    tmp_path, make_imm, make_rigaku, make_rigaku_3m, fake_timepix
):
    frames = np.ones((2, 4, 4), np.uint16)
    stem = make_rigaku_3m()
    fake_timepix(det_size=(4, 4), get_scattering=lambda self, *a: frames[0])
    for source in RAW_SOURCES:
        if source.beamline == "NativeFiles":
            continue
        for suffix in source.suffixes:
            if suffix.startswith(".tpx"):  # no frame count to check
                path = tmp_path / f"scan{suffix}"
                path.write_bytes(b"x")
                assert isinstance(get_format_loader(str(path)), TimepixDataset)
                continue
            if suffix.startswith(".bin."):
                path = stem.removesuffix(".bin") + suffix
            elif suffix == ".imm":
                path = make_imm(frames)
            elif suffix == ".bin":
                path = make_rigaku([(0, 0, 1)])
            elif suffix == ".bix":
                path = make_rigaku([(0, 0, 1)], LAYOUT_BIX, name="a.bix")
            else:
                path = _write_raw_scan(tmp_path / f"scan{suffix}", frames)
            assert get_format_loader(path).frame_count, suffix


def test_every_source_beamline_supported():
    assert {s.beamline for s in RAW_SOURCES} <= set(SUPPORTED_BEAMLINES)


def test_name_filter_lists_every_suffix():
    assert name_filter(RAW_SOURCES[0]) == "APS 8-ID-I HDF5 (*.h5 *.hdf5 *.hdf)"


def test_name_filter_round_trip(monkeypatch):
    extra = RawSource("Synthetic", "SYNTHETIC_BL", (".synth",))
    monkeypatch.setattr(reader, "RAW_SOURCES", (*RAW_SOURCES, extra))
    for source in reader.RAW_SOURCES:
        assert source_for_filter(name_filter(source)) is source


def test_unknown_filter_text_is_rejected():
    with pytest.raises(ValueError, match="All Files"):
        source_for_filter("All Files (*)")
