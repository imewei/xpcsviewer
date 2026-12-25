"""The raw-source table behind the mask editor's file picker."""

import pytest

from xpcsviewer.simplemask import reader
from xpcsviewer.simplemask.reader import (
    RAW_SOURCES,
    RawSource,
    name_filter,
    source_for_filter,
)


def test_table_offers_both_aps_beamlines():
    suffixes = (".h5", ".hdf5", ".hdf")
    assert RAW_SOURCES == (
        RawSource("APS 8-ID-I HDF5", "APS_8IDI", suffixes),
        RawSource("APS 9-ID-D HDF5 (reflection)", "APS_9IDD", suffixes),
    )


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
