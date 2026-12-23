"""Content dispatch of the mask editor's raw files."""

import h5py
import pytest

from xpcsviewer.simplemask.reader.beamlines.xpcs_result import XPCSResultReader
from xpcsviewer.simplemask.reader.file_handler import classify_hdf, get_handler

from .._result_files import make_result_h5


def test_result_file_routes_regardless_of_beamline(result_h5):
    assert isinstance(get_handler("APS_8IDI", result_h5), XPCSResultReader)


def test_regroup_artifact_refused(tmp_path):
    path = make_result_h5(tmp_path)
    with h5py.File(path, "r+") as f:
        f.attrs["xpcsviewer_artifact"] = "g2_regroup"
    with pytest.raises(ValueError, match="artifact"):
        get_handler("APS_8IDI", path)


def test_result_file_refused_for_9idd(result_h5):
    with pytest.raises(ValueError, match="no reflection geometry"):
        get_handler("APS_9IDD", result_h5)


def test_plain_hdf_routes_to_beamline(raw_h5):
    assert type(get_handler("APS_8IDI", raw_h5)).__name__ == "APS8IDIReader"


def test_a_file_that_is_not_hdf5_is_other(tmp_path):
    path = tmp_path / "scan.tif"
    path.write_bytes(b"II*\x00")
    assert classify_hdf(str(path)) == "other"


def test_classify_reads_the_root_attribute_before_the_group(result_h5, raw_h5):
    assert classify_hdf(result_h5) == "result"
    assert classify_hdf(raw_h5) == "other"
    with h5py.File(result_h5, "r+") as f:
        f.attrs["xpcsviewer_artifact"] = "g2_regroup"
    assert classify_hdf(result_h5) == "artifact"


def test_raw_reader_options_do_not_reach_the_result_reader(result_h5):
    handler = get_handler("APS_8IDI", result_h5, data_path="/entry/data/data")
    assert isinstance(handler, XPCSResultReader)
