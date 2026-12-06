"""XpcsFile.load_data reads file metadata through batch_read_fields only.

``XpcsFile.__init__`` calls ``load_data`` before it assigns ``_hdf5_reader``, so a
stub without that attribute models construction and one with it models every later
call (for example ``get_pg_tree``).
"""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from xpcsviewer.fileIO.aps_8idi import key as hdf_key
from xpcsviewer.utils.exceptions import XPCSFileError
from xpcsviewer.xpcs_file import XpcsFile

pytestmark = pytest.mark.unit

STRIDE, AVG = 2, 3
T0, T1 = 0.1, 0.2
START_TIME = "2024-01-01 00:00:00"
TAU = np.array([1.0, 2.0, 4.0])
SAXS_1D = np.array([[1.0, 2.0, 3.0]])
IQP = np.array([[4.0, 5.0, 6.0]])
INT_T = np.array([[7.0, 8.0, 9.0]])
G2 = np.array([[1.5, 1.4], [1.3, 1.2], [1.1, 1.0]])
# one entry below the 1e-6 threshold so correct_g2_err has something to correct
G2_ERR = np.array([[0.1, 0.2], [0.0, 0.4], [0.3, 0.6]])

WRITTEN = {
    "saxs_1d": SAXS_1D,
    "Iqp": IQP,
    "Int_t": INT_T,
    "t0": T0,
    "t1": T1,
    "start_time": START_TIME,
    "tau": TAU,
    "g2": G2,
    "g2_err": G2_ERR,
    "stride_frame": STRIDE,
    "avg_frame": AVG,
}


def _write_h5(path, omit=()):
    with h5py.File(path, "w") as f:
        for field, value in WRITTEN.items():
            if field not in omit:
                f.create_dataset(hdf_key["nexus"][field], data=value)
    return str(path)


class _SignatureAccurateEnhancedReader:
    """Same call signature as HDF5Reader.read_multiple_datasets; must stay unused."""

    def __init__(self):
        self.calls = []

    def read_multiple_datasets(self, file_path, dataset_paths, slice_info=None):
        self.calls.append((file_path, dataset_paths, slice_info))
        raise AssertionError("the enhanced reader must not be used for metadata")


def _stub(fname, *, with_reader):
    stub = SimpleNamespace(
        fname=fname,
        atype="Multitau",
        _cache_prefix="x",
        correct_g2_err=XpcsFile.correct_g2_err,
        qmap={},
    )
    if with_reader:
        stub._hdf5_reader = _SignatureAccurateEnhancedReader()
    return stub


@pytest.fixture
def batch_calls(monkeypatch):
    """Record every batch_read_fields call made by load_data, delegating to it."""
    module = sys.modules[XpcsFile.__module__]
    real = module.batch_read_fields
    calls = []

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "batch_read_fields", spy)
    return calls


@pytest.mark.parametrize("with_reader", [False, True], ids=["construction", "later"])
def test_metadata_is_read_with_one_batch_read(
    tmp_path, batch_calls, caplog, with_reader
):
    fname = _write_h5(tmp_path / "ok.h5")
    stub = _stub(fname, with_reader=with_reader)
    caplog.set_level(logging.DEBUG)

    ret = XpcsFile.load_data(stub)

    assert len(batch_calls) == 1
    args, kwargs = batch_calls[0]
    assert args[0] == fname
    assert set(args[1]) == set(WRITTEN)
    assert args[2:] == ("alias",)
    assert kwargs == {"ftype": "nexus", "use_pool": True}
    if with_reader:
        assert stub._hdf5_reader.calls == []
    assert "enhanced" not in caplog.text.lower()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    # Payload values, per key, against what was written into the file.
    t0 = T0 * STRIDE * AVG
    np.testing.assert_allclose(ret["saxs_1d"], SAXS_1D)
    np.testing.assert_allclose(ret["Iqp"], IQP)
    np.testing.assert_allclose(ret["Int_t"], INT_T)
    np.testing.assert_allclose(ret["tau"], TAU)
    np.testing.assert_allclose(ret["g2"], G2)
    np.testing.assert_allclose(ret["g2_err"], XpcsFile.correct_g2_err(G2_ERR))
    assert ret["t0"] == pytest.approx(t0)
    assert ret["g2_t0"] == pytest.approx(t0)
    np.testing.assert_allclose(ret["t_el"], TAU * t0)
    assert ret["t1"] == pytest.approx(T1)
    assert ret["start_time"] == START_TIME
    assert ret["abs_cross_section_scale"] == 1.0
    assert "stride_frame" not in ret
    assert "avg_frame" not in ret


@pytest.mark.parametrize("with_reader", [False, True], ids=["construction", "later"])
def test_missing_required_field_raises_xpcs_file_error(tmp_path, with_reader):
    fname = _write_h5(tmp_path / "no_g2.h5", omit=("g2",))
    stub = _stub(fname, with_reader=with_reader)

    with pytest.raises(XPCSFileError, match="HDF5 metadata read failed") as exc_info:
        XpcsFile.load_data(stub)

    err = exc_info.value
    assert isinstance(err.__cause__, ValueError)
    assert err.context["error"] == str(err.__cause__)
    assert "g2" in err.context["error"]
    assert "Verify HDF5 file integrity" in err.recovery_suggestions
    if with_reader:
        assert stub._hdf5_reader.calls == []


@pytest.mark.parametrize("with_reader", [False, True], ids=["construction", "later"])
def test_unreadable_file_raises_xpcs_file_error(tmp_path, with_reader):
    stub = _stub(str(tmp_path / "does_not_exist.h5"), with_reader=with_reader)

    with pytest.raises(XPCSFileError, match="Failed to read metadata") as exc_info:
        XpcsFile.load_data(stub)

    assert isinstance(exc_info.value.__cause__, OSError)
    assert "Check file permissions and disk space" in (
        exc_info.value.recovery_suggestions
    )
