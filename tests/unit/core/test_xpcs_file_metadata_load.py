"""XpcsFile.load_data reads file metadata through batch_read_fields only.

``XpcsFile.__init__`` calls ``load_data`` before it assigns ``_hdf5_reader``, so a
stub without that attribute models construction and one with it models every later
call (for example ``get_pg_tree``).
"""

from __future__ import annotations

import logging
import re
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from xpcsviewer.fileIO.aps_8idi import key as hdf_key
from xpcsviewer.fileIO.hdf_reader import clear_connection_pool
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
    assert kwargs == {
        "ftype": "nexus",
        "use_pool": True,
        "optional": ["t1", "start_time", "c2_stride_frame", "c2_avg_frame"],
    }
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


# ---------------------------------------------------------------------------
# Optional fields (t1, start_time, C2 stride/avg) and the C2 time step.
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_pool():
    clear_connection_pool()
    yield
    clear_connection_pool()


def _write_twotime(path, *, t0=T0, stride=STRIDE, avg=AVG, omit=()):
    values = {
        "saxs_1d": SAXS_1D,
        "Iqp": IQP,
        "Int_t": INT_T,
        "t0": t0,
        "t1": T1,
        "start_time": START_TIME,
        "c2_g2": G2,
        "c2_g2_segments": G2,
        "c2_processed_bins": np.array([1, 2]),
        "c2_stride_frame": stride,
        "c2_avg_frame": avg,
    }
    with h5py.File(path, "w") as f:
        for field, value in values.items():
            if field not in omit:
                f.create_dataset(hdf_key["nexus"][field], data=value)
    return str(path)


def _twotime_stub(fname):
    stub = _stub(fname, with_reader=False)
    stub.atype = "Twotime"
    return stub


def _load_warnings(caplog):
    name = sys.modules[XpcsFile.__module__].logger.name
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == name and r.levelno == logging.WARNING
    ]


def test_file_without_t1_and_start_time_loads(tmp_path, clean_pool):
    fname = _write_h5(tmp_path / "no_t1.h5", omit=("t1", "start_time"))

    ret = XpcsFile.load_data(_stub(fname, with_reader=False))

    assert ret["t1"] is None
    assert ret["start_time"] is None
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


@pytest.mark.parametrize(
    ("omit", "factor"),
    [
        ((), STRIDE * AVG),
        (("c2_stride_frame",), AVG),
        (("c2_avg_frame",), STRIDE),
        (("c2_stride_frame", "c2_avg_frame"), 1),
    ],
    ids=["both", "no-stride", "no-avg", "neither"],
)
def test_twotime_stride_and_avg_permutations(
    tmp_path, clean_pool, caplog, omit, factor
):
    fname = _write_twotime(tmp_path / f"tt_{len(omit)}_{'_'.join(omit)}.h5", omit=omit)
    caplog.set_level(logging.WARNING)

    ret = XpcsFile.load_data(_twotime_stub(fname))

    assert ret["c2_t0"] == pytest.approx(T0 * factor)
    assert "c2_stride_frame" not in ret
    assert "c2_avg_frame" not in ret
    warnings = _load_warnings(caplog)
    assert len(warnings) == len(omit)
    for field in omit:
        assert any(field in w and fname in w for w in warnings), warnings


def test_c2_time_step_is_a_hashable_float(tmp_path, clean_pool):
    fname = _write_twotime(tmp_path / "tt.h5", t0=0.125, stride=np.array([2]), avg=3)

    c2_t0 = XpcsFile.load_data(_twotime_stub(fname))["c2_t0"]

    assert isinstance(c2_t0, float)
    assert c2_t0 == 0.75
    hash(c2_t0)


def test_stored_zero_stride_is_not_replaced_by_one(tmp_path, clean_pool):
    fname = _write_twotime(tmp_path / "tt.h5", stride=0)

    c2_t0 = XpcsFile.load_data(_twotime_stub(fname))["c2_t0"]

    assert c2_t0 == 0.0
    assert isinstance(c2_t0, float)


@pytest.mark.parametrize(
    "stride", [np.array([2, 3]), np.array([])], ids=["two", "empty"]
)
def test_multi_element_or_empty_stride_is_rejected(tmp_path, clean_pool, stride):
    fname = _write_twotime(tmp_path / f"tt_{stride.size}.h5", stride=stride)

    with pytest.raises(XPCSFileError, match=re.escape(fname)) as excinfo:
        XpcsFile.load_data(_twotime_stub(fname))

    assert excinfo.value.context["file_path"] == fname


@pytest.mark.parametrize(
    ("kwargs", "case"),
    [
        ({"stride": "2"}, "text-stride"),
        ({"stride": b"2"}, "bytes-stride"),
        ({"stride": h5py.Empty("f8")}, "null-stride"),
        ({"avg": h5py.Empty("f8")}, "null-avg"),
        ({"stride": np.array([2.0, 3.0]), "avg": np.array([1.0, 2.0, 3.0])}, "2-vs-3"),
        ({"t0": np.nan}, "nan-t0"),
        ({"t0": np.inf}, "inf-t0"),
        ({"stride": np.inf}, "inf-stride"),
        ({"stride": np.nan}, "nan-stride"),
        # an integer t0 turns "int * str" into string repetition, not an error
        ({"t0": np.int64(3), "stride": "2", "avg": 1}, "int-t0-text-stride"),
        ({"t0": np.int64(3), "stride": b"2", "avg": 1}, "int-t0-bytes-stride"),
        (
            {"t0": np.int64(1), "avg": "5", "omit": ("c2_stride_frame",)},
            "int-t0-text-avg-no-stride",
        ),
        ({"t0": np.int64(1), "avg": b"5", "omit": ("c2_stride_frame",)}, "int-bytes"),
        ({"t0": np.int64(3), "avg": "2"}, "int-t0-text-avg"),
        ({"t0": h5py.Empty("f8")}, "null-t0"),
        ({"stride": True}, "bool-stride"),
        ({"avg": True}, "bool-avg"),
    ],
    ids=lambda v: "" if isinstance(v, dict) else v,
)
def test_malformed_or_non_finite_c2_time_step_is_an_xpcs_file_error(
    tmp_path, clean_pool, kwargs, case
):
    fname = _write_twotime(tmp_path / f"tt_{case}.h5", **kwargs)

    with pytest.raises(XPCSFileError, match=re.escape(fname)) as excinfo:
        XpcsFile.load_data(_twotime_stub(fname))

    assert excinfo.value.context["file_path"] == fname


def test_integer_t0_with_numeric_factors_is_their_product(tmp_path, clean_pool):
    fname = _write_twotime(tmp_path / "tt_int.h5", t0=np.int64(3), stride=2, avg=3)

    c2_t0 = XpcsFile.load_data(_twotime_stub(fname))["c2_t0"]

    assert c2_t0 == 18.0
    assert isinstance(c2_t0, float)


def test_malformed_c2_time_step_keeps_its_cause(tmp_path, clean_pool):
    # mismatched stride/average shapes fail in the multiplication itself
    fname = _write_twotime(
        tmp_path / "tt_cause.h5", stride=np.array([2.0, 3.0]), avg=np.ones(3)
    )

    with pytest.raises(XPCSFileError, match="is malformed") as excinfo:
        XpcsFile.load_data(_twotime_stub(fname))

    assert isinstance(excinfo.value.__cause__, ValueError)
    assert excinfo.value.context["error"] == str(excinfo.value.__cause__)


def test_get_twotime_c2_passes_the_c2_time_step(monkeypatch):
    module = sys.modules[XpcsFile.__module__]
    calls = []
    result = object()

    def recorder(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    monkeypatch.setattr(module, "get_single_c2_from_hdf", recorder)
    monkeypatch.setattr(
        module.MemoryMonitor, "is_memory_pressure_high", lambda *a, **k: False
    )
    stub = SimpleNamespace(
        fname="c2.h5",
        t0=1.0,
        c2_t0=8.0,
        c2_processed_bins=np.array([1, 2]),
        c2_kwargs=None,
        c2_all_data=None,
    )

    assert XpcsFile.get_twotime_c2(stub, selection=0) is result

    assert len(calls) == 1
    assert calls[0][1]["t0"] == 8.0
