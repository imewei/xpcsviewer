"""Unit tests for HDF5 reader module.

This module provides comprehensive unit tests for the HDF5 reader,
covering connection pooling, batch reading, and metadata operations.
"""

import os
import threading
from unittest.mock import Mock, patch

import h5py
import numpy as np
import pytest

from xpcsviewer.fileIO.aps_8idi import key as hdf_key
from xpcsviewer.fileIO.hdf_reader import (
    ConnectionStats,
    HDF5ConnectionPool,
    PooledConnection,
    batch_read_fields,
    clear_connection_pool,
    get,
    get_analysis_type,
)


class TestPooledConnection:
    """Test suite for PooledConnection class."""

    def test_init(self):
        """Test PooledConnection initialization."""
        mock_file = Mock()
        file_path = "/test/path/file.hdf"

        with patch("time.time", return_value=1000.0):
            conn = PooledConnection(mock_file, file_path)

        assert conn.file_handle is mock_file
        assert conn.file_path == file_path
        assert conn.created_at == 1000.0
        assert conn.last_accessed == 1000.0
        assert conn.access_count == 0
        assert conn.is_healthy is True
        assert hasattr(conn, "lock")
        assert isinstance(conn.lock, type(threading.RLock()))

    def test_touch(self):
        """Test touch method updates access info."""
        mock_file = Mock()
        conn = PooledConnection(mock_file, "/test/file.hdf")

        initial_access_count = conn.access_count

        with patch("time.time", return_value=2000.0):
            conn.touch()

        assert conn.access_count == initial_access_count + 1
        assert conn.last_accessed == 2000.0

    def test_check_health_success(self):
        """Test successful health check."""
        mock_file = Mock()
        mock_file.filename = "/test/file.hdf"

        with patch("os.path.exists", return_value=True):
            conn = PooledConnection(mock_file, "/test/file.hdf")
            result = conn.check_health()

        assert result is True
        assert conn.is_healthy is True

    def test_check_health_file_not_exists(self):
        """Test health check when file doesn't exist."""
        mock_file = Mock()
        mock_file.filename = "/test/file.hdf"

        with patch("os.path.exists", return_value=False):
            conn = PooledConnection(mock_file, "/test/file.hdf")
            result = conn.check_health()

        assert result is False
        assert conn.is_healthy is False

    def test_check_health_file_handle_error(self):
        """Test health check when file handle raises error."""
        mock_file = Mock()
        mock_file.filename = Mock(side_effect=ValueError("File closed"))

        conn = PooledConnection(mock_file, "/test/file.hdf")
        result = conn.check_health()

        assert result is False
        assert conn.is_healthy is False

    def test_close_success(self):
        """Test successful connection close."""
        mock_file = Mock()
        conn = PooledConnection(mock_file, "/test/file.hdf")

        conn.close()

        mock_file.close.assert_called_once()
        assert conn.is_healthy is False

    def test_close_with_exception(self):
        """Test connection close handles exceptions."""
        mock_file = Mock()
        mock_file.close.side_effect = Exception("Close error")

        conn = PooledConnection(mock_file, "/test/file.hdf")

        # Should not raise exception
        conn.close()

        mock_file.close.assert_called_once()
        assert conn.is_healthy is False

    def test_close_without_close_method(self):
        """Test connection close when file handle lacks close method."""
        mock_file = Mock()
        del mock_file.close  # Remove close method

        conn = PooledConnection(mock_file, "/test/file.hdf")

        # Should not raise exception
        conn.close()

        assert conn.is_healthy is False


class TestConnectionStats:
    """Test suite for ConnectionStats class."""

    def test_init(self):
        """Test ConnectionStats initialization."""
        with patch("time.time", return_value=5000.0):
            stats = ConnectionStats()

        assert stats.total_connections_created == 0
        assert stats.total_connections_reused == 0
        assert stats.total_connections_evicted == 0
        assert stats.total_health_checks == 0
        assert stats.failed_health_checks == 0
        assert stats.cache_hits == 0
        assert stats.cache_misses == 0
        assert stats.io_time_seconds == 0.0
        assert stats.start_time == 5000.0
        assert hasattr(stats, "_lock")

    def test_record_connection_created(self):
        """Test recording connection creation."""
        stats = ConnectionStats()

        stats.record_connection_created()
        assert stats.total_connections_created == 1

        stats.record_connection_created()
        assert stats.total_connections_created == 2

    def test_record_connection_reused(self):
        """Test recording connection reuse."""
        stats = ConnectionStats()

        stats.record_connection_reused()
        assert stats.total_connections_reused == 1
        assert stats.cache_hits == 1

    def test_record_connection_evicted(self):
        """Test recording connection eviction."""
        stats = ConnectionStats()

        stats.record_connection_evicted()
        assert stats.total_connections_evicted == 1

    def test_record_health_check_success(self):
        """Test recording successful health check."""
        stats = ConnectionStats()

        stats.record_health_check(True)
        assert stats.total_health_checks == 1
        assert stats.failed_health_checks == 0

    def test_record_health_check_failure(self):
        """Test recording failed health check."""
        stats = ConnectionStats()

        stats.record_health_check(False)
        assert stats.total_health_checks == 1
        assert stats.failed_health_checks == 1

    def test_record_cache_miss(self):
        """Test recording cache miss."""
        stats = ConnectionStats()

        stats.record_cache_miss()
        assert stats.cache_misses == 1

    def test_record_io_time(self):
        """Test recording I/O time."""
        stats = ConnectionStats()

        stats.record_io_time(0.5)
        assert stats.io_time_seconds == 0.5

        stats.record_io_time(0.3)
        assert stats.io_time_seconds == 0.8

    def test_get_stats_empty(self):
        """Test getting stats with no operations."""
        with patch("time.time", side_effect=[1000.0, 1010.0]):
            stats = ConnectionStats()  # Created at t=1000
            result = stats.get_stats()  # Called at t=1010

        expected = {
            "uptime_seconds": 10.0,
            "total_connections_created": 0,
            "total_connections_reused": 0,
            "total_connections_evicted": 0,
            "cache_hit_ratio": 0.0,
            "cache_hits": 0,
            "cache_misses": 0,
            "health_checks_performed": 0,
            "health_check_failure_rate": 0.0,
            "total_io_time_seconds": 0.0,
            "average_io_time_ms": 0.0,
        }

        assert result == expected

    def test_get_stats_with_operations(self):
        """Test getting stats with recorded operations."""
        stats = ConnectionStats()

        # Record some operations
        stats.record_connection_created()
        stats.record_connection_reused()
        stats.record_cache_miss()
        stats.record_health_check(True)
        stats.record_health_check(False)
        stats.record_io_time(0.1)
        stats.record_io_time(0.2)

        with patch("time.time", return_value=stats.start_time + 5.0):
            result = stats.get_stats()

        assert result["uptime_seconds"] == 5.0
        assert result["total_connections_created"] == 1
        assert result["total_connections_reused"] == 1
        assert result["cache_hit_ratio"] == 0.5  # 1 hit, 1 miss
        assert result["health_check_failure_rate"] == 0.5  # 1 failure, 2 total
        assert abs(result["total_io_time_seconds"] - 0.3) < 1e-10
        assert abs(result["average_io_time_ms"] - 150.0) < 1e-10  # 0.3s / 2 ops * 1000


class TestHDF5ConnectionPoolInit:
    """Test suite for HDF5ConnectionPool initialization."""

    def test_init_default_params(self):
        """Test HDF5ConnectionPool initialization with default parameters."""
        pool = HDF5ConnectionPool()

        assert pool.max_pool_size == 20
        assert pool.health_check_interval == 300.0
        assert pool.enable_memory_pressure_adaptation
        assert isinstance(pool._pool, dict)
        assert isinstance(pool.stats, ConnectionStats)
        assert hasattr(pool, "_pool_lock")
        assert hasattr(pool, "_file_locks")
        # Check that the object was properly initialized
        assert hasattr(pool, "enable_memory_pressure_adaptation")

    def test_init_custom_params(self):
        """Test HDF5ConnectionPool initialization with custom parameters."""
        pool = HDF5ConnectionPool(
            max_pool_size=5,
            health_check_interval=120.0,
            enable_memory_pressure_adaptation=False,
        )

        assert pool.max_pool_size == 5
        assert pool.health_check_interval == 120.0
        assert not pool.enable_memory_pressure_adaptation


class TestHDF5ConnectionPoolBasicOperations:
    """Test suite for HDF5ConnectionPool basic operations."""

    @patch("h5py.File")
    def test_get_connection_new(self, mock_h5py_file):
        """Test getting new connection."""
        mock_file = Mock()
        mock_h5py_file.return_value = mock_file

        pool = HDF5ConnectionPool()

        with patch("os.path.exists", return_value=True):
            with pool.get_connection("/test/file.hdf") as result:
                assert result is mock_file

        # Check that connection was added to pool (path is normalized)
        normalized_path = os.path.abspath("/test/file.hdf")
        assert normalized_path in pool._pool
        mock_h5py_file.assert_called_once_with(normalized_path, "r")

    @patch("h5py.File")
    def test_get_connection_cached(self, mock_h5py_file):
        """Test getting cached connection."""
        mock_file = Mock()
        mock_h5py_file.return_value = mock_file

        pool = HDF5ConnectionPool()

        with patch("os.path.exists", return_value=True):
            # First call creates connection
            with pool.get_connection("/test/file.hdf") as result1:
                # Connection should be created and added to pool
                assert result1 is mock_file

            # Second call should reuse connection
            with pool.get_connection("/test/file.hdf") as result2:
                assert result2 is mock_file

        # Only one h5py.File call should be made (connection reused)
        assert mock_h5py_file.call_count == 1

    def test_get_connection_file_not_exists(self):
        """Test getting connection for non-existent file."""
        pool = HDF5ConnectionPool()

        with patch("os.path.exists", return_value=False):
            with pytest.raises(FileNotFoundError):
                with pool.get_connection("/nonexistent/file.hdf"):
                    pass

    @patch("h5py.File")
    def test_get_connection_h5py_error(self, mock_h5py_file):
        """Test getting connection when h5py raises error."""
        mock_h5py_file.side_effect = OSError("Cannot open file")

        pool = HDF5ConnectionPool()

        with patch("os.path.exists", return_value=True), pytest.raises(OSError):
            with pool.get_connection("/test/file.hdf"):
                pass

    def test_clear_pool_existing(self):
        """Test clearing pool with existing connections."""
        pool = HDF5ConnectionPool()
        mock_conn = Mock()
        pool._pool["/test/file.hdf"] = mock_conn

        pool.clear_pool()

        mock_conn.close.assert_called_once()
        assert len(pool._pool) == 0

    def test_clear_pool_empty(self):
        """Test clearing empty pool."""
        pool = HDF5ConnectionPool()

        # Should not raise any errors
        pool.clear_pool()

        assert len(pool._pool) == 0

    def test_clear_all_connections(self):
        """Test clearing all connections using clear_pool."""
        pool = HDF5ConnectionPool()

        # Add mock connections
        mock_conn1 = Mock()
        mock_conn2 = Mock()
        pool._pool["/test/file1.hdf"] = mock_conn1
        pool._pool["/test/file2.hdf"] = mock_conn2

        pool.clear_pool()

        assert len(pool._pool) == 0
        mock_conn1.close.assert_called_once()
        mock_conn2.close.assert_called_once()


class TestHDF5ConnectionPoolHealthManagement:
    """Test suite for HDF5ConnectionPool health management."""

    @patch("time.time")
    def test_should_check_health_interval_not_reached(self, mock_time):
        """Test health check interval timing."""
        pool = HDF5ConnectionPool(health_check_interval=60)
        pool._last_cleanup = 1000.0
        mock_time.return_value = 1030.0  # 30 seconds later

        # Test the internal logic - check if cleanup is needed
        current_time = mock_time.return_value
        time_since_cleanup = current_time - pool._last_cleanup
        result = time_since_cleanup >= pool.health_check_interval
        assert result is False

    @patch("time.time")
    def test_should_check_health_interval_reached(self, mock_time):
        """Test health check when interval is reached."""
        pool = HDF5ConnectionPool(health_check_interval=60)
        pool._last_cleanup = 1000.0
        mock_time.return_value = 1070.0  # 70 seconds later

        # Test the internal logic - check if cleanup is needed
        current_time = mock_time.return_value
        time_since_cleanup = current_time - pool._last_cleanup
        result = time_since_cleanup >= pool.health_check_interval
        assert result is True

    @patch("time.time")
    def test_cleanup_unhealthy_connections(self, mock_time):
        """Test cleanup of unhealthy connections."""
        # Set current time
        mock_time.return_value = 2000.0
        pool = HDF5ConnectionPool()

        # Add healthy and unhealthy connections with recent created_at
        healthy_conn = Mock()
        healthy_conn.check_health.return_value = True
        healthy_conn.created_at = 1950.0  # 50 seconds old, less than 300s interval

        unhealthy_conn = Mock()
        unhealthy_conn.check_health.return_value = False
        unhealthy_conn.created_at = 1950.0  # 50 seconds old, less than 300s interval

        pool._pool["/healthy.hdf"] = healthy_conn
        pool._pool["/unhealthy.hdf"] = unhealthy_conn

        # Force health check which should remove unhealthy connections
        pool.force_health_check()

        # Healthy connection should remain
        assert "/healthy.hdf" in pool._pool

        # Unhealthy connection should be removed and closed
        assert "/unhealthy.hdf" not in pool._pool
        unhealthy_conn.close.assert_called_once()

    @patch("time.time")
    def test_cleanup_aged_connections(self, mock_time):
        """Test cleanup of aged connections."""
        pool = HDF5ConnectionPool(health_check_interval=300.0)

        # Current time
        mock_time.return_value = 2000.0

        # Add old and new connections
        old_conn = Mock()
        old_conn.created_at = 1500.0  # 500 seconds old
        old_conn.check_health.return_value = True

        new_conn = Mock()
        new_conn.created_at = 1900.0  # 100 seconds old
        new_conn.check_health.return_value = True

        pool._pool["/old.hdf"] = old_conn
        pool._pool["/new.hdf"] = new_conn

        # Force health check which should remove aged connections
        pool.force_health_check()

        # New connection should remain
        assert "/new.hdf" in pool._pool

        # Old connection should be removed and closed
        assert "/old.hdf" not in pool._pool
        old_conn.close.assert_called_once()


class TestGetFunction:
    """Test suite for get() function."""

    @patch("xpcsviewer.fileIO.hdf_reader._connection_pool")
    def test_get_simple_field(self, mock_pool):
        """Test getting simple field from HDF5 file."""
        # Setup mocks for context manager
        mock_file = Mock()
        mock_dataset = Mock()
        mock_dataset.__getitem__ = Mock(return_value=np.array([1, 2, 3]))
        mock_dataset_result = Mock()
        mock_dataset_result.__getitem__ = Mock(return_value=np.array([1, 2, 3]))
        mock_file.get = Mock(return_value=mock_dataset_result)
        mock_file.__getitem__ = Mock(return_value=mock_dataset)
        # Fix the __contains__ method that was causing the hang
        mock_file.__contains__ = Mock(return_value=True)

        mock_context = Mock()
        mock_context.__enter__ = Mock(return_value=mock_file)
        mock_context.__exit__ = Mock(return_value=None)
        mock_pool.get_connection.return_value = mock_context

        # Test get function
        result = get("/test/file.hdf", ["test_field"])["test_field"]

        np.testing.assert_array_equal(result, [1, 2, 3])
        mock_pool.get_connection.assert_called_once_with("/test/file.hdf", "r")
        mock_file.get.assert_called_once_with("test_field")

    @patch("xpcsviewer.fileIO.hdf_reader._connection_pool")
    def test_get_with_slice(self, mock_pool):
        """Test getting field with slice."""
        # Setup mocks for context manager
        mock_file = Mock()
        mock_dataset = Mock()
        mock_dataset.__getitem__ = Mock(return_value=np.array([2, 3]))
        mock_dataset_result = Mock()
        mock_dataset_result.__getitem__ = Mock(return_value=np.array([2, 3]))
        mock_file.get = Mock(return_value=mock_dataset_result)
        mock_file.__getitem__ = Mock(return_value=mock_dataset)
        # Fix the __contains__ method that was causing the hang
        mock_file.__contains__ = Mock(return_value=True)

        mock_context = Mock()
        mock_context.__enter__ = Mock(return_value=mock_file)
        mock_context.__exit__ = Mock(return_value=None)
        mock_pool.get_connection.return_value = mock_context

        # Test get function with slice
        result = get("/test/file.hdf", ["test_field"], mode="raw")

        np.testing.assert_array_equal(result["test_field"], [2, 3])
        mock_file.get.assert_called_once_with("test_field")


class TestGetAnalysisType:
    """Test suite for get_analysis_type() function."""

    @patch("xpcsviewer.fileIO.hdf_reader._connection_pool")
    def test_get_analysis_type_success(self, mock_pool):
        """Test successful analysis type retrieval."""
        mock_connection = Mock()
        mock_connection.__enter__ = Mock(
            return_value={
                "/xpcs/multitau/normalized_g2": Mock(),
                "/xpcs/twotime/correlation_map": Mock(),
            }
        )
        mock_connection.__exit__ = Mock(return_value=None)
        mock_pool.get_connection.return_value = mock_connection

        result = get_analysis_type("/test/file.hdf")

        assert "Multitau" in result
        assert "Twotime" in result

    @patch("xpcsviewer.fileIO.hdf_reader._connection_pool")
    def test_get_analysis_type_exception(self, mock_pool):
        """Test analysis type retrieval with exception."""
        mock_connection = Mock()
        mock_connection.__enter__ = Mock(
            return_value={}
        )  # Empty file, no analysis type
        mock_connection.__exit__ = Mock(return_value=None)
        mock_pool.get_connection.return_value = mock_connection

        with pytest.raises(ValueError, match="No analysis type found"):
            get_analysis_type("/test/file.hdf")


class TestBatchReadFields:
    """Test suite for batch_read_fields() function."""

    @patch("xpcsviewer.fileIO.hdf_reader.get")
    @patch("xpcsviewer.fileIO.hdf_reader.hdf_key")
    def test_batch_read_fields_basic(self, mock_hdf_key, mock_get):
        """Test basic batch reading of fields."""
        # Setup mocks
        mock_hdf_key.return_value = {
            "field1": "path/to/field1",
            "field2": "path/to/field2",
        }
        mock_get.return_value = {
            "field1": np.array([1, 2, 3]),
            "field2": np.array([4, 5, 6]),
        }

        result = batch_read_fields(
            "/test/file.hdf", ["field1", "field2"], use_pool=False
        )

        expected = {"field1": np.array([1, 2, 3]), "field2": np.array([4, 5, 6])}

        assert set(result.keys()) == set(expected.keys())
        np.testing.assert_array_equal(result["field1"], expected["field1"])
        np.testing.assert_array_equal(result["field2"], expected["field2"])

    @patch("xpcsviewer.fileIO.hdf_reader.get")
    @patch("xpcsviewer.fileIO.hdf_reader.hdf_key")
    def test_batch_read_fields_missing_field(self, mock_hdf_key, mock_get):
        """Test batch reading with missing field."""
        mock_hdf_key.return_value = {
            "field1": "path/to/field1",
            "field2": "path/to/field2",
        }
        mock_get.side_effect = KeyError("Field not found")

        # Should raise exception for missing field
        with pytest.raises(KeyError):
            batch_read_fields("/test/file.hdf", ["field1", "field2"], use_pool=False)


class TestThreadSafety:
    """Test suite for thread safety."""

    @patch("h5py.File")
    def test_concurrent_access(self, mock_h5py_file):
        """Test concurrent access to connection pool."""
        mock_file = Mock()
        mock_h5py_file.return_value = mock_file

        pool = HDF5ConnectionPool()
        results = []
        errors = []

        def get_connection():
            try:
                with patch("os.path.exists", return_value=True):
                    with pool.get_connection("/test/file.hdf") as conn:
                        results.append(conn)
            except Exception as e:
                errors.append(e)

        # Create multiple threads
        threads = [threading.Thread(target=get_connection) for _ in range(5)]

        # Start all threads
        for thread in threads:
            thread.start()

        # Wait for completion
        for thread in threads:
            thread.join()

        # All threads should succeed and get the same connection
        assert len(errors) == 0
        assert len(results) == 5
        assert all(conn is mock_file for conn in results)
        # Verify connection was cached
        assert len(pool._pool) == 1
        # Connection pool normalizes paths with abspath, so check the normalized version
        expected_path = os.path.abspath("/test/file.hdf")
        assert expected_path in pool._pool


@pytest.mark.parametrize(
    "max_pool_size,expected_behavior",
    [
        (1, "single_connection"),
        (5, "multiple_connections"),
        (0, "no_limit"),
    ],
)
def test_connection_pool_limits(max_pool_size, expected_behavior):
    """Test connection pool with different size limits."""
    pool = HDF5ConnectionPool(max_pool_size=max_pool_size)

    assert pool.max_pool_size == max_pool_size

    if expected_behavior == "single_connection":
        assert pool.max_pool_size == 1
    elif expected_behavior == "multiple_connections":
        assert pool.max_pool_size == 5
    elif expected_behavior == "no_limit":
        assert pool.max_pool_size == 0


class TestEdgeCases:
    """Test suite for edge cases and error conditions."""

    def test_connection_pool_with_zero_health_interval(self):
        """Test connection pool with zero health check interval."""
        pool = HDF5ConnectionPool(health_check_interval=0.0)
        assert pool.health_check_interval == 0.0

    def test_connection_pool_negative_health_interval(self):
        """Test connection pool with negative health check interval."""
        pool = HDF5ConnectionPool(health_check_interval=-1)
        assert pool.health_check_interval == -1

    @patch("h5py.File")
    def test_get_analysis_type_bytes_handling(self, mock_h5py_file):
        """Test analysis type handling of bytes vs string."""
        # Create mock file with Twotime analysis
        mock_file = Mock()
        mock_file.__enter__ = Mock(return_value=mock_file)
        mock_file.__exit__ = Mock(return_value=False)
        mock_file.__contains__ = Mock(
            side_effect=lambda key: key == "/xpcs/twotime/correlation_map"
        )
        mock_h5py_file.return_value = mock_file

        result = get_analysis_type("/test/file.hdf", use_pool=False)
        assert result == ("Twotime",)

        # Test with Multitau analysis
        mock_file.__contains__ = Mock(
            side_effect=lambda key: key == "/xpcs/multitau/normalized_g2"
        )
        result = get_analysis_type("/test/file.hdf", use_pool=False)
        assert result == ("Multitau",)


# ---------------------------------------------------------------------------
# Optional fields: an absent optional field reads as None; anything else fails.
# ---------------------------------------------------------------------------


def _h5(path, build=None):
    with h5py.File(path, "w") as f:
        f["/a/x"] = 1.5
        f["/a/s"] = b"text"
        f.create_group("/a/grp")
        if build is not None:
            build(f, path)
    return str(path)


def _with_dangling_soft_parent(f, _path):
    f["/dang"] = h5py.SoftLink("/nope")


def _with_removed_external_parent(f, path):
    target = f"{path}.ext.h5"
    with h5py.File(target, "w") as ext:
        ext["/g/y"] = 2.0
    f["/ext"] = h5py.ExternalLink(target, "/g")
    os.remove(target)


def _with_working_links(f, path):
    target = f"{path}.ext.h5"
    with h5py.File(target, "w") as ext:
        ext["/g/y"] = 2.0
    f["/ext"] = h5py.ExternalLink(target, "/g")
    f["/soft"] = h5py.SoftLink("/a")
    f["/a/dleaf"] = h5py.SoftLink("/nope")


BROKEN_PARENTS = [
    pytest.param(_with_dangling_soft_parent, "/dang/x", id="dangling-soft-parent"),
    pytest.param(_with_removed_external_parent, "/ext/y", id="removed-external-parent"),
    pytest.param(None, "/a/x/y", id="dataset-intermediate"),
]


def test_get_returns_none_for_a_missing_optional_field(tmp_path, clean_pool):
    fname = _h5(tmp_path / "f.h5")
    fields = ["/a/x", "/a/missing", "/nope/deep/missing"]
    ret = get(fname, fields, optional=["/a/missing", "/nope/deep/missing"])
    assert ret == {"/a/x": 1.5, "/a/missing": None, "/nope/deep/missing": None}


def test_get_still_raises_for_a_missing_required_field(tmp_path, clean_pool):
    fname = _h5(tmp_path / "f.h5")
    with pytest.raises(ValueError, match="/a/missing"):
        get(fname, ["/a/x", "/a/missing"], optional=["/a/other"])


def test_get_list_mode_keeps_positions_with_none(tmp_path, clean_pool):
    fname = _h5(tmp_path / "f.h5")
    ret = get(
        fname, ["/a/missing", "/a/x", "/a/s"], ret_type="list", optional=["/a/missing"]
    )
    assert ret == [None, 1.5, "text"]


def test_get_raises_for_a_present_but_unreadable_optional_field(tmp_path, clean_pool):
    fname = _h5(tmp_path / "f.h5")
    with pytest.raises(ValueError, match="/a/grp"):
        get(fname, ["/a/grp"], optional=["/a/grp"])


@pytest.mark.parametrize(("build", "path"), BROKEN_PARENTS)
def test_get_raises_when_a_parent_link_is_broken(tmp_path, clean_pool, build, path):
    fname = _h5(tmp_path / "f.h5", build)
    with pytest.raises(ValueError, match=path):
        get(fname, [path], optional=[path])


def test_get_reads_through_working_links(tmp_path, clean_pool):
    fname = _h5(tmp_path / "f.h5", _with_working_links)
    fields = ["/soft/x", "/ext/y", "/ext/missing", "/soft/missing"]
    ret = get(fname, fields, optional=["/ext/missing", "/soft/missing"])
    assert ret == {
        "/soft/x": 1.5,
        "/ext/y": 2.0,
        "/ext/missing": None,
        "/soft/missing": None,
    }


@pytest.mark.parametrize("use_pool", [True, False], ids=["pooled", "direct"])
class TestBatchReadFieldsOptional:
    def test_missing_optional_is_none_and_order_is_kept(
        self, tmp_path, clean_pool, use_pool
    ):
        fname = _h5(tmp_path / "f.h5")
        fields = ["/a/s", "/a/missing", "/a/x"]
        ret = batch_read_fields(
            fname, fields, use_pool=use_pool, optional=["/a/missing"]
        )
        assert list(ret) == fields
        assert ret == {"/a/s": "text", "/a/missing": None, "/a/x": 1.5}

    def test_missing_required_raises(self, tmp_path, clean_pool, use_pool):
        fname = _h5(tmp_path / "f.h5")
        with pytest.raises(ValueError, match="/a/missing"):
            batch_read_fields(
                fname, ["/a/x", "/a/missing"], use_pool=use_pool, optional=["/a/other"]
            )

    def test_present_but_unreadable_optional_raises(
        self, tmp_path, clean_pool, use_pool
    ):
        fname = _h5(tmp_path / "f.h5")
        with pytest.raises(ValueError, match="/a/grp"):
            batch_read_fields(
                fname, ["/a/x", "/a/grp"], use_pool=use_pool, optional=["/a/grp"]
            )

    @pytest.mark.parametrize(("build", "path"), BROKEN_PARENTS)
    def test_optional_behind_a_broken_parent_raises(
        self, tmp_path, clean_pool, use_pool, build, path
    ):
        fname = _h5(tmp_path / "f.h5", build)
        clear_connection_pool()
        with pytest.raises(ValueError, match=path):
            batch_read_fields(fname, ["/a/x", path], use_pool=use_pool, optional=[path])

    def test_working_links_read_and_missing_child_is_none(
        self, tmp_path, clean_pool, use_pool
    ):
        fname = _h5(tmp_path / "f.h5", _with_working_links)
        clear_connection_pool()
        fields = ["/soft/x", "/ext/y", "/ext/missing", "/soft/missing"]
        ret = batch_read_fields(
            fname, fields, use_pool=use_pool, optional=["/ext/missing", "/soft/missing"]
        )
        assert ret == {
            "/soft/x": 1.5,
            "/ext/y": 2.0,
            "/ext/missing": None,
            "/soft/missing": None,
        }

    def test_broken_leaf_link_raises(self, tmp_path, clean_pool, use_pool):
        fname = _h5(tmp_path / "f.h5", _with_working_links)
        clear_connection_pool()
        with pytest.raises(ValueError, match="not readable: /a/dleaf:/a/dleaf"):
            batch_read_fields(
                fname, ["/a/dleaf"], use_pool=use_pool, optional=["/a/dleaf"]
            )

    def test_optional_given_as_a_generator(self, tmp_path, clean_pool, use_pool):
        fname = _h5(tmp_path / "f.h5")
        fields = ["/a/m1", "/a/x", "/a/m2"]
        ret = batch_read_fields(
            fname, fields, use_pool=use_pool, optional=(p for p in ["/a/m1", "/a/m2"])
        )
        assert ret == {"/a/m1": None, "/a/x": 1.5, "/a/m2": None}


def test_cached_optional_read_cannot_make_a_required_field_none(tmp_path, clean_pool):
    fname = _h5(tmp_path / "f.h5")
    fields = ["/a/x", "/a/missing"]
    assert batch_read_fields(fname, fields, optional=["/a/missing"]) == {
        "/a/x": 1.5,
        "/a/missing": None,
    }
    # same file, same field set: the pooled batch read is served from its cache
    with pytest.raises(ValueError, match="/a/missing"):
        batch_read_fields(fname, fields)


# ---------------------------------------------------------------------------
# Optional field behind a soft-link cycle: unreadable, never a raw RuntimeError.
# ---------------------------------------------------------------------------


def _with_link_loop(f, _path):
    f["/loop"] = h5py.SoftLink("/loop")


ROUTE_IDS = ["get-pooled", "get-direct", "batch-pooled", "batch-direct"]


def _route(name):
    """The reader named ``<get|batch>-<pooled|direct>``, called the same way."""
    reader = get if name.startswith("get-") else batch_read_fields
    use_pool = name.endswith("-pooled")

    def read(fname, fields, optional, mode="raw"):
        return reader(fname, fields, mode, optional=optional, use_pool=use_pool)

    return read


@pytest.fixture(params=ROUTE_IDS)
def route(request):
    return _route(request.param)


@pytest.mark.parametrize("path", ["/loop/y", "/loop/./y"])
def test_optional_behind_a_link_loop_is_unreadable(tmp_path, clean_pool, route, path):
    fname = _h5(tmp_path / "f.h5", _with_link_loop)
    clear_connection_pool()
    with pytest.raises(ValueError, match=f"not readable: {path}:{path}"):
        route(fname, [path], [path])


# ---------------------------------------------------------------------------
# A "." path segment is syntax, not a link name.
# ---------------------------------------------------------------------------


def test_optional_absent_behind_a_dot_segment_is_none(tmp_path, clean_pool, route):
    fname = _h5(tmp_path / "f.h5")
    clear_connection_pool()
    ret = route(fname, ["/a/x", "/a/./absent"], ["/a/./absent"])
    assert ret == {"/a/x": 1.5, "/a/./absent": None}


def test_dot_segment_does_not_hide_a_present_field(tmp_path, clean_pool, route):
    fname = _h5(tmp_path / "f.h5")
    clear_connection_pool()
    assert route(fname, ["/a/./x"], ["/a/./x"]) == {"/a/./x": 1.5}


def test_dot_segment_behind_a_dangling_link_still_raises(tmp_path, clean_pool, route):
    fname = _h5(tmp_path / "f.h5", _with_dangling_soft_parent)
    clear_connection_pool()
    with pytest.raises(ValueError, match="/dang/./x"):
        route(fname, ["/dang/./x"], ["/dang/./x"])


# ---------------------------------------------------------------------------
# A failed leaf read: a required field keeps its error, an optional one names it.
# ---------------------------------------------------------------------------

# get() reads each leaf itself; the pooled batch read turns any error into None.
LEAF_READ_ROUTES = ["get-pooled", "get-direct", "batch-direct"]


@pytest.fixture
def break_leaf(monkeypatch):
    """Make reading the dataset ``/a/x`` raise the given exception."""

    def install(exc):
        original = h5py.Dataset.__getitem__

        def broken(self, *args, **kwargs):
            if self.name == "/a/x":
                raise exc
            return original(self, *args, **kwargs)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", broken)

    return install


@pytest.mark.parametrize("name", LEAF_READ_ROUTES)
@pytest.mark.parametrize("exc_type", [OSError, MemoryError])
def test_required_leaf_read_error_propagates_unchanged(
    tmp_path, clean_pool, break_leaf, name, exc_type
):
    fname = _h5(tmp_path / "f.h5")
    clear_connection_pool()
    break_leaf(exc_type("injected"))
    with pytest.raises(exc_type, match="injected"):
        _route(name)(fname, ["/a/x"], [])


def test_pooled_batch_required_leaf_read_error_is_a_value_error(
    tmp_path, clean_pool, break_leaf
):
    fname = _h5(tmp_path / "f.h5")
    clear_connection_pool()
    break_leaf(OSError("injected"))
    with pytest.raises(ValueError, match="/a/x"):
        _route("batch-pooled")(fname, ["/a/x"], [])


@pytest.mark.parametrize("name", ROUTE_IDS)
def test_optional_leaf_read_error_is_a_value_error(
    tmp_path, clean_pool, break_leaf, name
):
    fname = _h5(tmp_path / "f.h5")
    clear_connection_pool()
    break_leaf(OSError("injected"))
    with pytest.raises(ValueError, match="not readable: /a/x:/a/x") as excinfo:
        _route(name)(fname, ["/a/x"], ["/a/x"])
    if name in LEAF_READ_ROUTES:
        assert isinstance(excinfo.value.__cause__, OSError)


@pytest.mark.parametrize("name", LEAF_READ_ROUTES)
def test_optional_leaf_memory_error_propagates_unchanged(
    tmp_path, clean_pool, break_leaf, name
):
    fname = _h5(tmp_path / "f.h5")
    clear_connection_pool()
    error = MemoryError("injected")
    break_leaf(error)
    with pytest.raises(MemoryError) as excinfo:
        _route(name)(fname, ["/a/x"], ["/a/x"])
    assert excinfo.value is error


# ---------------------------------------------------------------------------
# In alias mode an optional field is named by its alias, not by its HDF5 path.
# ---------------------------------------------------------------------------


def test_optional_is_matched_by_alias_not_path(tmp_path, clean_pool, route):
    fname = _h5(tmp_path / "f.h5")
    t1_path = hdf_key["nexus"]["t1"]
    clear_connection_pool()

    assert route(fname, ["t1"], ["t1"], mode="alias") == {"t1": None}
    with pytest.raises(ValueError, match="t1"):
        route(fname, ["t1"], [t1_path], mode="alias")
