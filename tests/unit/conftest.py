"""Fixtures shared by the unit tests."""

import pytest

from xpcsviewer.fileIO.hdf_reader import clear_connection_pool


@pytest.fixture
def clean_pool():
    """Drop pooled handles and cached batch reads around each real-file test."""
    clear_connection_pool()
    yield
    clear_connection_pool()
