"""Shared fixtures for the analysis-module tests."""

import pyqtgraph as pg
import pytest


@pytest.fixture(scope="module", autouse=True)
def _qapp():
    return pg.mkQApp()
