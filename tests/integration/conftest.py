"""Shared fixtures for integration tests."""

import h5py
import pytest

CUBE_PATH = "/xpcs/multitau/unnormalized_G2"


@pytest.fixture
def delay_slices(monkeypatch):
    reads = []
    getitem = h5py.Dataset.__getitem__

    def record_slice(dataset, selection):
        if dataset.name == CUBE_PATH:
            assert isinstance(selection, slice)
            assert selection.start is not None and selection.stop is not None
            assert selection.step in (None, 1)
            reads.append((selection.start, selection.stop))
        return getitem(dataset, selection)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record_slice)
    return reads
