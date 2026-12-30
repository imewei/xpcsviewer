"""Helpers shared by the viewer-behaviour GUI tests (selection, real loadable files)."""

import h5py
import numpy as np

from tests.unit.test_review_r3_average import K, _write_nexus
from xpcsviewer import xpcs_viewer as xv
from xpcsviewer.gui.qt_compat import QtCore

GOOD_G2 = (3, 3, 2, 2)  # (delays, 3 channels, y, x): the shape the G2 average needs
_FLAG = QtCore.QItemSelectionModel.SelectionFlag


def _file_with_g2(folder, shape, name="g2.hdf"):
    """A loadable file whose unnormalized_G2 has ``shape`` (None: the 3-D cube _write_nexus writes, which lacks G2)."""
    path = folder / name
    _write_nexus(path)
    if shape is not None:
        with h5py.File(path, "r+") as f:
            del f[K["G2"]]
            f[K["G2"]] = np.ones(shape)
    return str(path)


def _select_rows(view, rows, extend=False):
    """Select ``rows`` of ``view`` one index at a time (as shift-click does: one selectionChanged each)."""
    model, selection = view.model(), view.selectionModel()
    for n, row in enumerate(rows):
        selection.select(
            model.index(row, 0), _FLAG.Select if extend or n else _FLAG.ClearAndSelect
        )
    selection.setCurrentIndex(
        model.index(rows[0], 0), _FLAG.NoUpdate
    )  # arrow keys start here


def _select(viewer, rows, extend=False):
    """Select ``rows`` of the target list; ``extend=True`` adds to the current selection."""
    _select_rows(viewer.list_view_target, rows, extend)


def _tab_index(name):
    return next(i for i, n in xv.tab_mapping.items() if n == name)
