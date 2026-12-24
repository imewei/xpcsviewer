"""The unit tests destroy viewer windows; nothing may outlive them in PySide."""

import shiboken6
from pyqtgraph.parametertree import ParameterTree
from qtpy import QtWidgets


def test_destroying_a_window_releases_its_tree_root_wrapper(qapp, destroy_window):
    window = QtWidgets.QMainWindow()
    root = ParameterTree(window).invisibleRootItem()._real_item

    destroy_window(qapp, window)

    # still valid would mean a freed address that PySide can hand out again
    assert not shiboken6.isValid(root)
