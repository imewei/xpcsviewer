"""A removed ROI must be destroyed by Qt, not left to the cycle collector.

A removed pyqtgraph ROI is in a reference cycle with its handles, so the
collector frees it at an arbitrary moment, and on Python 3.12 PySide then
segfaults in a later, unrelated graphics item callback.
"""

import pyqtgraph as pg
import pytest
import shiboken6
from pyqtgraph.GraphicsScene.mouseEvents import HoverEvent
from qtpy.QtCore import QEvent
from qtpy.QtWidgets import QApplication

from xpcsviewer.plothandler.pyqtgraph_handler import ImageViewDev
from xpcsviewer.simplemask.pyqtgraph_mod import ImageViewROI

pytestmark = pytest.mark.unit


def destroyed(item):
    QApplication.sendPostedEvents(item, QEvent.Type.DeferredDelete)
    return not shiboken6.isValid(item)


def test_mask_editor_removal_destroys_the_roi(qtbot):
    view = ImageViewROI()
    qtbot.addWidget(view)
    roi = pg.RectROI((0, 0), (10, 10))
    view.add_item(roi, "roi_a")
    handle = roi.handles[0]["item"]
    scene = roi.scene()
    scene.lastHoverEvent = HoverEvent(None, True)  # as left by hovering

    view.remove_item("roi_a")

    assert destroyed(roi)
    assert not shiboken6.isValid(handle)
    # A stale record would send the next click to the destroyed ROI.
    assert scene.lastHoverEvent is None


def test_viewer_removal_destroys_the_roi(qtbot):
    view = ImageViewDev()
    qtbot.addWidget(view)
    roi = pg.RectROI((0, 0), (10, 10))
    view.addItem(roi)
    view.roi_record["roi_a"] = roi
    handle = roi.handles[0]["item"]
    scene = roi.scene()
    scene.lastHoverEvent = HoverEvent(None, True)  # as left by hovering

    view.remove_roi("roi_a")

    assert destroyed(roi)
    assert not shiboken6.isValid(handle)
    # A stale record would send the next click to the destroyed ROI.
    assert scene.lastHoverEvent is None
