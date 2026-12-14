# tests/gui_interactive/test_simplemask_partition_options.py
import numpy as np
import pytest

from xpcsviewer.simplemask import SimpleMaskWindow


@pytest.fixture
def partition_window(qtbot):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    w.load_from_viewer(
        np.full((9, 9), 10.0),
        {"bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0, "pix_dim": 0.075, "energy": 10.0},
    )
    for spin, n in (
        (w.spin_dq_num, 2),
        (w.spin_sq_num, 4),
        (w.spin_dp_num, 1),
        (w.spin_sp_num, 1),
    ):
        spin.setValue(n)
    w.btn_compute_partition.click()
    assert w.kernel.new_partition is not None
    return w


def test_rounding_is_visible(partition_window):
    w = partition_window
    w.spin_dq_num.setValue(10)
    w.spin_sq_num.setValue(15)
    w.btn_compute_partition.click()
    assert w.spin_sq_num.value() == 20
    assert w.status_bar.currentMessage().startswith(
        "Partition computed:"
    )  # one message carries every note
    assert "raised from 15 to 20" in w.status_bar.currentMessage()


@pytest.mark.parametrize(
    "dynamic,static,shown",
    [
        ("spin_dq_num", "spin_sq_num", (600, 1000, 1200)),
        ("spin_dp_num", "spin_sp_num", (240, 360, 480)),
    ],
)
def test_rounding_past_the_spin_maximum(partition_window, dynamic, static, shown):
    w = partition_window
    d, s, rounded = shown
    getattr(w, dynamic).setValue(d)
    getattr(w, static).setValue(s)
    w.btn_compute_partition.click()
    assert getattr(w, static).value() == rounded and w.kernel.new_partition is not None
