"""Averaging, beam-centre and mask-save bugs found while planning, 2026-12-08."""

import os
import stat

import h5py
import numpy as np
import pytest

from tests.unit.test_review_r3_average import K, _average, _read, _write_nexus
from xpcsviewer.fileIO.hdf_reader import clear_connection_pool
from xpcsviewer.simplemask import simplemask_kernel
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

PARTIAL = "/xpcs/multitau/normalized_g2_partial"


@pytest.fixture(autouse=True)
def _fresh_pool(monkeypatch):
    monkeypatch.setattr(
        "xpcsviewer.module.average_toolbox.MemoryMonitor.is_memory_pressure_high",
        staticmethod(lambda *a, **k: False),
    )
    clear_connection_pool()
    yield
    clear_connection_pool()


# ------------------------------------------------------- G2-only averaging
@pytest.mark.parametrize("kind", ["class", "standalone"])
def test_g2_only_average_does_not_keep_one_inputs_curves(tmp_path, kind):
    # a.h5 is the template the output is copied from
    for name, value in (("a.h5", 1.0), ("b.h5", 1.02)):
        _write_nexus(tmp_path / name, g2=value)
        with h5py.File(tmp_path / name, "r+") as f:
            f[PARTIAL] = np.full((2, 3, 2), value)
            f[f"{PARTIAL}_err"] = np.full((2, 3, 2), 0.01)
    out = tmp_path / "out.h5"

    _average(kind, tmp_path, ["a.h5", "b.h5"], ["G2", "IP", "IF"], out)

    np.testing.assert_allclose(_read(out, "G2"), 1.01)
    np.testing.assert_allclose(_read(out, "g2"), 1.01)
    np.testing.assert_allclose(_read(out, "g2_err"), 0.01 / np.sqrt(2))
    with h5py.File(out) as f:
        np.testing.assert_allclose(f[PARTIAL][()], 1.01)
        np.testing.assert_allclose(f[f"{PARTIAL}_err"][()], 0.01 / np.sqrt(2))


def test_canonical_fields():
    from xpcsviewer.module.average_toolbox import _canonical_fields

    assert _canonical_fields(["saxs_1d"]) == ["saxs_1d"]
    assert _canonical_fields(["G2", "g2"]) == ["G2", "g2", "g2_err"]
    assert _canonical_fields(["IP"]) == ["G2", "g2", "g2_err"]


# ------------------------------------------------ beam centre, swung detector
SHAPE = (200, 250)
ON_IMAGE = (130.0, 90.0)  # (x, y) of the ring centre


def _swung_kernel(swing_h, swing_v):
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    r = np.hypot(xx - ON_IMAGE[0], yy - ON_IMAGE[1])
    kernel = SimpleMaskKernel()
    scale = 5000.0 / 0.075  # pixels per unit tan(angle)
    kernel.read_data(
        1000.0 * np.exp(-((r - 60) ** 2) / (2 * 1.5**2)),
        {
            # a stored centre whose on-image position is 7 px off the ring centre
            "bcx": ON_IMAGE[0] - 7 - scale * np.tan(np.deg2rad(swing_h)),
            "bcy": ON_IMAGE[1] + 7 - scale * np.tan(np.deg2rad(swing_v)),
            "swing_angle_horizontal": swing_h,
            "swing_angle_vertical": swing_v,
            "det_dist": 5000.0,
            "pix_dim": 0.075,
            "energy": 10.0,
        },
    )
    return kernel


@pytest.mark.parametrize(
    "swing", [(0.02, -0.01), (1.0, 0.5), (0.0, 0.0), (0.02, 0.0), (0.0, -0.01)]
)
def test_found_centre_puts_q_zero_on_the_ring_centre(swing):
    kernel = _swung_kernel(*swing)

    cx, cy, _ = kernel.find_beam_center()

    # the Q-map is the independent witness of where the stored centre points
    q = np.asarray(kernel.qmap["q"])
    row, col = np.unravel_index(np.argmin(q), q.shape)
    assert (col, row) == pytest.approx(ON_IMAGE, abs=1.0)
    assert (cx, cy) == kernel.get_center()  # reports what the fields show


class _Seen(Exception):
    pass


@pytest.mark.parametrize("draw", ["marker", "shape"])
def test_marker_and_new_shapes_use_the_on_image_centre(qapp, monkeypatch, draw):
    kernel = _swung_kernel(0.02, -0.01)  # stored centre is seen 7 px off ON_IMAGE
    seen = []

    def _record(item, col, row):
        seen.append((col, row))
        raise _Seen

    monkeypatch.setattr(simplemask_kernel, "pixel_centre", _record)
    nothing = lambda *a, **k: None  # noqa: E731
    kernel.hdl = type(
        "Hdl",
        (),
        {
            "clear": nothing,
            "setImage": nothing,
            "adjust_viewbox": nothing,
            "set_colormap": nothing,
            "imageItem": None,
            "roi_items": {},
        },
    )()

    with pytest.raises(_Seen):
        kernel.show_saxs() if draw == "marker" else kernel.add_drawing("Circle")

    assert seen[0] == pytest.approx((ON_IMAGE[0] - 7, ON_IMAGE[1] + 7))


def test_beam_centre_fields_hold_an_off_detector_centre(qtbot):
    from xpcsviewer.simplemask.simplemask_window import SimpleMaskWindow

    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    for field in (window.spin_bcx, window.spin_bcy):
        field.setValue(-1034.5)  # a swung detector's stored centre
        assert field.value() == -1034.5


# --------------------------------------------------------------- Save Mask
def _kernel_with_mask():
    kernel = SimpleMaskKernel()
    kernel.read_data(np.ones((8, 8)), {"bcx": 4.0, "bcy": 4.0})
    return kernel


@pytest.mark.parametrize("error", [OSError, RuntimeError, ValueError, TypeError])
def test_failed_mask_save_keeps_the_previous_file(tmp_path, monkeypatch, error):
    path = tmp_path / "mask.h5"
    kernel = _kernel_with_mask()
    kernel.save_mask(str(path))
    before = path.read_bytes()

    def _fail(*args, **kwargs):
        raise error("no space left on device")

    monkeypatch.setattr(h5py.Group, "create_dataset", _fail)
    with pytest.raises(OSError, match="no space left"):
        kernel.save_mask(str(path))

    assert path.read_bytes() == before
    assert os.listdir(tmp_path) == ["mask.h5"]  # no temporary file left


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions and symlinks")
def test_mask_save_keeps_permissions_and_writes_through_a_link(tmp_path):
    target = tmp_path / "real.h5"
    target.write_bytes(b"old")
    target.chmod(0o640)
    link = tmp_path / "link.h5"
    link.symlink_to(target)

    _kernel_with_mask().save_mask(str(link))

    assert link.is_symlink()
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    with h5py.File(target) as f:
        assert f["mask"].shape == (8, 8)


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permission checks"
)
def test_mask_save_refuses_a_read_only_file(tmp_path):
    path = tmp_path / "mask.h5"
    path.write_bytes(b"keep")
    path.chmod(0o440)

    with pytest.raises(PermissionError):
        _kernel_with_mask().save_mask(str(path))

    assert path.read_bytes() == b"keep"


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permission checks"
)
def test_mask_save_in_a_directory_the_user_cannot_write(tmp_path):
    folder = tmp_path / "shared"
    folder.mkdir()
    path = folder / "mask.h5"
    path.write_bytes(b"old")
    folder.chmod(0o555)  # file stays writable, as in a shared data folder
    try:
        _kernel_with_mask().save_mask(str(path))
    finally:
        folder.chmod(0o755)

    with h5py.File(path) as f:
        assert f["mask"].shape == (8, 8)
