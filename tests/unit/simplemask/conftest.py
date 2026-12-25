import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from xpcsviewer.simplemask.partition_file import write_partition_file
from xpcsviewer.simplemask.reader.beamlines.aps_8idi import METADATA_KEYMAPS
from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

from ._result_files import GEOM_6X7, make_result_h5

FULL = {"bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0, "pix_dim": 0.075, "energy": 10.0}


@pytest.fixture
def kernel():
    k = SimpleMaskKernel()
    k.read_data(np.full((8, 8), 10.0), dict(FULL))
    return k


@pytest.fixture
def kernel9():
    k = SimpleMaskKernel()
    k.read_data(
        np.ones((9, 9)),
        {"bcx": 4, "bcy": 4, "det_dist": 5000.0, "pix_dim": 0.075, "energy": 10.0},
    )
    return k  # beam centre on pixel (4, 4): q[4, 4] == 0; qmap keys TTH, phi, q, qx, qy, x, y


@pytest.fixture
def partitioned(kernel):  # 8x8, centre (4, 4), all five keys "file"; 2/4 nests (Task 2)
    kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    return kernel


@pytest.fixture
def synthetic_g2_source(tmp_path):
    path = tmp_path / "source.h5"
    with h5py.File(path, "w") as f:
        f["/xpcs/multitau/unnormalized_G2"] = np.ones((3, 3, 8, 8))
        f["/xpcs/multitau/delay_list"] = np.array([0, 2, 4], dtype=np.int32)
        f["/xpcs/multitau/delay_list"].attrs["units"] = "frames"
        f["/entry/instrument/detector_1/frame_time"] = 0.25
    return path


def _write_raw_scan(path, image, distance=5.0):
    with h5py.File(path, "w") as file:
        file["/entry/data/data"] = image
        for field, value in {
            "energy": 10.0,
            "detector_distance": distance,
            "x_pixel_size": 75e-6,
            "y_pixel_size": 75e-6,
            "ccdx": 0.0,
            "ccdy": 0.0,
            "ccdx0": 0.0,
            "ccdy0": 0.0,
            "bcx0": 1.5,
            "bcy0": 1.5,
        }.items():
            file[METADATA_KEYMAPS[field]] = value
    return str(path)


def _vds_scan(path, mapped_name, shape=(8, 8)):
    """A raw scan whose data is a virtual dataset mapping ``mapped_name``."""
    scan = Path(_write_raw_scan(path, np.zeros(shape)))
    with h5py.File(scan, "a") as f:
        del f["/entry/data/data"]
        layout = h5py.VirtualLayout(shape=shape, dtype="f8")
        layout[...] = h5py.VirtualSource(mapped_name, "/image", shape=shape)
        f.create_virtual_dataset("/entry/data/data", layout)
    return scan


def _image_file(path, value=10.0):
    with h5py.File(path, "w") as f:
        f["image"] = np.full((8, 8), value)
    return path


def symlink_or_skip(link, target):
    """Create ``link`` -> ``target``; skip where symlinks need a privilege."""
    try:
        os.symlink(target, link, target_is_directory=os.path.isdir(target))
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")


def link_text(link):
    """``os.readlink(link)`` as it was written. Windows returns an absolute target in
    its extended-length form (``\\\\?\\C:\\...``); the prefix is not part of the text."""
    text = os.readlink(link)
    return text.removeprefix("\\\\?\\") if os.name == "nt" else text


GEOMETRY = {
    "bcx": 1.501,
    "bcy": 1.5,
    "det_dist": 5000.0,
    "pix_dim": 0.075,
    "energy": 10.0,
}


@pytest.fixture
def kernel4():  # 4x4 image 1..16, so a threshold at 4 excludes three pixels
    k = SimpleMaskKernel()
    k.read_data(np.arange(1.0, 17.0).reshape(4, 4), dict(GEOMETRY))
    return k


@pytest.fixture
def kernel4_with_partition(kernel4):
    kernel4.compute_partition(dq_num=2, sq_num=2, dp_num=1, sp_num=1)
    assert kernel4.new_partition is not None
    return kernel4


@pytest.fixture
def kernel4_with_blemish(kernel4, tmp_path):  # blemish layer masks pixel (0, 0)
    keep = np.ones((4, 4), np.uint8)
    keep[0, 0] = 0
    with h5py.File(tmp_path / "b.h5", "w") as f:
        f["qmap/mask"] = keep
    assert kernel4.load_blemish(
        str(tmp_path / "b.h5"), "/qmap/mask", source="b.h5:/qmap/mask"
    )
    return kernel4


@pytest.fixture
def save(tmp_path):
    def _save(rec, name):  # writes tmp_path / name; returns the Path
        path = tmp_path / name
        write_partition_file(rec, path)
        return path

    return _save


@pytest.fixture
def kernel_6x7():
    k = SimpleMaskKernel()
    k.read_data(np.full((6, 7), 10.0), dict(GEOM_6X7))
    return k


@pytest.fixture
def result_h5(tmp_path):
    return make_result_h5(tmp_path)


@pytest.fixture
def result_h5_minimal(tmp_path):
    return make_result_h5(tmp_path, minimal=True)


@pytest.fixture
def raw_h5(
    tmp_path,
):  # a plain 8-ID-I-style stack: no /xpcs group, no metadata (placeholder geometry)
    path = tmp_path / "raw.h5"
    with h5py.File(path, "w") as f:
        f["/entry/data/data"] = np.full((3, 6, 7), 10, np.uint16)
    return str(path)
