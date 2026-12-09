import h5py
import numpy as np
import pytest

from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

FULL = {"bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0, "pix_dim": 0.075, "energy": 10.0}


@pytest.fixture
def kernel():
    k = SimpleMaskKernel()
    k.read_data(np.full((8, 8), 10.0), dict(FULL))
    return k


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
