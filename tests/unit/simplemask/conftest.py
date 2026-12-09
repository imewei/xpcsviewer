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
