import numpy as np
import pytest

from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel

FULL = {"bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0, "pix_dim": 0.075, "energy": 10.0}


@pytest.fixture
def kernel():
    k = SimpleMaskKernel()
    k.read_data(np.full((8, 8), 10.0), dict(FULL))
    return k
