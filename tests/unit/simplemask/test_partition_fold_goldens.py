"""Byte-for-byte goldens of ``generate_partition`` outputs that must not change.

The literals were recorded from the base commit (before the angular fold was
extracted and before the bin-centre repair) with the NumPy backend; both backends
must still reproduce them exactly. Floats are stored as ``float.hex`` strings, and
the comparison covers dtype, shape and ``tobytes()`` so ``0.0`` and ``-0.0`` differ.
"""

from __future__ import annotations

import numpy as np
import pytest

from xpcsviewer.backends import reset_backend, set_backend
from xpcsviewer.simplemask.utils import generate_partition

# id -> (angles, fold, bins, offset, subdivisions)
CASES: dict[str, tuple[list[float], int, int, float | None, int]] = {
    "even2-offset": (list(np.linspace(-175.0, 175.0, 15)), 2, 5, 33.0, 1),
    "even4-offset": (list(np.linspace(-179.0, 179.0, 17)), 4, 6, -20.0, 1),
    "even6-offset": (list(np.linspace(-170.0, 170.0, 13)), 6, 4, 90.0, 1),
    "odd3-two-bins": ([130.0, -170.0, -110.0, 150.0], 3, 2, None, 1),
    "odd3-tie": ([130.0, -170.0, -110.0], 3, 2, None, 1),
    "odd5-one-copy": (list(np.linspace(-170.0, -140.0, 7)), 5, 3, None, 1),
    "fold1": (list(np.linspace(-180.0, 170.0, 10)), 1, 4, None, 1),
    "fold1-offset": (list(np.linspace(-180.0, 170.0, 10)), 1, 4, 45.0, 1),
    **{
        f"bins{n}": (list(np.linspace(-170.0, 170.0, 21)), 2, n, 10.0, 1)
        for n in range(1, 8)
    },
    "subdivisions1": (list(np.linspace(-170.0, 170.0, 21)), 2, 3, 10.0, 1),
    "subdivisions2": (list(np.linspace(-170.0, 170.0, 21)), 2, 3, 10.0, 2),
    "subdivisions2-odd": ([130.0, -170.0, -110.0, 150.0], 3, 2, None, 2),
    "plus180-fold1": ([180.0], 1, 1, None, 1),
    "plus180-fold1-offset0": ([180.0], 1, 1, 0.0, 1),
}

GOLDEN: dict[str, tuple[list[list[int]], list[str]]] = {
    "even2-offset": (
        [[2, 2, 3, 4, 5, 5, 1, 1, 2, 3, 4, 5, 5, 1, 1]],
        [
            "-0x1.9000000000000p+3",
            "0x1.9000000000000p+4",
            "0x1.9000000000000p+5",
            "0x1.2c00000000000p+6",
            "0x1.c200000000000p+6",
        ],
    ),
    "even4-offset": (
        [[6, 1, 3, 5, 6, 1, 3, 4, 6, 1, 2, 4, 6, 1, 2, 4, 6]],
        [
            "0x1.6600000000000p+4",
            "0x1.6600000000000p+5",
            "-0x1.0c80000000000p+7",
            "0x1.0c80000000000p+6",
            "-0x1.bf80000000000p+6",
            "0x1.6600000000000p+6",
        ],
    ),
    "even6-offset": (
        [[3, 1, 3, 1, 3, 1, 3, 4, 2, 4, 2, 4, 2]],
        [
            "-0x1.5400000000000p+6",
            "0x1.c555555555554p+5",
            "-0x1.c555555555556p+5",
            "0x1.c555555555550p+4",
        ],
    ),
    "odd3-two-bins": (
        [[2, 1, 2, 2]],
        ["-0x1.5400000000000p+7", "0x1.1800000000000p+7"],
    ),
    "odd3-tie": (
        [[2, 1, 2]],
        ["-0x1.5400000000000p+7", "0x1.0400000000000p+7"],
    ),
    "odd5-one-copy": (
        [[1, 1, 2, 2, 3, 3, 3]],
        ["-0x1.4f00000000000p+7", "-0x1.3b00000000000p+7", "-0x1.2700000000000p+7"],
    ),
    "fold1": (
        [[1, 1, 1, 2, 2, 3, 3, 4, 4, 4]],
        [
            "-0x1.1080000000000p+7",
            "-0x1.8600000000000p+5",
            "0x1.3600000000000p+5",
            "0x1.f900000000000p+6",
        ],
    ),
    "fold1-offset": (
        [[1, 1, 2, 2, 3, 3, 4, 4, 4, 1]],
        [
            "-0x1.a371c71c71c72p+6",
            "-0x1.8955555555558p+4",
            "0x1.bd8e38e38e38cp+5",
            "0x1.0ff1c71c71c71p+7",
        ],
    ),
    "bins1": (
        [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]],
        ["0x1.3200000000000p+6"],
    ),
    "bins2": (
        [[1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1]],
        ["0x1.1000000000000p+5", "0x1.dc00000000000p+6"],
    ),
    "bins3": (
        [[1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 1]],
        ["0x1.1000000000000p+4", "0x1.3200000000000p+6", "0x1.1000000000000p+7"],
    ),
    "bins4": (
        [[1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 1]],
        [
            "0x1.1000000000000p+3",
            "0x1.9800000000000p+5",
            "0x1.9800000000000p+6",
            "0x1.2100000000000p+7",
        ],
    ),
    "bins5": (
        [[1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1]],
        [
            "0x1.1000000000000p+3",
            "0x1.5400000000000p+5",
            "0x1.3200000000000p+6",
            "0x1.ba00000000000p+6",
            "0x1.2100000000000p+7",
        ],
    ),
    "bins6": (
        [[1, 2, 2, 3, 4, 4, 5, 5, 6, 6, 1, 1, 2, 3, 3, 4, 4, 5, 6, 6, 1]],
        [
            "0x1.1000000000000p+3",
            "0x1.1000000000000p+5",
            "0x1.dc00000000000p+5",
            "0x1.7600000000000p+6",
            "0x1.dc00000000000p+6",
            "0x1.2100000000000p+7",
        ],
    ),
    "bins7": (
        [[1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 1]],
        [
            "0x0.0p+0",
            "0x1.9800000000000p+4",
            "0x1.9800000000000p+5",
            "0x1.3200000000000p+6",
            "0x1.9800000000000p+6",
            "0x1.fe00000000000p+6",
            "0x1.3200000000000p+7",
        ],
    ),
    "subdivisions1": (
        [[1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 1]],
        ["0x1.1000000000000p+4", "0x1.3200000000000p+6", "0x1.1000000000000p+7"],
    ),
    "subdivisions2": (
        [[1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 1]],
        ["0x1.1000000000000p+4", "0x1.3200000000000p+6", "0x1.1000000000000p+7"],
    ),
    "subdivisions2-odd": (
        [[2, 1, 2, 2]],
        ["-0x1.5400000000000p+7", "0x1.1800000000000p+7"],
    ),
    "plus180-fold1": (
        [[1]],
        ["0x1.6800000000000p+7"],
    ),
    "plus180-fold1-offset0": (
        [[1]],
        ["-0x1.6800000000000p+7"],
    ),
}


def _run(case: str) -> dict:
    angles, fold, bins, offset, subdivisions = CASES[case]
    phi = np.array([angles], dtype=np.float64)
    return generate_partition(
        "phi",
        np.ones_like(phi, dtype=bool),
        phi,
        bins,
        phi_offset=offset,
        symmetry_fold=fold,
        subdivisions=subdivisions,
    )


@pytest.fixture(params=["numpy", "jax"])
def backend(request: pytest.FixtureRequest):
    if request.param == "jax":
        pytest.importorskip("jax")
    reset_backend()
    set_backend(request.param)
    yield request.param
    reset_backend()


@pytest.mark.parametrize("case", list(CASES))
def test_output_is_unchanged_byte_for_byte(backend: str, case: str) -> None:
    rows, hexes = GOLDEN[case]
    expected_partition = np.array(rows, dtype=np.uint32)
    expected_centres = np.array([float.fromhex(h) for h in hexes], dtype=np.float64)

    result = _run(case)

    partition, centres = result["partition"], result["v_list"]
    assert isinstance(partition, np.ndarray) and isinstance(centres, np.ndarray)
    assert partition.dtype == expected_partition.dtype
    assert partition.shape == expected_partition.shape
    assert partition.tobytes() == expected_partition.tobytes()
    assert centres.dtype == expected_centres.dtype
    assert centres.shape == expected_centres.shape
    assert centres.tobytes() == expected_centres.tobytes()
