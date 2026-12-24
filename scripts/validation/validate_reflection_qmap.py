"""Check the reflection Q-map against an independent ray-vector reference."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from xpcsviewer.simplemask.qmap import E2KCONST, compute_reflection_qmap

ENERGY, PIX, DIST, ALPHA_I = 11.0, 0.075, 3000.0, 0.14  # keV, mm, mm, deg
SHAPE, CENTER = (4362, 4148), (250.0, 3961.0)  # (row, col)
# Specular spots: above the direct beam, tilted, and below it (inverted detector).
SPECULAR = {"upright": (1258.0, 3961.0), "tilted": (1258.0, 3600.0),
            "inverted": (-760.0, 3961.0)}  # fmt: skip
# Each component is k0 times a difference of unit vectors, so rounding scales with k0.
ULPS = 64


def _reference_q(
    center: np.ndarray,
    specular: np.ndarray,
    shape: tuple[int, int],
    pix: float,
    k0: float,
) -> np.ndarray:
    """(qx, qy, qz) from rotating each pixel's ray into the sample frame."""
    up = (specular - center) / np.linalg.norm(specular - center)
    right = np.array([up[1], -up[0]])
    offset = np.indices(shape, dtype=np.float64) - center[:, None, None]
    ray = np.stack(
        [
            np.full(shape, DIST),
            np.tensordot(right, offset, axes=1) * pix,
            np.tensordot(up, offset, axes=1) * pix,
        ]
    )
    ray /= np.linalg.norm(ray, axis=0)
    ray[0] -= 1.0  # outgoing minus incident
    a = np.deg2rad(ALPHA_I)
    rotation = np.array(
        [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    )
    return k0 * np.tensordot(rotation, ray, axes=1)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binning",
        type=int,
        default=1,
        help="coarsen the detector by this factor (1 needs about 7 GB of memory)",
    )
    binning = parser.parse_args(argv).binning

    shape = (SHAPE[0] // binning, SHAPE[1] // binning)
    center = np.array(CENTER) / binning
    k0 = 2 * np.pi / (E2KCONST / ENERGY)
    tolerance = ULPS * np.finfo(np.float64).eps * k0

    status = 0
    for name, spot in SPECULAR.items():
        specular = np.array(spot) / binning
        qmap, _ = compute_reflection_qmap(
            ENERGY, tuple(center), tuple(specular), shape,
            PIX * binning, DIST, ALPHA_I,
        )  # fmt: skip
        expected = _reference_q(center, specular, shape, PIX * binning, k0)
        error = max(
            float(np.max(np.abs(qmap[key] - expected[i])))
            for i, key in enumerate(("qx", "qy", "qz"))
        )
        print(f"{name}: max |q - reference| = {error:.3e} 1/A (limit {tolerance:.3e})")
        if not error <= tolerance:  # a NaN fails
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
