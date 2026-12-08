# Standard library imports
import hashlib
import logging
import threading
import warnings
import weakref

# Third-party imports
import numpy as np

from xpcsviewer.utils.logging_config import get_logger

# Local imports
from .aps_8idi import key as key_map
from .hdf_reader import _connection_pool, _file_identity

logger = get_logger(__name__)


def _log_qmap_shape(qmap: dict | None, prefix: str = "QMap") -> None:
    """Log Q-map array shapes at DEBUG level."""
    if qmap is None or not logger.isEnabledFor(logging.DEBUG):
        return
    sqmap = qmap.get("sqmap")
    dqmap = qmap.get("dqmap")
    logger.debug(
        f"{prefix}: sqmap={sqmap.shape if sqmap is not None else None}, "
        f"dqmap={dqmap.shape if dqmap is not None else None}"
    )


# ── Unit string constants and normalization ──────────────────────────
# HDF5 files from different beamlines / software versions store q-units
# in various encodings: "1/A", "Å⁻¹", double-encoded UTF-8, Latin-1, etc.
# Normalise them all to a single canonical Unicode representation.

#: Canonical display string for inverse Ångström.
Q_UNIT_DISPLAY = "Å⁻¹"

# Map common representations found in HDF5 files to the canonical form.
_UNIT_ALIASES: dict[str, str] = {
    "1/A": Q_UNIT_DISPLAY,
    "1/Ang": Q_UNIT_DISPLAY,
    "A^-1": Q_UNIT_DISPLAY,
    "Ang^-1": Q_UNIT_DISPLAY,
    "1/nm": "nm⁻¹",
    "nm^-1": "nm⁻¹",
}

# Double-encoded Å: UTF-8 bytes of Å (C3 85) misread as Latin-1 → "Ã\x85"
_DOUBLE_ENCODED_A_RING = "\u00c3\u0085"  # Ã + <control char>


def _normalize_unit(unit: str) -> str:
    """Normalize a unit string to canonical Unicode form."""
    stripped = unit.strip()
    if stripped in _UNIT_ALIASES:
        return _UNIT_ALIASES[stripped]
    # Fix double-encoded Å (UTF-8 bytes interpreted as Latin-1)
    if _DOUBLE_ENCODED_A_RING in stripped:
        try:
            fixed = stripped.encode("latin-1").decode("utf-8")
            return fixed
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return stripped


def _decode_unit(raw: bytes) -> str:
    """Decode a raw byte string from HDF5 into a canonical unit string."""
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        # Fallback: try Latin-1 (always succeeds, 1 byte → 1 char)
        decoded = raw.decode("latin-1")
    return _normalize_unit(decoded)


# Reciprocal-length units a Q value can be converted between, as "how many of
# this unit make one inverse Angstrom". 1 nm = 10 A, so 1 A^-1 = 1 / (0.1 nm)
# = 10 nm^-1: a Q of 0.1 A^-1 is 1.0 nm^-1.
_Q_UNITS_PER_INVERSE_ANGSTROM: dict[str, float] = {Q_UNIT_DISPLAY: 1.0, "nm⁻¹": 10.0}


def convert_q(values, from_unit: str, to_unit: str):
    """``values`` (a Q-like number or array) expressed in ``to_unit``.

    Two spellings of the same unit are returned unchanged (as float), so a unit
    that is not a reciprocal length (``px``, ``deg``, ...) converts only to
    itself. Raises ``ValueError`` when the units differ and are not both
    reciprocal lengths (Angstrom^-1 / nm^-1): there is no conversion between,
    say, detector pixels and a scattering vector.
    """
    src, dst = _normalize_unit(str(from_unit)), _normalize_unit(str(to_unit))
    arr = np.asarray(values, dtype=np.float64)
    if src == dst:
        return arr
    a = _Q_UNITS_PER_INVERSE_ANGSTROM.get(src)
    b = _Q_UNITS_PER_INVERSE_ANGSTROM.get(dst)
    if a is None or b is None:
        raise ValueError(
            f"cannot convert {from_unit!r} to {to_unit!r}: not both reciprocal lengths"
        )
    return arr * b / a


class SaxsNormalizationRefused(ValueError):
    """A SAXS normalisation not defined on the file's axis (I*q^2 off a radial ``q``)."""


def map_axis(qmap, index: int = 0) -> tuple[str, str]:
    """``(name, unit)`` of axis ``index`` of the file's Q map.

    The file stores ONE ``map_names`` / ``map_units`` pair; it describes both
    the static (SAXS) and the dynamic (G2, two-time) partition, so the static
    and the dynamic axis of a file share a name and a unit. Falls back to ``q`` /
    inverse Angstrom, axis 1 to ``phi`` / degree, only when the map carries none.
    """
    names = getattr(qmap, "map_names", None)
    units = getattr(qmap, "map_units", None)
    if not isinstance(names, (list, tuple, np.ndarray)):
        names = None  # anything else carries no axis names
    if not isinstance(units, (list, tuple, np.ndarray)):
        units = None
    default = (("q", Q_UNIT_DISPLAY), ("phi", "degree"))[min(index, 1)]
    name = str(names[index]) if names is not None and len(names) > index else default[0]
    unit = str(units[index]) if units is not None and len(units) > index else default[1]
    return name, unit


def normalize_unit(unit) -> str:
    """Canonical spelling of a unit string (``1/A`` -> ``Å⁻¹``, ``1/nm`` -> ``nm⁻¹``)."""
    return _normalize_unit(str(unit))


def axis_mismatch(axis, shared) -> str | None:
    """Why a file on ``axis`` cannot share the plot axis ``shared``; None if it can.

    Both are ``(name, unit)``. THE one compatibility rule of every shared-axis
    consumer (G2 panels, SAXS-1D overlays, the G2 fit ranges): the axis NAME
    must be equal (``x`` and ``y`` in the same unit are different coordinates)
    and the units must be equal or both reciprocal lengths (``convert_q``).
    """
    if axis[0] != shared[0]:
        return f"its axis is {axis[0]!r}, not {shared[0]!r}"
    try:
        convert_q(1.0, axis[1], shared[1])
    except ValueError:
        return f"its unit {axis[1]!r} cannot be converted to {shared[1]!r}"
    return None


# Converting an inclusive bound between units leaves float64 roundoff (0.28 * 10
# is 2.8000000000000003), which would drop a bin stored exactly at the bound.
_Q_RANGE_RTOL = 1e-12


def convert_q_range(q_range, from_unit: str, to_unit: str):
    """``(lo, hi)`` of an INCLUSIVE Q range in ``to_unit``; ``None`` stays ``None``.

    The ONE range conversion. A range already in ``to_unit`` is returned as given;
    a converted one is widened by ``_Q_RANGE_RTOL`` (relative) per side so a bin
    stored at the bound in the other unit is still inside. Raises ``ValueError``
    when the units are not both reciprocal lengths.
    """
    if q_range is None or _normalize_unit(str(from_unit)) == _normalize_unit(
        str(to_unit)
    ):
        return q_range
    lo, hi = (float(v) for v in convert_q(q_range, from_unit, to_unit))
    return (lo - abs(lo) * _Q_RANGE_RTOL, hi + abs(hi) * _Q_RANGE_RTOL)


# Angle units a second (azimuth) axis is stored in, as "degrees per unit". The
# spellings are the ones files and docs use (docs/explanation/xpcs_data_formats.rst:
# "radians or degrees"; ``map_units`` ``deg`` / ``degree`` / ``rad``).
_ANGLE_UNITS_IN_DEGREES: dict[str, float] = {
    "deg": 1.0,
    "degs": 1.0,
    "degree": 1.0,
    "degrees": 1.0,
    "°": 1.0,
    "rad": 180.0 / np.pi,
    "rads": 180.0 / np.pi,
    "radian": 180.0 / np.pi,
    "radians": 180.0 / np.pi,
}

#: Two azimuths closer than this (degrees, shortest way round the circle) are
#: the same bin coordinate: above float32 storage noise at 360 deg (~3e-5), far
#: below any real sector spacing.
ANGLE_TOLERANCE_DEG = 1e-3


def is_angle_unit(unit) -> bool:
    """True when ``unit`` is a spelling of degrees or radians."""
    return str(unit).strip().lower() in _ANGLE_UNITS_IN_DEGREES


def to_degrees(values, unit):
    """``values`` of an angle axis in ``unit`` as degrees (float array).

    Raises ``ValueError`` for a unit that is not degrees or radians.
    """
    scale = _ANGLE_UNITS_IN_DEGREES.get(str(unit).strip().lower())
    if scale is None:
        raise ValueError(f"{unit!r} is not an angle unit (degrees or radians)")
    return np.asarray(values, dtype=np.float64) * scale


def angular_difference(a_deg, b_deg):
    """Shortest way round the circle between angles in degrees, in [0, 180]."""
    diff = np.asarray(a_deg, dtype=np.float64) - np.asarray(b_deg, dtype=np.float64)
    return np.abs((diff + 180.0) % 360.0 - 180.0)


def same_bin_coordinate(a, a_axis, b, b_axis):
    """Whether second-axis value(s) ``a`` and ``b`` are the same bin coordinate.

    THE one second-axis comparison (G2 panels, anything that pairs bins of two
    files). ``a_axis`` / ``b_axis`` are ``(name, unit)``. Different axis names are
    never the same coordinate. An ANGLE axis (unit degrees or radians) is
    periodic and compared in degrees by the shortest way round the circle
    (``ANGLE_TOLERANCE_DEG``), so -15 deg == 345 deg and 0.17453 rad == 10 deg.
    Any other axis is compared linearly in a common reciprocal-length unit
    (relative 1e-6, absolute 1e-9) and units that cannot be converted never match.
    """
    (a_name, a_unit), (b_name, b_unit) = a_axis, b_axis
    if a_name != b_name:
        return np.zeros(np.broadcast(a, b).shape, dtype=bool)
    if is_angle_unit(a_unit) and is_angle_unit(b_unit):
        return (
            angular_difference(to_degrees(a, a_unit), to_degrees(b, b_unit))
            <= ANGLE_TOLERANCE_DEG
        )
    try:
        other = convert_q(b, b_unit, a_unit)
    except ValueError:
        return np.zeros(np.broadcast(a, b).shape, dtype=bool)
    return np.isclose(a, other, rtol=1e-6, atol=1e-9)


def q_axis_label(name: str, unit: str, *, mathtext: bool = False) -> str:
    """Axis / colour-bar label ``name (unit)`` of a Q-like coordinate.

    The one display helper for a file's coordinate: it states the file's OWN
    axis name and unit. ``mathtext`` renders the inverse units for matplotlib.
    """
    unit = _normalize_unit(str(unit))
    if mathtext:
        unit = {Q_UNIT_DISPLAY: r"$\AA^{-1}$", "nm⁻¹": r"$\mathrm{nm}^{-1}$"}.get(
            unit, unit
        )
    return f"{name} ({unit})"


# Detector and beam constants
DEFAULT_DETECTOR_SIZE = 1024
DEFAULT_BEAM_CENTER = DEFAULT_DETECTOR_SIZE // 2  # 512


# Every dataset QMap.load_dataset reads from the file.
_QMAP_FILE_KEYS = (
    "mask",
    "dqmap",
    "sqmap",
    "dqlist",
    "sqlist",
    "dplist",
    "splist",
    "bcx",
    "bcy",
    "X_energy",
    "static_index_mapping",
    "dynamic_index_mapping",
    "pixel_size",
    "det_dist",
    "dynamic_num_pts",
    "static_num_pts",
    "map_names",
    "map_units",
)
# Scalar calibration fields a file may store as a one-element array.
_SCALAR_CALIBRATION = ("bcx", "bcy", "pixel_size", "det_dist", "X_energy")
# Detector-sized datasets: too large to read just to build a key. Their shape and
# dtype are keyed; their content is covered by the stored partition hash.
_QMAP_BULK_KEYS = frozenset({"mask", "dqmap", "sqmap"})


def _calibration_digest(fname) -> str | None:
    """Digest of every small per-file input a QMap loads (None if unreadable).

    Covers X-ray energy, detector distance, beam centre, pixel size, the
    partition value lists, index mappings, point counts, map names and units,
    plus shape and dtype of the detector-sized datasets. Missing datasets are
    part of the digest (the QMap substitutes defaults for them).
    """
    digest = hashlib.blake2b(digest_size=16)
    try:
        with _connection_pool.get_connection(fname, "r") as f:
            for name in sorted(_QMAP_FILE_KEYS):
                ds = f.get(key_map["nexus"][name])
                if ds is None:
                    digest.update(f"{name}:missing;".encode())
                elif name in _QMAP_BULK_KEYS:
                    digest.update(f"{name}:{ds.shape}:{ds.dtype.str};".encode())
                else:
                    value = np.asarray(ds[()]).tolist()  # repr of floats round-trips
                    digest.update(f"{name}:{ds.dtype.str}:{value!r};".encode())
    except MemoryError:
        raise  # says nothing about the file
    except Exception as e:
        logger.warning(f"Could not read QMap calibration from {fname}: {e}")
        return None
    return digest.hexdigest()


class QMapManager:
    """Share one QMap between files that agree on everything the map holds.

    The sharing key is the stored partition hash plus a digest of every
    per-file calibration input (see ``_calibration_digest``), so files that
    merely copy a partition hash but differ in energy, distance, beam centre or
    pixel size never share q/phi arrays. Files without a stored hash, or whose
    calibration cannot be read, are keyed by path *and* file revision (no
    sharing). Values are weak: a map lives only while some XpcsFile owns it, so
    removing files releases their detector-sized arrays.
    """

    def __init__(self):
        self.db: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
        self._lock = threading.Lock()

    def get_qmap(self, fname):
        identity = _file_identity(fname)  # before the read
        hash_value = get_hash(fname)  # Compute hash
        digest = None
        if not (isinstance(hash_value, str) and hash_value == fname):
            digest = _calibration_digest(fname)
        if digest is None:  # hash-less or unreadable: no sharing across files
            key: object = (fname, identity)
        else:
            key = (hash_value, digest)
        with self._lock:
            qmap = self.db.get(key)
        if qmap is None:
            qmap = QMap(fname=fname)  # I/O outside the lock
            if _file_identity(fname) != identity:
                return qmap  # replaced while loading: usable once, never shared
            with self._lock:
                qmap = self.db.setdefault(key, qmap)
        return qmap


class QMap:
    #: True when the map is a substituted placeholder (the file's own map was
    #: missing or could not be loaded), so its q / phi values are not the file's.
    is_default = False

    def __init__(self, fname=None, root_key="/xpcs/qmap"):
        self.root_key = root_key
        self.fname = fname

        # Initialize caching structures first
        self._qmap_cache = None
        self._qbin_cache = {}
        self._extent_cache = None

        # Load dataset and handle errors gracefully
        try:
            self.load_dataset()
            self.extent = self.get_detector_extent()

            # Compute qmap and qbin labels
            self.qmap, self.qmap_units = self.compute_qmap()
            self.qbin_labels = self.create_qbin_labels()
        except MemoryError:
            raise  # never substitute a default Q-map for it
        except Exception as e:
            logger.error(f"Failed to initialize QMap for {fname}: {e}")
            # Create minimal fallback
            self._create_minimal_fallback()

    def load_dataset(self):
        info = {}
        # Optimize to read all keys in single file operation using connection pool
        try:
            with _connection_pool.get_connection(self.fname, "r") as f:
                # Check if qmap group exists
                qmap_path = key_map["nexus"]["mask"]  # Get base path for qmap
                qmap_group = qmap_path.rsplit("/", 1)[0]  # Extract qmap group path

                if qmap_group not in f:
                    logger.warning(
                        f"QMap group '{qmap_group}' not found in {self.fname}, creating default qmap"
                    )
                    return self._create_default_qmap()

                # Batch read all required keys in one file operation
                for key in _QMAP_FILE_KEYS:
                    try:
                        path = key_map["nexus"][key]
                        if path in f:
                            info[key] = f[path][()]
                        else:
                            logger.warning(
                                f"QMap key '{key}' not found in {self.fname}, using default"
                            )
                            info[key] = self._get_default_value(key)
                    except MemoryError:
                        raise
                    except Exception as e:
                        logger.warning(
                            f"Error reading qmap key '{key}' from {self.fname}: {e}"
                        )
                        info[key] = self._get_default_value(key)

            # A scalar stored as a one-element array (any rank) is that scalar; a
            # longer array raises here and is reported by the fallback below. The
            # NumPy scalar (not .item()'s Python float) keeps the dtype semantics
            # of a file that stores the same value as a scalar.
            for key in _SCALAR_CALIBRATION:
                if key in info and np.ndim(info[key]) > 0:
                    info[key] = np.asarray(info[key]).reshape(())[()]

            # Post-process data after reading all at once
            # Handle division by zero for X_energy
            if info["X_energy"] != 0:
                info["k0"] = 2 * np.pi / (12.398 / info["X_energy"])
            else:
                info["k0"] = 0.0  # or np.nan if preferred for invalid energy
            if isinstance(info["map_names"][0], bytes):
                info["map_names"] = [item.decode("utf-8") for item in info["map_names"]]
            if isinstance(info["map_units"][0], bytes):
                info["map_units"] = [_decode_unit(item) for item in info["map_units"]]
            else:
                info["map_units"] = [
                    _normalize_unit(item) for item in info["map_units"]
                ]

            # Ensure beam center values are proper Python floats to avoid "invalid index to scalar variable" errors
            # HDF5 can return various numpy scalar types that may not work correctly in arithmetic operations
            if "bcx" in info:
                info["bcx"] = float(info["bcx"])
            if "bcy" in info:
                info["bcy"] = float(info["bcy"])

            # Ensure dynamic_num_pts and static_num_pts are properly formatted arrays
            # They should be [n_dim0, n_dim1] but may be stored as scalars in some files
            if "dynamic_num_pts" in info:
                info["dynamic_num_pts"] = self._normalize_num_pts(
                    info["dynamic_num_pts"], info.get("dplist", [])
                )
            if "static_num_pts" in info:
                info["static_num_pts"] = self._normalize_num_pts(
                    info["static_num_pts"], info.get("splist", [])
                )

            self.__dict__.update(info)
            self.is_loaded = True
            return info

        except MemoryError:
            raise
        except Exception as e:
            logger.error(
                f"Failed to load qmap from {self.fname}: {e!r}; substituting a "
                "DEFAULT calibration and partition: its q / phi values are NOT "
                "this file's (QMap.is_default)"
            )
            return self._create_default_qmap()

    def _normalize_num_pts(self, num_pts, corresponding_list):
        """
        Normalize num_pts to be a 2-element array [n_dim0, n_dim1].

        Args:
            num_pts: Can be a scalar or array from HDF5
            corresponding_list: The corresponding phi/angle list to infer second dimension

        Returns:
            np.ndarray: [n_dim0, n_dim1] format
        """
        # Convert to numpy array first
        num_pts_array = np.asarray(num_pts)

        if num_pts_array.ndim == 0:
            # Scalar case: need to infer 2D structure
            n_dim0 = int(num_pts_array)
            n_dim1 = len(corresponding_list) if len(corresponding_list) > 0 else 1
            return np.array([n_dim0, n_dim1])
        if num_pts_array.ndim == 1 and len(num_pts_array) >= 2:
            # Already in correct format
            return num_pts_array[:2]  # Take first 2 elements
        if num_pts_array.ndim == 1 and len(num_pts_array) == 1:
            # 1-element array, treat as scalar
            n_dim0 = int(num_pts_array[0])
            n_dim1 = len(corresponding_list) if len(corresponding_list) > 0 else 1
            return np.array([n_dim0, n_dim1])
        # Fallback: assume it's total number of bins
        total_bins = int(num_pts_array.flat[0])
        n_dim1 = len(corresponding_list) if len(corresponding_list) > 0 else 1
        n_dim0 = total_bins // n_dim1 if n_dim1 > 0 else total_bins
        return np.array([n_dim0, n_dim1])

    def _get_default_value(self, key):
        """Get default values for missing qmap keys."""
        defaults = {
            "mask": np.ones(
                (DEFAULT_DETECTOR_SIZE, DEFAULT_DETECTOR_SIZE), dtype=np.int32
            ),
            "dqmap": np.ones(
                (DEFAULT_DETECTOR_SIZE, DEFAULT_DETECTOR_SIZE), dtype=np.int32
            ),
            "sqmap": np.ones(
                (DEFAULT_DETECTOR_SIZE, DEFAULT_DETECTOR_SIZE), dtype=np.int32
            ),
            "dqlist": np.linspace(0.01, 0.1, 10),
            "sqlist": np.linspace(0.01, 0.1, 10),
            "dplist": np.linspace(0, 360, 36),
            "splist": np.linspace(0, 360, 36),
            "bcx": float(DEFAULT_BEAM_CENTER),
            "bcy": float(DEFAULT_BEAM_CENTER),
            "X_energy": 8.0,
            "pixel_size": 75e-6,
            "det_dist": 5.0,
            "dynamic_num_pts": np.array([10, 1]),
            "static_num_pts": np.array([10, 1]),
            "static_index_mapping": np.arange(10),
            "dynamic_index_mapping": np.arange(10),
            "map_names": ["q", "phi"],
            "map_units": [Q_UNIT_DISPLAY, "degree"],
        }
        return defaults.get(key, np.array([0]))

    def _create_default_qmap(self):
        """Create a minimal default qmap when file doesn't have qmap data."""
        logger.warning(
            f"Using a DEFAULT qmap for {self.fname}: its calibration and q / phi "
            "values are placeholders, not this file's"
        )
        self.is_default = True

        info = {}
        for key in [
            "mask",
            "dqmap",
            "sqmap",
            "dqlist",
            "sqlist",
            "dplist",
            "splist",
            "bcx",
            "bcy",
            "X_energy",
            "static_index_mapping",
            "dynamic_index_mapping",
            "pixel_size",
            "det_dist",
            "dynamic_num_pts",
            "static_num_pts",
            "map_names",
            "map_units",
        ]:
            info[key] = self._get_default_value(key)

        info["k0"] = 2 * np.pi / (12.398 / info["X_energy"])

        # Ensure beam center values are proper Python floats
        info["bcx"] = float(info["bcx"])
        info["bcy"] = float(info["bcy"])

        # Ensure num_pts are in correct format
        info["dynamic_num_pts"] = self._normalize_num_pts(
            info["dynamic_num_pts"], info.get("dplist", [])
        )
        info["static_num_pts"] = self._normalize_num_pts(
            info["static_num_pts"], info.get("splist", [])
        )

        self.__dict__.update(info)
        self.is_loaded = True
        return info

    def _create_minimal_fallback(self):
        """Create absolute minimal qmap when everything fails."""
        self.mask = np.ones((10, 10), dtype=np.int32)
        self.bcx = 5.0  # Small value for minimal 10x10 detector
        self.bcy = 5.0  # Small value for minimal 10x10 detector
        self.pixel_size = 75e-6
        self.det_dist = 5.0
        self.X_energy = 8.0
        self.k0 = 2 * np.pi / (12.398 / self.X_energy)
        self.extent = (-0.01, 0.01, -0.01, 0.01)
        self.qmap = {"q": np.ones((10, 10))}
        self.qmap_units = {"q": Q_UNIT_DISPLAY}
        self.qbin_labels = [f"q=0.01 {Q_UNIT_DISPLAY}"]

        # Add critical missing attributes for reshape_phi_analysis
        self.sqlist = np.linspace(0.01, 0.1, 10)
        self.splist = np.linspace(0, 360, 10)
        self.dqlist = np.linspace(0.01, 0.1, 10)
        self.dplist = np.linspace(0, 360, 10)
        self.static_index_mapping = np.arange(10)
        self.dynamic_index_mapping = np.arange(10)
        self.static_num_pts = np.array([10, 1])
        self.dynamic_num_pts = np.array([10, 1])
        self.dqmap = np.ones((10, 10), dtype=np.int32)
        self.sqmap = np.ones((10, 10), dtype=np.int32)
        self.map_names = ["q", "phi"]
        self.map_units = [Q_UNIT_DISPLAY, "degree"]
        self.is_loaded = False
        self.is_default = True
        logger.error(
            f"Created a minimal FALLBACK qmap for {self.fname}: a 10x10 detector "
            "with placeholder calibration; its q / phi values are NOT this file's"
        )

    def reshape_phi_analysis(self, compressed_data_raw, label="data", mode="saxs_1d"):
        """
        the saxs1d and stability data are compressed. the values of the empty
        static bins are not saved. this function reshapes the array and fills
        the empty bins with nan. nanmean is performed to get the correct
        results;
        """
        assert mode in ("saxs_1d", "stability")

        # Defensive check for static_index_mapping
        if (
            not hasattr(self, "static_index_mapping")
            or self.static_index_mapping is None
        ):
            logger.warning(
                f"Missing static_index_mapping in QMap for {self.fname}, using fallback"
            )
            return self._fallback_reshape_phi_analysis(compressed_data_raw, label, mode)

        # Ensure static_index_mapping is a numpy array
        if not isinstance(self.static_index_mapping, np.ndarray):
            logger.warning(
                f"static_index_mapping is not a numpy array in QMap for {self.fname}, using fallback"
            )
            return self._fallback_reshape_phi_analysis(compressed_data_raw, label, mode)

        # Check if arrays have compatible sizes
        try:
            num_samples = compressed_data_raw.size // self.static_index_mapping.size
            assert (
                num_samples * self.static_index_mapping.size == compressed_data_raw.size
            )
        except (AttributeError, ZeroDivisionError, AssertionError) as e:
            logger.warning(
                f"Size mismatch in QMap for {self.fname}: {e}, using fallback"
            )
            return self._fallback_reshape_phi_analysis(compressed_data_raw, label, mode)

        # Check required attributes exist
        for attr in ["sqlist", "splist"]:
            if not hasattr(self, attr) or getattr(self, attr) is None:
                logger.warning(
                    f"Missing attribute {attr} in QMap for {self.fname}, using fallback"
                )
                return self._fallback_reshape_phi_analysis(
                    compressed_data_raw, label, mode
                )

        shape = (num_samples, len(self.sqlist), len(self.splist))
        compressed_data = compressed_data_raw.reshape(num_samples, -1)

        # Always expand through static_index_mapping (also for a single azimuth
        # bin) so empty static bins stay NaN and the result aligns with sqlist.
        full_data = np.full((shape[0], shape[1] * shape[2]), fill_value=np.nan)
        for i in range(num_samples):
            full_data[i, self.static_index_mapping] = compressed_data[i]
        full_data = full_data.reshape(shape)

        # Handle empty slice warning by avoiding the problematic call when data is all NaN
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=RuntimeWarning, message=".*Mean of empty slice.*"
            )
            warnings.filterwarnings("ignore", message="Mean of empty slice")
            # Also use numpy error state suppression as backup
            with np.errstate(all="ignore"):
                avg = np.nanmean(full_data, axis=2)

        if mode == "saxs_1d":
            if num_samples != 1:
                logger.warning(
                    f"saxs1d mode expects 1 sample but got {num_samples}, using fallback for {self.fname}"
                )
                return self._fallback_reshape_phi_analysis(
                    compressed_data_raw, label, mode
                )
            if shape[2] > 1:
                saxs1d = np.concatenate([avg[..., None], full_data], axis=-1)
                saxs1d = saxs1d[0].T  # shape: (num_lines + 1, num_q)
                labels = [f"{label}_{n + 1}" for n in range(shape[2])]
                labels = [label, *labels]
            else:
                saxs1d = avg.reshape(1, -1)  # shape: (1, num_q)
                labels = [label]
            saxs1d_info = {
                "q": self.sqlist,
                "Iq": saxs1d,
                "phi": self.splist,
                "num_lines": shape[2],
                "labels": labels,
                "data_raw": compressed_data_raw,
            }
            return saxs1d_info
        if mode == "stability":  # saxs1d_segments
            # avg shape is (num_samples, num_q)
            return avg
        return None

    def _fallback_reshape_phi_analysis(
        self, compressed_data_raw, label="data", mode="saxs_1d"
    ):
        """Fallback method when normal reshape fails."""
        data = (
            np.array(compressed_data_raw)
            if not isinstance(compressed_data_raw, np.ndarray)
            else compressed_data_raw
        )

        if mode == "saxs_1d":
            # For saxs_1d, return simple structure
            if data.size == 0:
                data = np.ones(10) * 0.1  # Minimal default values

            # Ensure data is at least 1D with 10 points to match sqlist
            if data.size < 10:
                padded_data = np.zeros(10)
                padded_data[: data.size] = data.flatten()
                data = padded_data

            saxs1d_info = {
                "q": getattr(self, "sqlist", np.linspace(0.01, 0.1, 10)),
                "Iq": data.reshape(1, -1),
                "phi": getattr(self, "splist", np.array([0])),
                "num_lines": 1,
                "labels": [label],
                "data_raw": compressed_data_raw,
            }
            return saxs1d_info
        if mode == "stability":
            # For stability mode, return reshaped data
            if data.size == 0:
                data = np.ones((1, 10)) * 100  # Minimal default values
            return data.reshape(1, -1) if data.ndim == 1 else data

        return data

    def get_detector_extent(self):
        """
        Optimized detector extent calculation with caching.
        get the angular extent on the detector, for saxs2d, qmap/display;
        :return:
        """
        # Check cache first
        if hasattr(self, "_extent_cache") and self._extent_cache is not None:
            return self._extent_cache

        shape = self.mask.shape
        # Pre-compute pixel-to-q conversion factor
        pix2q = self.pixel_size / self.det_dist * self.k0

        # Vectorized extent calculation
        qx_min = (0 - self.bcx) * pix2q
        qx_max = (shape[1] - self.bcx) * pix2q
        qy_min = (0 - self.bcy) * pix2q
        qy_max = (shape[0] - self.bcy) * pix2q

        extent = (qx_min, qx_max, qy_min, qy_max)

        # Cache the result
        self._extent_cache = extent
        return extent

    def get(self, key, default=None):
        """Provide dictionary-like access to QMap attributes."""
        return getattr(self, key, default)

    def get_qmap_at_pos(self, x, y):
        shape = self.mask.shape
        if x < 0 or x >= shape[1] or y < 0 or y >= shape[0]:
            return None
        qmap, qmap_units = self.qmap, self.qmap_units
        result = ""
        for key in self.qmap:
            if key in ["x", "y"]:
                result += f" {key}={qmap[key][y, x]:.0f} {qmap_units[key]},"
            elif key in ["q", "qy", "phi", "alpha"]:
                result += f" {key}={qmap[key][y, x]:.3f} {qmap_units[key]},"
            elif key in ["qx", "qr"]:
                # GIXPCS values need higher precision (6 decimals)
                result += f" {key}={qmap[key][y, x]:.6f} {qmap_units[key]},"
            else:
                result += f" {key}={qmap[key][y, x]} {qmap_units[key]},"
        return result[:-1]

    def create_qbin_labels(self):
        if self.map_names == ["q", "phi"]:
            label_0 = [f"q={x:.5f} {self.map_units[0]}" for x in self.dqlist]
            label_1 = [f"φ={y:.1f} {self.map_units[1]}" for y in self.dplist]
        elif self.map_names == ["x", "y"]:
            label_0 = [f"x={x:.1f} {self.map_units[0]}" for x in self.dqlist]
            label_1 = [f"y={y:.1f} {self.map_units[1]}" for y in self.dplist]
        else:
            name0, name1 = self.map_names
            label_0 = [f"{name0}={x:.3f} {self.map_units[0]}" for x in self.dqlist]
            label_1 = [f"{name1}={y:.3f} {self.map_units[1]}" for y in self.dplist]

        if self.dynamic_num_pts[1] == 1:
            return label_0
        combined_list = []
        for item_a in label_0:
            for item_b in label_1:
                combined_list.append(f"{item_a}, {item_b}")
        return combined_list

    def get_qbin_label(self, qbin: object, append_qbin: bool = False) -> str:
        if (
            isinstance(qbin, bool)
            or not isinstance(qbin, (int, float, np.integer, np.floating))
            or not float(qbin).is_integer()  # rejects 1.5, nan and inf
        ):
            return "invalid qbin"
        qbin = int(qbin)
        if not 1 <= qbin <= len(self.dynamic_index_mapping):
            return "invalid qbin"
        qbin_absolute = self.dynamic_index_mapping[qbin - 1]
        if qbin_absolute < 0 or qbin_absolute >= len(self.qbin_labels):
            return "invalid qbin"
        label = self.qbin_labels[qbin_absolute]
        if append_qbin:
            label = f"qbin={qbin}, {label}"
        return label

    def get_qbin_in_qrange(self, qrange, zero_based=True):
        """
        Optimized q-bin selection with improved vectorization and caching.
        """
        # Generate cache key for this q-range selection
        qrange_key = f"qbin_range_{qrange}_{zero_based}"
        if not hasattr(self, "_qbin_cache"):
            self._qbin_cache = {}

        if qrange_key in self._qbin_cache:
            return self._qbin_cache[qrange_key]

        # ``qrange`` is read on the map's FIRST axis whatever it is called (q, qx,
        # x ...) and in that axis' own unit; callers convert it first
        # (``q_range_in_file_unit``). Never widened to "all bins" for a non-q axis.
        # Optimize qlist computation using broadcasting
        qlist = np.broadcast_to(
            self.dqlist[:, np.newaxis], (len(self.dqlist), self.dynamic_num_pts[1])
        )

        if qrange is None:
            qselected = np.ones_like(qlist, dtype=bool)
        else:
            # Vectorized range comparison
            qselected = (qlist >= qrange[0]) & (qlist <= qrange[1])

        qselected_flat = qselected.flatten()

        # A range that matches no bin selects nothing (callers handle empty);
        # only qrange=None means "all bins".
        if not np.any(qselected_flat):
            logger.warning(f"qrange {qrange} matches no q-bin")

        # Vectorized approach to finding valid q-bins
        # Use boolean indexing instead of loops
        index_compressed = np.arange(len(self.dynamic_index_mapping))
        index_nature = self.dynamic_index_mapping

        # Create boolean mask for valid q-bins
        if np.any(index_nature >= len(qselected_flat)) or np.any(index_nature < 0):
            raise ValueError("dynamic_index_mapping contains out-of-bounds indices")
        valid_mask = qselected_flat[index_nature]
        qbin_valid = index_compressed[valid_mask]

        # q-values for exactly the occupied bins in qbin_valid (same mapping and
        # mask), so qvalues[i] labels curve qbin_valid[i] even for sparse maps.
        qvalues = qlist.flatten()[index_nature[valid_mask]]

        if not zero_based:
            qbin_valid = qbin_valid + 1

        result = (qbin_valid, qvalues)

        # Cache the result
        self._qbin_cache[qrange_key] = result
        return result

    def get_qbinlist_at_qindex(self, qindex, zero_based=True):
        # qindex is zero based; index of dyanmic_map_dim0
        assert self.map_names == ["q", "phi"], "only q-phi map is supported"
        qp_idx = np.ones(self.dynamic_num_pts, dtype=int).flatten() * (-1)
        qp_idx[self.dynamic_index_mapping] = np.arange(len(self.dynamic_index_mapping))
        qp_column_at_qindex = qp_idx.reshape(self.dynamic_num_pts)[qindex]
        qbin_list = [int(idx) for idx in qp_column_at_qindex if idx != -1]
        # if zero_based; it returns the numpy array index in g2[:, xx]
        if not zero_based:
            qbin_list = [idx + 1 for idx in qbin_list]
        return qbin_list

    def compute_qmap(self):
        """
        Optimized qmap computation with improved vectorization and memory efficiency.
        """
        # Check if qmap is already computed and cached
        if hasattr(self, "_qmap_cache") and self._qmap_cache is not None:
            return self._qmap_cache

        shape = self.mask.shape

        # Use more efficient data types and vectorized operations
        # Create coordinate arrays more efficiently
        v_offset = np.arange(shape[0], dtype=np.float32) - self.bcy
        h_offset = np.arange(shape[1], dtype=np.float32) - self.bcx
        vg, hg = np.meshgrid(v_offset, h_offset, indexing="ij")

        # Vectorized computation of polar coordinates
        # Use hypot for more accurate radius calculation
        r_pixel = np.hypot(vg, hg)
        r = r_pixel * self.pixel_size

        # Optimized angle calculation with single arctangent
        phi = np.arctan2(vg, hg) * (-1)

        # More efficient alpha calculation
        alpha = np.arctan(r / self.det_dist)

        # Vectorized q-space calculations
        sin_alpha = np.sin(alpha)
        qr = sin_alpha * self.k0

        # Use trigonometric identities for efficiency
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)

        qx = qr * cos_phi
        qy = qr * sin_phi

        # Convert to degrees efficiently
        phi_deg = np.rad2deg(phi)

        # Create absolute pixel-index meshgrids (0..N-1) for status bar display.
        # These are independent of beam center, unlike hg/vg which are offsets.
        pix_y, pix_x = np.meshgrid(
            np.arange(shape[0], dtype=np.int32),
            np.arange(shape[1], dtype=np.int32),
            indexing="ij",
        )

        # Use memory-efficient data types where precision allows
        qmap = {
            "phi": phi_deg,  # Keep as float64 for precision
            "alpha": np.rad2deg(alpha).astype(np.float32),  # displayed in degrees
            "q": qr,  # Keep as float64 for precision
            "qx": qx.astype(np.float32),
            "qy": qy.astype(np.float32),
            "x": pix_x,
            "y": pix_y,
            "r_pixel": r_pixel.astype(np.float32),  # Add this for ROI calculations
        }

        qmap_unit = {
            "phi": "°",
            "alpha": "°",
            "q": Q_UNIT_DISPLAY,
            "qx": Q_UNIT_DISPLAY,
            "qy": Q_UNIT_DISPLAY,
            "x": "pixel",
            "y": "pixel",
            "r_pixel": "pixel",
        }

        # Cache the result for future use
        result = (qmap, qmap_unit)
        self._qmap_cache = result
        return result


def get_hash(fname, root_key="/xpcs/qmap"):
    """Extracts the hash from the HDF5 file."""
    try:
        with _connection_pool.get_connection(fname, "r") as f:
            if root_key in f:
                return f[root_key].attrs.get("hash", fname)
            # If qmap doesn't exist, use filename as hash
            logger.warning(f"QMap not found in {fname}, using filename as hash")
            return fname
    except Exception as e:
        logger.warning(f"Error reading hash from {fname}: {e}")
        return fname


def get_qmap(fname, **kwargs):
    return QMap(fname, **kwargs)


def test_qmap_manager():
    import time

    for _i in range(5):
        t0 = time.perf_counter()
        get_qmap(
            "/net/s8iddata/export/8-id-ECA/MQICHU/projects/2025_0223_boost_corr_nexus/cluster_results1/Z1113_Sanjeeva-h60_a0004_t0600_f008000_r00003_results.hdf"
        )
        get_qmap(
            "/net/s8iddata/export/8-id-ECA/MQICHU/projects/2025_0223_boost_corr_nexus/cluster_results1/Z1113_Sanjeeva-h60_a0004_t0600_f008000_r00003_results2.hdf"
        )
        get_qmap(
            "/net/s8iddata/export/8-id-ECA/MQICHU/projects/2025_0223_boost_corr_nexus/cluster_results1/Z1113_Sanjeeva-h60_a0004_t0600_f008000_r00003_results3.hdf"
        )
        t1 = time.perf_counter()
        logger.debug(f"QMap loading benchmark: {t1 - t0:.3f} seconds")


if __name__ == "__main__":
    test_qmap_manager()
