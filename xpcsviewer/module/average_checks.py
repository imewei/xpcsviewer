"""Pure safety checks shared by every averaging route."""

import contextlib
import os
import stat
import uuid
from collections.abc import Iterable

import h5py
import numpy as np
from h5py import h5l

from xpcsviewer.utils.logging_config import get_logger

logger = get_logger(__name__)


def resolve_entry(path: str) -> str:
    """Return ``path`` with its existing parent resolved and the leaf kept.

    The parent is resolved strictly, so a missing or dangling parent raises
    ``FileNotFoundError`` as the filesystem does. ``os.path.abspath`` would
    collapse ``..`` lexically and non-strict ``realpath`` could turn an invalid
    path into a valid one. A final symlink is deliberately not followed.
    """
    parent = os.path.realpath(os.path.dirname(path) or ".", strict=True)
    return os.path.join(parent, os.path.basename(path))


def check_baseline(
    g2_data, q_idx: int, avg_window: int, avg_blmin: float, avg_blmax: float
) -> tuple[bool, float, str | None]:
    """Test one file's g2 baseline at Q bin ``q_idx`` (zero-based, own Q list).

    Returns ``(accepted, baseline, reason)``. A file without bin ``q_idx`` is
    rejected, never tested on another bin. The window is compared in the
    array's own dtype (a float32 mean equal to a limit passes); only the
    returned value is cast to ``float``.
    """
    n_bins = g2_data.shape[1]
    if not 0 <= q_idx < n_bins:
        return (
            False,
            float("nan"),
            f"has no Q bin {q_idx} (the file has {n_bins} Q bins)",
        )
    baseline = np.mean(g2_data[-avg_window:, q_idx])
    if avg_blmin <= baseline <= avg_blmax:
        return True, float(baseline), None
    reason = f"baseline {float(baseline):.4g} is outside [{avg_blmin}, {avg_blmax}]"
    return False, float(baseline), reason


def note_rejection(rejected: dict[str, str], name, why: str) -> None:
    """Log that ``name`` is left out of the average and record ``why``."""
    logger.warning("average: %s left out: %s", name, why)
    rejected[str(name)] = why


def _same_file(a: str, b: str) -> bool:
    if os.path.exists(a) and os.path.exists(b):
        return os.path.samefile(a, b)
    return os.path.realpath(a) == os.path.realpath(b)


def same_destination(a: str | None, b: str | None) -> bool:
    """True when two jobs' destinations name the same output file.

    The paths are compared as given (a directory entry, even a repointed
    symlink) and by ``samefile``/``realpath``. An unknown destination
    (``None``) matches nothing.
    """
    if a is None or b is None:
        return False
    return os.path.abspath(a) == os.path.abspath(b) or _same_file(a, b)


def check_output_not_input(save_path: str, input_paths: Iterable[str]) -> None:
    """Raise ``ValueError`` when ``save_path`` is (a link to) one of the inputs.

    Each input is compared under both identities: ``abspath`` (what the pooled
    reader opens) and ``resolve_entry`` (what a direct open uses). An operand
    that does not resolve is left out.
    """
    for p in input_paths:
        operands = {os.path.abspath(p)}
        with contextlib.suppress(OSError):
            operands.add(resolve_entry(p))
        if any(_same_file(save_path, operand) for operand in operands):
            raise ValueError(f"output path {save_path} is an input file ({p})")


def fresh_file_mode(directory: str) -> int:
    """Return the permission bits a file created in ``directory`` would get.

    A probe file is created with mode ``0o666`` (so the umask decides) and
    removed again. ``os.umask`` is not used: it is process-wide and not
    thread-safe.
    """
    probe = os.path.join(directory, f".avg-{uuid.uuid4().hex}.mode")
    fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        return stat.S_IMODE(os.fstat(fd).st_mode)
    finally:
        os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(probe)


def assert_destinations_local(staged_path: str, dest_keys: Iterable[str]) -> None:
    """Raise ``ValueError`` unless ``put`` writes only inside ``staged_path``.

    ``dest_keys`` are the HDF5 paths ``put`` will use (aliases already
    translated). Every parent component is resolved from the root; the object
    it resolves to must belong to the staged file and no component may be an
    ``ExternalLink``, which also catches one hidden behind a ``SoftLink``. A
    genuinely absent component ends the walk (``put`` creates the missing
    groups). A link that exists but cannot be resolved fails closed.
    """
    with h5py.File(staged_path, "r") as f:
        for key in dest_keys:
            names = [n for n in key.split("/") if n]
            if not names:
                raise ValueError(f"invalid destination key {key!r}")
            _check_key(f, staged_path, key, names)


def _check_key(f: h5py.File, staged_path: str, key: str, names: list[str]) -> None:
    node: h5py.Group = f["/"]
    for i, name in enumerate(names):
        links = node.id.links
        raw = name.encode()
        if not links.exists(raw):
            return
        if links.get_info(raw).type == h5l.TYPE_EXTERNAL:
            raise ValueError(f"destination {key} passes through an external link")
        if i == len(names) - 1:
            return  # the leaf is unlinked and recreated inside its local parent
        try:
            obj = node[name]
        except Exception as err:  # unresolvable link: fail closed
            raise ValueError(f"cannot resolve {name!r} of destination {key}") from err
        if not isinstance(obj, h5py.Group) or obj.file.filename != staged_path:
            raise ValueError(
                f"destination {key} resolves outside the staged file at {name!r}"
            )
        node = obj


# Coordinates each averaged field depends on (fix 4). A later file must match the
# reference file on every one of them.
#   g2, g2_err      dynamic: delays, Q/phi lists, index mapping, layout, axis
#                   names and units
#   G2, IP, IF      dynamic + detector (unnormalised per-pixel sums)
#   saxs_1d         static: Q/phi lists, index mapping, layout, names and units
#   saxs_2d         detector geometry and pixel maps
#   anything else   all of them
_DYNAMIC = (
    "t_el",
    "dqlist",
    "dplist",
    "dynamic_index_mapping",
    "dynamic_num_pts",
    "map_names",
    "map_units",
)
_STATIC = (
    "sqlist",
    "splist",
    "static_index_mapping",
    "static_num_pts",
    "map_names",
    "map_units",
)
_DETECTOR = (
    "bcx",
    "bcy",
    "det_dist",
    "pixel_size",
    "X_energy",
    "mask",
    "dqmap",
    "sqmap",
)
_FIELD_COORDS = {
    "g2": _DYNAMIC,
    "g2_err": _DYNAMIC,
    "G2": _DYNAMIC + _DETECTOR,
    "IP": _DYNAMIC + _DETECTOR,
    "IF": _DYNAMIC + _DETECTOR,
    "saxs_1d": _STATIC,
    "saxs_2d": _DETECTOR,
}
# identities (index mappings, pixel maps, counts, names, units) compare exactly;
# continuous values (delays, Q, angles, geometry) within a relative tolerance
_EXACT = frozenset(
    {
        "dynamic_index_mapping",
        "static_index_mapping",
        "dynamic_num_pts",
        "static_num_pts",
        "map_names",
        "map_units",
        "mask",
        "dqmap",
        "sqmap",
    }
)
_RTOL = 1e-6


def coords_of(xf, fields) -> dict:
    """Every coordinate the ``fields`` depend on, read from ``xf`` or ``xf.qmap``.

    ``dynamic_index_mapping`` and ``static_index_mapping`` exist only on the
    qmap (``XpcsFile.__getattr__`` does not forward them). A name that resolves
    nowhere is ``None``.
    """
    names: list[str] = []
    for field in fields:
        names += _FIELD_COORDS.get(field, _DYNAMIC + _STATIC + _DETECTOR)
    coords = {}
    for name in dict.fromkeys(names):
        value = getattr(xf, name, None)
        if value is None:
            value = getattr(getattr(xf, "qmap", None), name, None)
        coords[name] = value
    return coords


def same_coord(name: str, a, b) -> bool:
    """True when coordinate ``name`` has the same value in both files.

    Shapes are compared first (never broadcast). Floats compare with
    ``rtol=1e-6, atol=0`` and ``NaN`` equal to ``NaN``; identities, integers,
    names and units compare exactly. A value present in only one file differs.
    """
    if a is None or b is None:
        return a is None and b is None
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if name not in _EXACT and a.dtype.kind in "fc" and b.dtype.kind in "fc":
        return bool(np.allclose(a, b, rtol=_RTOL, atol=0, equal_nan=True))
    return bool(np.array_equal(a, b))


def accept_coords(ref: dict, path: str, coords: dict) -> str | None:
    """Accept ``coords`` against the reference, or say which coordinate differs.

    The first call fills ``ref`` with ``path`` and ``coords`` (that file becomes
    the reference) and accepts. Later calls return ``None`` when every
    coordinate matches, else a reason naming the first mismatching one.
    """
    coords = coords or {}
    if not ref:
        ref.update(path=path, coords=coords)
        return None
    ref_coords = ref["coords"]
    for name in dict.fromkeys([*ref_coords, *coords]):
        if not same_coord(name, ref_coords.get(name), coords.get(name)):
            return f"coordinate {name} does not match the reference {ref['path']}"
    return None


def g2_partial_problem(values, errors, labels, g2_shape) -> str | None:
    """Why the partial g2 of one file is unusable, or ``None``.

    ``errors`` and ``labels`` may be ``None``. NaN and inf entries are allowed.
    """
    shape, g2_shape = np.shape(values), tuple(g2_shape)
    if len(shape) != 3:
        return f"values are {len(shape)}-D, expected (segments, lags, Q)"
    if shape[1:] != g2_shape:
        return f"values shape {shape} does not match g2 shape {g2_shape}"
    # by stored dtype: b"1.5" and complex both convert to float without raising
    dtype = np.asarray(values).dtype
    if dtype.kind not in "iuf":
        return f"values are not numeric ({dtype})"
    if errors is not None:
        if np.shape(errors) != shape:
            return (
                f"errors shape {np.shape(errors)} does not match values shape {shape}"
            )
        dtype = np.asarray(errors).dtype
        if dtype.kind not in "iuf":
            return f"errors are not numeric ({dtype})"
    if labels is not None:
        if np.ndim(labels) != 1:
            return "labels are not 1-D"
        if len(labels) != shape[0]:
            return f"{len(labels)} labels for {shape[0]} segments"
    return None
