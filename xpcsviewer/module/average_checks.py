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
