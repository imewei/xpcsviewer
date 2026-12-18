"""One write gate for every export run.

An export must never write through a path that is really one of its own input
files, or really a file it already wrote earlier in the same run (two names can
reach one file through symlinks or hard links). Every exporter creates one
``ExportGuard`` per run and calls ``claim`` before each write.

A separate run into the same folder overwrites earlier output by design: the
guard only remembers what *this* run wrote.
"""

from __future__ import annotations

import os
import unicodedata
from collections.abc import Iterable


class ExportCollisionError(ValueError):
    """The destination is an input file or an earlier output of this run."""


def _real(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.realpath(os.fspath(path)))


# (directory, folded leaf): the directory is (st_dev, st_ino), or its resolved text
_FoldedKey = tuple[str | tuple[int, int], str]


def _folded(path: str | os.PathLike[str], is_input: bool = False) -> _FoldedKey:
    """(directory, file name) with the name in NFC and case-folded: two names that
    are equal here are one entry on a case-insensitive or normalizing file system.

    The directory is its (st_dev, st_ino), so two spellings of one directory (a
    case-insensitive volume, a link, a bind) are one; an absent directory, or a
    file system without inode numbers, falls back to its resolved text. Any other
    error from ``stat`` (ELOOP, ENOTDIR, EACCES, ...) refuses, except for an input
    (``is_input``), whose obsolete path may now run below a file: its captured inode
    still guards it, so ENOTDIR also falls back to the text.
    """
    directory, name = os.path.split(os.path.realpath(os.fspath(path)))
    leaf = unicodedata.normalize("NFC", name).casefold()
    try:
        st = os.stat(directory or ".")
    except FileNotFoundError:
        return os.path.normcase(directory), leaf
    except NotADirectoryError:
        if is_input:
            return os.path.normcase(directory), leaf
        raise ExportCollisionError(
            f"refusing to write {os.fspath(path)}: its directory cannot be "
            "opened as spelled (Not a directory)"
        ) from None
    except OSError as exc:
        raise ExportCollisionError(
            f"refusing to write {os.fspath(path)}: its directory cannot be "
            f"opened as spelled ({exc.strerror})"
        ) from None
    if not st.st_ino:
        return os.path.normcase(directory), leaf
    return (st.st_dev, st.st_ino), leaf


def _same_file(a: str, b: str) -> bool:
    """True for one file reached by two names (also catches hard links).

    Compared by device and inode only when both inodes are known: a file system
    without inode numbers (0) must not make every file the same file.
    """
    try:
        sa, sb = os.stat(a), os.stat(b)
    except OSError:  # one of them does not exist yet
        return False
    return bool(sa.st_ino and sb.st_ino) and (sa.st_dev, sa.st_ino) == (
        sb.st_dev,
        sb.st_ino,
    )


class ExportGuard:
    """Refuses destinations that alias an input or an earlier output."""

    def __init__(
        self,
        input_paths: Iterable[str | os.PathLike[str]] = (),
        identities: Iterable[tuple[int, int]] = (),
    ) -> None:
        input_paths = list(input_paths)  # an iterator would be spent by the first index
        self._inputs = {_real(p): os.fspath(p) for p in input_paths}
        self._folded_inputs = {_folded(p, True): os.fspath(p) for p in input_paths}
        # (st_dev, st_ino) of inputs that may since have been renamed or moved;
        # an inode of 0 (some Windows file systems) identifies nothing.
        self._identities = {(d, i) for d, i in identities if i}
        self._written: dict[str, str] = {}
        self._folded_written: dict[_FoldedKey, str] = {}

    def claim(self, path: str | os.PathLike[str], source: str = "") -> str:
        """Register ``path`` as a destination of this run and return it.

        Raises ``ExportCollisionError`` if it resolves to an input file or to a
        destination already claimed in this run. ``source`` names what is being
        written, for the error message.
        """
        path = os.fspath(path)
        key = _real(path)
        for real_input, given in self._inputs.items():
            if key == real_input or _same_file(path, given):
                raise ExportCollisionError(
                    f"refusing to write {path}: it is the input file {given}"
                )
        if self._identities:
            try:
                st = os.stat(path)
            except OSError:  # does not exist yet
                st = None
            if st is not None and (st.st_dev, st.st_ino) in self._identities:
                raise ExportCollisionError(
                    f"refusing to write {path}: it is an input file that was "
                    "renamed or moved after it was read"
                )
        for real_out, earlier in self._written.items():
            if key == real_out or _same_file(path, real_out):
                raise ExportCollisionError(
                    f"refusing to write {path}: already written in this run "
                    f"by {earlier or 'an earlier export'}"
                    + (f", now requested by {source}" if source else "")
                )
        # Letter case and Unicode form: on a case-insensitive volume (macOS, Windows)
        # two absent names that differ only so are one file, which no inode compares
        # can show before the first write. Refused on every file system alike.
        folded = _folded(path)
        for known, other in (
            *self._folded_inputs.items(),
            *self._folded_written.items(),
        ):
            if folded == known and key != _real(other):
                raise ExportCollisionError(
                    f"refusing to write {path}: its name differs from {other} only "
                    "in letter case or Unicode form, so a case-insensitive file "
                    "system would treat them as one file (refused everywhere)"
                )
        self._written[key] = source
        self._folded_written[folded] = path
        return path
