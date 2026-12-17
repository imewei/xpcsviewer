"""Atomic, no-clobber publication of a file written by a callback.

``publish_file`` writes to a temporary file next to the destination and then
publishes it with ``os.link`` (fails if the name exists) or ``os.replace``
(only for a destination the caller confirmed, or a blanket overwrite). The
identity rule is shared by every consumer: a supplied ``confirmed_identity`` is
compared first, and ``None`` never means "confirmed".
"""

from __future__ import annotations

import contextlib
import os
import stat
import uuid
from collections.abc import Callable, Iterable

from xpcsviewer.module.average_checks import fresh_file_mode
from xpcsviewer.utils.export_guard import ExportGuard

FileIdentity = tuple[int, int, int]  # (st_dev, st_ino, st_mtime_ns)


_STAGING_ATTEMPTS = 8


def _new_token() -> str:
    return uuid.uuid4().hex


def file_identity(path: str | os.PathLike[str] | int) -> FileIdentity | None:
    """Identity of the file at ``path`` or open on that descriptor, None if absent.

    Symlinks are followed.
    """
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return (st.st_dev, st.st_ino, st.st_mtime_ns)


def check_file_name(path: str | os.PathLike[str]) -> None:
    """Refuse a destination spelled as a directory: a trailing separator, or a last
    component of ``.`` or ``..``.

    Such a spelling makes the OS resolve a symlink at that name, so an existing
    (even dangling) link would pass an ``os.path.lexists`` check as absent and have
    its target created without a replace flag.

    Raises:
        ValueError: ``path`` ends in a separator, ``.`` or ``..``.
    """
    text = os.fspath(path)
    norm = text.replace(os.sep, "/")  # an altsep is already "/"
    if norm.endswith("/") or norm.rsplit("/", 1)[-1] in (".", ".."):
        raise ValueError(
            f"{text!r} is spelled as a directory (trailing separator, '.' or '..'); "
            "name the file itself"
        )


_MAX_LINK_HOPS = 40


def _check_link_chain(text: str) -> None:
    """Every link of the final component's chain must name a file, not a directory,
    and sit in a directory that exists: each hop's target text obeys
    ``check_file_name`` and its parent (resolved from the link's own directory) is a
    directory. Only the last hop's file name may be absent. A loop, or more than
    ``_MAX_LINK_HOPS`` hops, is refused.

    ``realpath`` collapses ``missing/.`` to ``missing``, which the publisher would
    then create as a regular file the OS cannot open through the link.
    """
    current = text
    for _ in range(_MAX_LINK_HOPS):
        if not os.path.islink(current):
            return
        target = os.readlink(current)
        try:
            check_file_name(target)
        except ValueError as exc:
            raise ValueError(f"{text!r}: the link {current!r} targets {exc}") from None
        hop = os.path.join(os.path.dirname(current), target)
        parent = os.path.dirname(hop)
        if not os.path.isdir(parent or "."):
            raise ValueError(
                f"{text!r}: the link {current!r} points into {parent!r}, which is not "
                "an existing directory"
            )
        current = hop
    raise ValueError(f"{text!r}: a loop of links, or more than {_MAX_LINK_HOPS} hops")


def check_destination(path: str | os.PathLike[str]) -> None:
    """``check_file_name`` plus: the parent must be a directory as the OS resolves
    the spelling (``''`` is the working directory).

    ``missing/../link`` fails in the OS (so ``os.path.lexists`` says absent) but
    ``os.path.realpath`` collapses it lexically to ``link``, whose dangling target
    would then be created. Symlinked parents and real ``..`` components pass. An
    existing directory is refused too: no file can replace it. So is a destination
    that the OS and ``realpath`` resolve to different files, or one the OS cannot
    resolve whose ``realpath`` names an existing file (``link -> spare.pdf/.``,
    ``alias/../r.pdf``). A dangling link and a new name pass.

    Raises:
        ValueError: ``path`` is spelled as a directory or is one, or its parent is
            not one.
    """
    check_file_name(path)
    text = os.fspath(path)
    if os.path.isdir(text):  # os.replace cannot replace it, after the work is done
        raise ValueError(f"{text!r} is a directory; name a file")
    parent = os.path.dirname(text)
    if not os.path.isdir(parent or "."):
        raise ValueError(
            f"{text!r}: its parent {parent!r} is not an existing directory as "
            "spelled (a '..' after a missing name is not collapsed)"
        )
    _check_link_chain(text)
    # One principle: as spelled, the OS must reach the file the publisher operates on
    # (``realpath``). It collapses ``..`` after a name the OS cannot walk through
    # (ENOTDIR, ELOOP, a missing name) lexically, onto a file the OS cannot open.
    real = os.path.realpath(text)
    if os.path.exists(text):
        if not os.path.exists(real) or not os.path.samefile(text, real):
            raise ValueError(
                f"{text!r} does not lead to the file it is resolved to ({real!r})"
            )
    elif text and os.path.lexists(real):  # "" is the working directory, not a file
        raise ValueError(
            f"{text!r} cannot be opened as spelled, but resolves to {real!r}"
        )


def publish_file(
    destination: str | os.PathLike[str],
    write: Callable[[str], None],
    *,
    replace: bool = False,
    input_paths: Iterable[str] = (),
    input_identities: Iterable[tuple[int, int]] = (),
    confirmed_identity: FileIdentity | None = None,
) -> None:
    """Write via ``write(tmp_path)`` and publish the result at ``destination``.

    Raises ``ValueError`` for ``confirmed_identity`` without ``replace``,
    ``ExportCollisionError`` if the destination aliases an input (before or
    after the write), and ``FileExistsError`` if the destination changed
    after the caller confirmed it or, without ``replace``, already exists.
    The temporary file is always removed.
    """
    if confirmed_identity is not None and not replace:
        raise ValueError("confirmed_identity requires replace=True")
    input_paths = tuple(input_paths)  # ExportGuard consumes its argument
    input_identities = tuple(input_identities)
    given = os.fspath(destination)
    destination = os.path.realpath(given)

    ExportGuard(input_paths, input_identities).claim(destination)
    directory, name = os.path.split(destination)
    # Reserve the staging name exclusively: only a file we created is ever unlinked.
    for _ in range(_STAGING_ATTEMPTS):
        tmp = os.path.join(directory, f".{name}.{_new_token()}.tmp")
        try:
            fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError(f"could not reserve a staging file next to {destination}")
    try:
        try:
            if hasattr(os, "fchmod"):  # absent on Windows, which has no umask problem
                os.fchmod(fd, 0o600)  # the umask must not lock the writer out
        finally:
            os.close(fd)
        write(tmp)
        try:
            mode = stat.S_IMODE(os.stat(destination).st_mode)
        except FileNotFoundError:
            mode = fresh_file_mode(directory)
        os.chmod(tmp, mode)
        ExportGuard(input_paths, input_identities).claim(
            destination
        )  # alias made during write
        if os.path.realpath(given) != destination:
            raise FileExistsError(
                f"{given} was retargeted during the write: changed after you "
                "confirmed it"
            )
        if confirmed_identity is not None:
            if file_identity(destination) != confirmed_identity:
                raise FileExistsError(
                    f"{destination} changed after you confirmed replacing it"
                )
            os.replace(tmp, destination)
        elif replace and file_identity(destination) is not None:
            os.replace(tmp, destination)
        else:
            try:
                os.link(tmp, destination)
            except FileExistsError:
                raise
            except OSError as exc:  # no hard links here: cannot publish no-clobber
                raise OSError(
                    exc.errno,
                    f"cannot publish {destination} without overwriting "
                    f"({exc.strerror}); choose another destination",
                ) from exc
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
