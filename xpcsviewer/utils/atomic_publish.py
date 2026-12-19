"""Atomic, no-clobber publication of a file written by a callback.

``publish_file`` writes to a temporary file next to the destination and then
publishes it with ``os.link`` (fails if the name exists) or ``os.replace``
(only for a destination the caller confirmed, or a blanket overwrite). The
identity rule is shared by every consumer: a supplied ``confirmed_identity`` is
compared first, and ``None`` never means "confirmed".
"""

from __future__ import annotations

import errno
import os
import stat
import uuid
from collections.abc import Callable, Iterable
from typing import NamedTuple

from xpcsviewer.module.average_checks import fresh_file_mode
from xpcsviewer.utils.export_guard import ExportGuard
from xpcsviewer.utils.logging_config import get_logger


class FileIdentity(NamedTuple):
    """What a user confirmed replacing: ``os.stat`` fields, compared whole.

    ctime cannot be set from user space (os.utime itself bumps it), so any change to
    the file or its metadata after a confirmation (a rewrite with the mtime put back,
    chmod, touch, a new hard link) changes the token: the confirmed-overwrite check
    fails closed. Not a hash. Equal to the plain 5-tuple of the same values.

    Limit: on Windows, Python 3.12 reports the creation time where POSIX reports the
    inode change time, so a same-size rewrite with the mtime put back is not detected.
    """

    dev: int
    ino: int
    mtime_ns: int
    size: int
    ctime_ns: int


logger = get_logger(__name__)


def _identity_of(st: os.stat_result) -> FileIdentity:
    return FileIdentity(
        st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size, st.st_ctime_ns
    )


_STAGING_ATTEMPTS = 8


def _new_token() -> str:
    return uuid.uuid4().hex


def file_identity(path: str | os.PathLike[str] | int) -> FileIdentity | None:
    """Identity token of the file at ``path`` or open on that descriptor, None if
    absent: ``FileIdentity``, (dev, ino, mtime_ns, size, ctime_ns). Symlinks are
    followed. Compared whole for a confirmed overwrite, so any change after the
    confirmation refuses it; the input-alias checks compare only (dev, ino).

    Limit: on Windows the token of an open descriptor and the token of its path can
    differ in the change-time field, so compare only tokens taken the same way. The
    in-place fallback of a confirmed overwrite mixes them and refuses there (it fails
    closed).
    """
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return _identity_of(st)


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


def _refusal(text: str, exc: OSError) -> ValueError:
    name = errno.errorcode.get(exc.errno or 0, str(exc.errno))
    return ValueError(
        f"{text!r} cannot be opened as spelled ({name}: {exc.strerror}); "
        "choose another name"
    )


def _probe(path: str, *, follow: bool = True) -> os.stat_result | None:
    """``os.stat`` / ``os.lstat`` of ``path``: ``None`` only for ENOENT (absent, may be
    created). Every other error (ELOOP, ENOTDIR, ENAMETOOLONG, EACCES, ...) refuses:
    ``os.path.exists`` and ``lexists`` would swallow the errno and call it absent."""
    try:
        return os.stat(path) if follow else os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _refusal(path, exc) from None


def destination_exists(path: str | os.PathLike[str]) -> bool:
    """Whether a no-overwrite export must refuse ``path``: an entry is there (a
    dangling link counts) or the OS cannot say. Only ENOENT means absent; unlike
    ``os.path.lexists`` an ELOOP, ENOTDIR or EACCES does not read as "absent"."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def _require_directory(text: str, parent: str, owner: str = "its parent") -> None:
    """``parent`` (``''`` is the working directory) must be a directory as the OS
    resolves it from the original spelling."""
    try:
        st = os.stat(parent or ".")
    except (FileNotFoundError, NotADirectoryError):
        st = None
    except OSError as exc:
        raise _refusal(text, exc) from None
    if st is None or not stat.S_ISDIR(st.st_mode):
        raise ValueError(
            f"{text!r}: {owner} {parent!r} is not an existing directory as "
            "spelled (a '..' after a missing name is not collapsed)"
        )


def _check_link_chain(text: str) -> None:
    """Every link of the final component's chain must name a file, not a directory,
    and sit in a directory that exists: each hop's target text obeys
    ``check_file_name`` and its parent (resolved from the link's own directory, the
    original spelling) is a directory. Only the last hop's file name may be absent.
    A loop, or more than ``_MAX_LINK_HOPS`` hops, is refused.

    ``realpath`` collapses ``missing/.`` to ``missing``, which the publisher would
    then create as a regular file the OS cannot open through the link.
    """
    current = text
    # _MAX_LINK_HOPS links are followed, then the endpoint is probed: a chain of
    # exactly that many links to a regular file is valid (the kernel allows 40).
    for hops in range(_MAX_LINK_HOPS + 1):
        st = _probe(current, follow=False)
        if st is None or not stat.S_ISLNK(st.st_mode):
            return
        if hops == _MAX_LINK_HOPS:
            break
        target = os.readlink(current)
        try:
            check_file_name(target)
        except ValueError as exc:
            raise ValueError(f"{text!r}: the link {current!r} targets {exc}") from None
        hop = os.path.join(os.path.dirname(current), target)
        _require_directory(
            text, os.path.dirname(hop), f"the link {current!r} points into"
        )
        current = hop
    raise ValueError(f"{text!r}: a loop of links, or more than {_MAX_LINK_HOPS} hops")


_KINDS = (
    (stat.S_ISFIFO, "a FIFO (named pipe)"),
    (stat.S_ISSOCK, "a socket"),
    (stat.S_ISCHR, "a character device"),
    (stat.S_ISBLK, "a block device"),
)


def _require_regular(text: str, st: os.stat_result) -> None:
    """Refuse an existing destination that is not a regular file (``st`` follows the
    link chain; a stat, never an open, so a FIFO cannot block): ``os.replace`` would
    swap the pipe, socket or device entry for an ordinary file."""
    if stat.S_ISDIR(st.st_mode):  # os.replace cannot replace it, after the work
        raise ValueError(f"{text!r} is a directory; name a file")
    if not stat.S_ISREG(st.st_mode):
        kind = next((n for test, n in _KINDS if test(st.st_mode)), "not a regular file")
        raise ValueError(f"{text!r} is {kind}, not a regular file; name another file")


def check_destination(path: str | os.PathLike[str]) -> None:
    """``check_file_name`` plus: the OS must open the spelling, and reach the file the
    publisher operates on (``realpath``).

    Decided by errno, on the original spelling: only ENOENT means "absent, may be
    created"; ELOOP (more than the OS's 40 link traversals), ENOTDIR, ENAMETOOLONG,
    EACCES and every other error refuse. ``os.path.exists`` would call them absent.
    The parent must be a directory (``''`` is the working directory); each hop of a
    final symlink chain must obey the spelling rules and sit in an existing
    directory (``_check_link_chain``). ``missing/../link`` or ``link -> spare.pdf/.``
    fail in the OS but ``realpath`` collapses them lexically onto a file, so an
    existing file the OS reaches must be the same file as ``realpath``, and an absent
    one must not have an existing ``realpath``. Symlinked parents and real ``..``
    components pass, as does a link to an existing regular file (replacing its
    target), a dangling link and a new name.

    Raises:
        ValueError: ``path`` is spelled as a directory or is one, its parent is not
            one, or the OS cannot resolve the spelling.
    """
    check_file_name(path)
    text = os.fspath(path)
    if not text:  # the callers' own format checks give an empty report name its text
        raise ValueError("an empty file name; name the file itself")
    _require_directory(text, os.path.dirname(text))
    _check_link_chain(text)
    st = _probe(text)
    real = os.path.realpath(text)
    if st is not None:
        _require_regular(text, st)
        real_st = _probe(real)
        if real_st is None or not os.path.samestat(st, real_st):
            raise ValueError(
                f"{text!r} does not lead to the file it is resolved to ({real!r})"
            )
    elif _probe(real, follow=False) is not None:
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
    after the caller confirmed it or, without ``replace``, the spelled name is
    already there (a dangling link counts; it is never followed).
    "Changed" is any difference in the whole ``FileIdentity`` (inode, mtime, size,
    ctime), so a chmod, touch or new hard link after the confirmation also
    refuses (fail-closed); ``input_identities`` stay (dev, ino) pairs.
    The temporary file is always removed.
    """
    if confirmed_identity is not None and not replace:
        raise ValueError("confirmed_identity requires replace=True")
    input_paths = tuple(input_paths)  # ExportGuard consumes its argument
    input_identities = tuple(input_identities)
    given = os.fspath(destination)
    destination = os.path.realpath(given)

    ExportGuard(input_paths, input_identities).claim(destination)
    existing = _probe(destination)
    if existing is not None:
        _require_regular(destination, existing)
    # The spelled name, not its resolution: a link (dangling or not) that appeared
    # after the caller's absence check would otherwise be followed, and the target
    # created or hard-linked. The window from here to os.link is the stated limit.
    if not replace and destination_exists(given):
        raise FileExistsError(
            f"{given} already exists (a link counts); pass replace=True to overwrite"
        )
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
        # One stat for the type check and the replace decision (never an open: a
        # FIFO that appeared while ``write`` ran must not be replaced or blocked on).
        # What remains between this probe and os.replace is the shared TOCTOU limit.
        now = _probe(destination)
        if now is not None:
            _require_regular(destination, now)
            # realpath is lexical about "file/.": the spelling the user chose must
            # still open, and open the file just probed (only ENOENT is not an error
            # here either: a vanished spelling is a change, not a new file).
            try:
                same = os.path.samestat(os.stat(given), now)
            except OSError:
                same = False
            if not same:
                raise FileExistsError(
                    f"{given} no longer resolves to the file you confirmed: "
                    "changed after you confirmed it"
                )
        else:
            # a new file: the spelled parent must open and be the resolved parent
            # (realpath is lexical about "missing/..", so the link may be unopenable)
            # (not for a link: it may lead to another directory, its own parent opens
            # by construction, and its chain is checked below)
            try:
                same = os.path.islink(given) or os.path.samestat(
                    os.stat(os.path.dirname(given) or "."), os.stat(directory)
                )
            except OSError:
                same = False
            if not same:
                raise FileExistsError(
                    f"{given} no longer resolves to the directory you chose: "
                    "changed after you confirmed it"
                )
            # a link chain at the leaf must still be one the OS opens (realpath
            # collapses "missing/." onto "missing", which os.link would then create)
            try:
                _check_link_chain(given)
            except ValueError:
                raise FileExistsError(
                    f"{given} no longer resolves to a file you can open: "
                    "changed after you confirmed it"
                ) from None
            # ENOENT is the only acceptable answer for a name about to be created: a
            # hop gained since the entry can make it ELOOP (realpath never sees that),
            # a file that appeared makes it succeed; anything else is fail-closed.
            absent = False
            try:
                os.stat(given)
            except FileNotFoundError:
                absent = True
            except OSError:
                pass
            if not absent:
                raise FileExistsError(
                    f"{given} no longer resolves to a file you can open: "
                    "changed after you confirmed it"
                )
        identity = None if now is None else _identity_of(now)
        if confirmed_identity is not None:
            if identity != confirmed_identity:
                raise FileExistsError(
                    f"{destination} changed after you confirmed replacing it"
                )
            os.replace(tmp, destination)
        elif replace and identity is not None:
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
        # cleanup never replaces the real outcome (a published file, or the error)
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("could not remove the staging file %s: %s", tmp, exc)
