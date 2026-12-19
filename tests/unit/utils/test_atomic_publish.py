import errno
import os
import stat
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.unit.simplemask.conftest import link_text, symlink_or_skip
from xpcsviewer.module.average_checks import fresh_file_mode
from xpcsviewer.utils import atomic_publish
from xpcsviewer.utils.atomic_publish import file_identity, publish_file
from xpcsviewer.utils.export_guard import ExportCollisionError


def put(data):
    return lambda p: Path(p).write_bytes(data)


def test_new_file_published(tmp_path):
    publish_file(str(tmp_path / "a"), put(b"x"))
    assert (tmp_path / "a").read_bytes() == b"x" and len(list(tmp_path.iterdir())) == 1


def test_input_check_and_recheck_both_pass_for_a_plain_new_file(tmp_path):
    src = tmp_path / "in.h5"
    src.write_bytes(b"in")
    publish_file(
        str(tmp_path / "out.h5"), put(b"x"), input_paths=[str(src)]
    )  # no self-collision on the recheck
    assert (tmp_path / "out.h5").read_bytes() == b"x"


def test_no_clobber_when_file_appears_during_write(tmp_path):
    dst = tmp_path / "a"

    def write(p):
        Path(p).write_bytes(b"new")
        dst.write_bytes(b"theirs")

    with pytest.raises(FileExistsError):
        publish_file(str(dst), write)
    assert dst.read_bytes() == b"theirs" and list(tmp_path.iterdir()) == [dst]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
def test_replace_confirmed_destination_keeps_its_mode(tmp_path):
    dst = tmp_path / "a"
    dst.write_bytes(b"old")
    dst.chmod(0o600)
    publish_file(
        str(dst), put(b"new"), replace=True, confirmed_identity=file_identity(dst)
    )
    assert dst.read_bytes() == b"new" and stat.S_IMODE(dst.stat().st_mode) == 0o600


def test_confirmed_destination_replaced_meanwhile_is_not_overwritten(tmp_path):
    dst = tmp_path / "a"
    dst.write_bytes(b"seen")
    seen = file_identity(dst)
    os.link(
        dst, tmp_path / "keep"
    )  # holds the old inode so its number cannot be reused

    def write(p):
        Path(p).write_bytes(b"ours")
        (tmp_path / "theirs").write_bytes(b"theirs")
        os.replace(tmp_path / "theirs", dst)

    with pytest.raises(FileExistsError, match="changed after you confirmed"):
        publish_file(str(dst), write, replace=True, confirmed_identity=seen)
    assert dst.read_bytes() == b"theirs" and sorted(
        p.name for p in tmp_path.iterdir()
    ) == ["a", "keep"]


def test_confirmed_destination_deleted_meanwhile_is_refused(tmp_path):
    dst = tmp_path / "a"
    dst.write_bytes(b"seen")
    seen = file_identity(dst)

    def write(p):
        Path(p).write_bytes(b"ours")
        dst.unlink()

    with pytest.raises(FileExistsError, match="changed after you confirmed"):
        publish_file(str(dst), write, replace=True, confirmed_identity=seen)
    assert (
        not dst.exists() and list(tmp_path.iterdir()) == []
    )  # not recreated, no temp left


def test_confirmed_destination_missing_at_call_is_refused(tmp_path):
    dst = tmp_path / "a"
    dst.write_bytes(b"seen")
    seen = file_identity(dst)
    dst.unlink()
    with pytest.raises(FileExistsError, match="changed after you confirmed"):
        publish_file(str(dst), put(b"ours"), replace=True, confirmed_identity=seen)
    assert list(tmp_path.iterdir()) == []


def test_confirmed_symlink_retargeted_during_write_is_refused(tmp_path):
    old, other, link = tmp_path / "old.h5", tmp_path / "other.h5", tmp_path / "link.h5"
    old.write_bytes(b"old")
    other.write_bytes(b"other")
    symlink_or_skip(link, old)
    seen = file_identity(link)  # identity of old.h5, the file the user confirmed

    def write(p):
        Path(p).write_bytes(b"ours")
        link.unlink()
        symlink_or_skip(link, other)

    with pytest.raises(FileExistsError, match="changed after you confirmed"):
        publish_file(str(link), write, replace=True, confirmed_identity=seen)
    assert (
        old.read_bytes() == b"old"
        and other.read_bytes() == b"other"
        and link.resolve() == other
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "link.h5",
        "old.h5",
        "other.h5",
    ]


def test_confirmed_symlink_retargeted_before_call_is_refused(tmp_path):
    old, other, link = tmp_path / "old.h5", tmp_path / "other.h5", tmp_path / "link.h5"
    old.write_bytes(b"old")
    other.write_bytes(b"other")
    symlink_or_skip(link, old)
    seen = file_identity(link)
    link.unlink()
    symlink_or_skip(link, other)
    with pytest.raises(FileExistsError, match="changed after you confirmed"):
        publish_file(str(link), put(b"ours"), replace=True, confirmed_identity=seen)
    assert other.read_bytes() == b"other"


def test_identity_without_replace_is_a_usage_error(tmp_path):
    dst = tmp_path / "a"
    dst.write_bytes(b"seen")
    with pytest.raises(ValueError, match="replace"):
        publish_file(str(dst), put(b"x"), confirmed_identity=file_identity(dst))
    assert dst.read_bytes() == b"seen"


def test_file_appearing_for_a_name_seen_as_new_survives(tmp_path):
    dst = tmp_path / "a"
    assert file_identity(dst) is None  # the user saw a new name

    def write(p):
        Path(p).write_bytes(b"ours")
        dst.write_bytes(b"theirs")

    with pytest.raises(FileExistsError):
        publish_file(str(dst), write, replace=False, confirmed_identity=None)
    assert dst.read_bytes() == b"theirs" and list(tmp_path.iterdir()) == [dst]


def test_a_confirmation_without_replace_is_refused_before_anything_is_written(
    tmp_path,
):
    dst = tmp_path / "a"
    dst.write_bytes(b"old")
    write = Mock()

    with pytest.raises(ValueError, match="requires replace=True"):
        publish_file(
            str(dst), write, replace=False, confirmed_identity=file_identity(dst)
        )

    write.assert_not_called()
    assert dst.read_bytes() == b"old" and list(tmp_path.iterdir()) == [dst]


def test_blanket_overwrite_replaces_whatever_is_there(tmp_path):
    dst = tmp_path / "a"
    dst.write_bytes(b"old")
    publish_file(str(dst), put(b"new"), replace=True)  # CLI --overwrite: no identity
    assert dst.read_bytes() == b"new"


def test_blanket_overwrite_replaces_a_file_that_appears_meanwhile(tmp_path):
    dst = tmp_path / "a"

    def write(p):
        Path(p).write_bytes(b"ours")
        dst.write_bytes(b"theirs")

    publish_file(
        str(dst), write, replace=True
    )  # no identity: the name exists at publication, so os.replace
    assert dst.read_bytes() == b"ours" and list(tmp_path.iterdir()) == [dst]


def test_failed_write_leaves_previous_file_intact(tmp_path):
    dst = tmp_path / "a"
    dst.write_bytes(b"old")

    def write(p):
        Path(p).write_bytes(b"partial")
        raise OSError(errno.ENOSPC, "full")

    with pytest.raises(OSError, match="full"):
        publish_file(str(dst), write, replace=True)
    assert dst.read_bytes() == b"old" and list(tmp_path.iterdir()) == [dst]


AS_LIST = lambda paths: list(paths)
AS_GENERATOR = lambda paths: (
    p for p in paths
)  # one-shot: ExportGuard would drain it on the first guard
INPUT_FORMS = pytest.mark.parametrize(
    "inputs", [AS_LIST, AS_GENERATOR], ids=["list", "generator"]
)


@INPUT_FORMS
def test_input_alias_refused(tmp_path, inputs):
    src = tmp_path / "in.h5"
    src.write_bytes(b"in")
    dst = tmp_path / "link.h5"
    symlink_or_skip(dst, src)
    with pytest.raises(ExportCollisionError):
        publish_file(str(dst), put(b"x"), replace=True, input_paths=inputs([str(src)]))
    assert src.read_bytes() == b"in"


def test_symlink_destination_is_followed(tmp_path):
    target = tmp_path / "real.h5"
    target.write_bytes(b"old")
    link = tmp_path / "link.h5"
    symlink_or_skip(link, target)
    publish_file(
        str(link), put(b"new"), replace=True, confirmed_identity=file_identity(link)
    )  # identity of the target
    assert link.is_symlink() and target.read_bytes() == b"new"


@INPUT_FORMS
def test_input_alias_created_during_write_refused(tmp_path, inputs):
    src = tmp_path / "in.h5"
    src.write_bytes(b"in")
    dst = tmp_path / "out.h5"

    def write(p):
        Path(p).write_bytes(b"x")
        os.link(src, dst)  # dst becomes a hard link to the input

    with pytest.raises(ExportCollisionError):
        publish_file(str(dst), write, replace=True, input_paths=inputs([str(src)]))
    assert src.read_bytes() == b"in" and not list(tmp_path.glob(".*.tmp"))


def test_new_file_gets_the_fresh_file_mode(tmp_path):
    publish_file(str(tmp_path / "a"), put(b"x"))
    assert stat.S_IMODE((tmp_path / "a").stat().st_mode) == fresh_file_mode(
        str(tmp_path)
    )


def test_no_hard_links_gives_an_actionable_error_and_no_temp(tmp_path, monkeypatch):
    monkeypatch.setattr(
        os, "link", Mock(side_effect=OSError(errno.EPERM, "Operation not permitted"))
    )
    with pytest.raises(OSError, match="choose another destination"):
        publish_file(str(tmp_path / "a"), put(b"x"))
    assert list(tmp_path.iterdir()) == []


def test_pathlike_destination_accepted(tmp_path):
    publish_file(tmp_path / "a", put(b"x"))
    assert (tmp_path / "a").read_bytes() == b"x"


def test_input_alias_before_write_never_calls_write(tmp_path):
    src = tmp_path / "in.h5"
    src.write_bytes(b"in")
    write = Mock()
    with pytest.raises(ExportCollisionError):
        publish_file(str(src), write, replace=True, input_paths=[str(src)])
    write.assert_not_called()
    assert src.read_bytes() == b"in" and list(tmp_path.iterdir()) == [src]


def _tokens(monkeypatch, *values):
    it = iter(values)
    monkeypatch.setattr(atomic_publish, "_new_token", lambda: next(it))


def test_staging_name_collision_retries_and_spares_the_existing_file(
    tmp_path, monkeypatch
):
    bystander = tmp_path / ".a.dead.tmp"
    bystander.write_bytes(b"precious")
    _tokens(monkeypatch, "dead", "beef")
    publish_file(str(tmp_path / "a"), put(b"x"))
    assert bystander.read_bytes() == b"precious"
    assert (tmp_path / "a").read_bytes() == b"x"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".a.dead.tmp", "a"]


def test_staging_name_always_colliding_is_an_error_and_spares_the_file(
    tmp_path, monkeypatch
):
    bystander = tmp_path / ".a.dead.tmp"
    bystander.write_bytes(b"precious")
    monkeypatch.setattr(atomic_publish, "_new_token", lambda: "dead")
    write = Mock()
    with pytest.raises(FileExistsError):
        publish_file(str(tmp_path / "a"), write)
    write.assert_not_called()
    assert bystander.read_bytes() == b"precious"
    assert list(tmp_path.iterdir()) == [bystander]


def test_file_identity_under_a_regular_file_is_none(tmp_path):
    (tmp_path / "f").write_bytes(b"x")
    assert file_identity(tmp_path / "f" / "child") is None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX umask and mode bits")
def test_restrictive_umask_does_not_lock_the_writer_out(tmp_path):
    old = os.umask(0o200)
    try:
        expected = fresh_file_mode(str(tmp_path))
        publish_file(str(tmp_path / "a"), put(b"x"))
    finally:
        os.umask(old)
    assert (tmp_path / "a").read_bytes() == b"x"
    assert stat.S_IMODE((tmp_path / "a").stat().st_mode) == expected
    assert [p.name for p in tmp_path.iterdir()] == ["a"]


def test_close_failure_on_the_reservation_leaves_no_staging_file(tmp_path, monkeypatch):
    real_close, calls = os.close, []

    def close_once_fails(fd):
        real_close(fd)
        if not calls:
            calls.append(fd)
            raise OSError(errno.EIO, "io error")

    monkeypatch.setattr(os, "close", close_once_fails)
    with pytest.raises(OSError, match="io error"):
        publish_file(str(tmp_path / "a"), put(b"x"))
    assert list(tmp_path.iterdir()) == []


def test_publish_refuses_a_destination_with_an_input_identity(tmp_path):
    src = tmp_path / "renamed.h5"
    src.write_bytes(b"source")
    st = os.stat(src)
    with pytest.raises(ExportCollisionError):
        publish_file(
            str(src),
            put(b"new"),
            replace=True,
            input_identities=[(st.st_dev, st.st_ino)],
        )
    assert src.read_bytes() == b"source"
    assert [p.name for p in tmp_path.iterdir()] == ["renamed.h5"]


def test_an_identity_with_a_zero_inode_is_ignored(tmp_path):
    target = tmp_path / "t.h5"
    target.write_bytes(b"old")
    publish_file(
        str(target),
        put(b"new"),
        replace=True,
        input_identities=[(os.stat(target).st_dev, 0)],
    )
    assert target.read_bytes() == b"new"


def _zero_inodes(monkeypatch, *paths):
    """Make ``os.stat`` report inode 0 (as some Windows file systems do) for ``paths``."""
    real_stat = os.stat
    targets = {os.path.realpath(p) for p in paths}

    def stat(path, *args, **kwargs):
        st = real_stat(path, *args, **kwargs)
        if os.path.realpath(path) in targets:
            fields = list(st)
            fields[1] = 0
            return os.stat_result(fields)
        return st

    monkeypatch.setattr(os, "stat", stat)


def test_unknown_inodes_do_not_make_two_files_the_same(tmp_path, monkeypatch):
    source, other = tmp_path / "source.h5", tmp_path / "other.h5"
    source.write_bytes(b"source")
    other.write_bytes(b"other")
    _zero_inodes(monkeypatch, source, other)
    publish_file(
        str(other),
        put(b"new"),
        replace=True,
        input_paths=[str(source)],
        input_identities=[(os.stat(source).st_dev, 0)],
    )
    assert other.read_bytes() == b"new" and source.read_bytes() == b"source"
    with pytest.raises(ExportCollisionError):  # the path still protects it
        publish_file(str(source), put(b"new"), replace=True, input_paths=[str(source)])


# ------------------------------------------------- review round 20


def _fifo(path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("no named pipes on this platform")
    os.mkfifo(path)
    return path


def _socket(path):
    import socket

    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("no Unix sockets on this platform")
    sock = socket.socket(socket.AF_UNIX)
    try:
        sock.bind(str(path))
    except OSError as exc:  # path over the ~108 byte limit, or no permission
        sock.close()
        pytest.skip(f"cannot bind a Unix socket here: {exc}")
    return sock


def _kind(path):
    return stat.S_IFMT(os.lstat(path).st_mode)


def test_a_fifo_destination_is_refused_and_left_alone(tmp_path):
    from xpcsviewer.utils.atomic_publish import check_destination

    target = _fifo(tmp_path / "r.pdf")
    with pytest.raises(ValueError, match="FIFO"):
        check_destination(target)  # a stat, never an open: it must not block
    assert _kind(target) == stat.S_IFIFO


def test_a_symlink_to_a_fifo_is_refused(tmp_path):
    from xpcsviewer.utils.atomic_publish import check_destination

    fifo = _fifo(tmp_path / "pipe")
    link = tmp_path / "r.pdf"
    symlink_or_skip(link, fifo)
    with pytest.raises(ValueError, match="FIFO"):
        check_destination(link)
    assert _kind(fifo) == stat.S_IFIFO and link.is_symlink()


def test_a_unix_socket_destination_is_refused(tmp_path):
    from xpcsviewer.utils.atomic_publish import check_destination

    sock = _socket(tmp_path / "s")
    try:
        with pytest.raises(ValueError, match="socket"):
            check_destination(tmp_path / "s")
        assert _kind(tmp_path / "s") == stat.S_IFSOCK
    finally:
        sock.close()


@pytest.mark.skipif(not os.path.exists("/dev/null"), reason="no /dev/null")
def test_a_device_destination_is_refused():
    from xpcsviewer.utils.atomic_publish import check_destination

    with pytest.raises(ValueError, match="device"):
        check_destination("/dev/null")  # stat only: nothing is opened or written


@pytest.mark.parametrize("make", [_fifo])
def test_publish_file_will_not_replace_a_special_file(tmp_path, make):
    target = make(tmp_path / "r.pdf")

    def write(tmp):
        with open(tmp, "wb") as f:
            f.write(b"x")

    with pytest.raises(ValueError, match="FIFO"):
        publish_file(target, write, replace=True)
    assert _kind(target) == stat.S_IFIFO
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r.pdf"]  # no staging left


def test_a_regular_file_and_a_new_name_still_pass(tmp_path):
    from xpcsviewer.utils.atomic_publish import check_destination

    (tmp_path / "there.pdf").write_bytes(b"x")
    check_destination(tmp_path / "there.pdf")
    check_destination(tmp_path / "new.pdf")


# ------------------------------------------------- review round 21


def _appears(make, dst):
    """A staging callback that writes its file, then makes ``dst`` a special file."""
    made = []

    def write(tmp):
        Path(tmp).write_bytes(b"ours")
        made.append(make(dst))

    write.made = made
    return write


@pytest.mark.parametrize(
    ("replace", "identity"),
    [
        (True, False),  # blanket replace
        (True, True),  # replace of a regular file the user confirmed earlier
        (False, False),  # no overwrite
    ],
    ids=["blanket", "confirmed", "no-overwrite"],
)
def test_a_fifo_appearing_during_staging_survives(tmp_path, replace, identity):
    dst = tmp_path / "r.pdf"
    confirmed = None
    if identity:
        dst.write_bytes(b"before")
        confirmed = file_identity(dst)
        dst.unlink()  # gone again, so the callback's FIFO takes the name
    write = _appears(_fifo, dst)
    with pytest.raises((ValueError, FileExistsError)):
        publish_file(dst, write, replace=replace, confirmed_identity=confirmed)
    assert _kind(dst) == stat.S_IFIFO
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r.pdf"]  # no staging left


def test_a_fifo_replacing_the_confirmed_file_during_staging_survives(tmp_path):
    dst = tmp_path / "r.pdf"
    dst.write_bytes(b"before")
    confirmed = file_identity(dst)

    def write(tmp):
        Path(tmp).write_bytes(b"ours")
        dst.unlink()
        _fifo(dst)

    with pytest.raises((ValueError, FileExistsError)):
        publish_file(dst, write, replace=True, confirmed_identity=confirmed)
    assert _kind(dst) == stat.S_IFIFO
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r.pdf"]


def test_a_socket_appearing_during_staging_survives(tmp_path):
    dst = tmp_path / "s"
    socks = []

    def write(tmp):
        Path(tmp).write_bytes(b"ours")
        socks.append(_socket(dst))

    try:
        with pytest.raises(ValueError, match="socket"):
            publish_file(dst, write, replace=True)
        assert _kind(dst) == stat.S_IFSOCK
        assert sorted(p.name for p in tmp_path.iterdir()) == ["s"]
    finally:
        for sock in socks:
            sock.close()


# ------------------------------------------------- review round 22


def _rewrite_in_place_keeping_mtime(path, data):
    """Change the bytes, then put the original mtime back (what mtime-only identity
    cannot see); ctime cannot be set from user space."""
    before = os.stat(path)
    time.sleep(0.05)  # ctime has the kernel's coarse tick granularity
    with open(path, "r+b") as f:
        f.write(data)
        f.truncate()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = os.stat(path)
    assert (after.st_dev, after.st_ino, after.st_mtime_ns) == (
        before.st_dev,
        before.st_ino,
        before.st_mtime_ns,
    )


@pytest.mark.parametrize(
    "new",
    [
        pytest.param(
            b"NEW",
            id="same-size",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="Python 3.12 st_ctime is the creation time on Windows, so a "
                "same-size rewrite with the mtime put back changes no identity field",
            ),
        ),
        pytest.param(b"a longer body", id="longer"),
    ],
)
def test_a_rewrite_with_the_mtime_put_back_is_not_replaced(tmp_path, new):
    dst = tmp_path / "a"
    dst.write_bytes(b"old")
    seen = file_identity(dst)
    _rewrite_in_place_keeping_mtime(dst, new)
    with pytest.raises(FileExistsError, match="changed after you confirmed"):
        publish_file(str(dst), put(b"ours"), replace=True, confirmed_identity=seen)
    assert dst.read_bytes() == new and list(tmp_path.iterdir()) == [dst]


def test_an_unchanged_file_is_still_replaced_after_confirmation(tmp_path):
    dst = tmp_path / "a"
    dst.write_bytes(b"old")
    seen = file_identity(dst)
    assert len(seen) == 5  # (dev, ino, mtime_ns, size, ctime_ns)
    publish_file(str(dst), put(b"ours"), replace=True, confirmed_identity=seen)
    assert dst.read_bytes() == b"ours"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="on Windows the descriptor form and the path form of a fresh file differ "
    "in the change-time field (seen in CI), so the two tokens are not comparable",
)
def test_the_identity_of_a_descriptor_matches_that_of_its_path(tmp_path):
    dst = tmp_path / "a"
    dst.write_bytes(b"old")
    with open(dst, "rb") as f:
        assert file_identity(f.fileno()) == file_identity(dst)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="chmod changes ctime on POSIX; Windows st_ctime is the creation time and "
    "chmod only toggles the read-only attribute, so no identity field changes",
)
def test_a_metadata_change_after_confirmation_fails_closed(tmp_path):
    dst = tmp_path / "a"
    dst.write_bytes(b"old")
    seen = file_identity(dst)
    time.sleep(0.05)  # ctime has the kernel's coarse tick granularity
    os.chmod(dst, 0o600 if (dst.stat().st_mode & 0o777) != 0o600 else 0o640)
    with pytest.raises(FileExistsError, match="changed after you confirmed"):
        publish_file(str(dst), put(b"ours"), replace=True, confirmed_identity=seen)
    assert dst.read_bytes() == b"old"


# ------------------------------------------------- review round 23: links


def _only(tmp_path, *names):
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(names)


def test_a_dangling_link_present_at_entry_is_not_followed(tmp_path):
    """The caller's absence check ran earlier; the link appeared after it."""
    link, target = tmp_path / "a", tmp_path / "missing"
    symlink_or_skip(link, target)
    with pytest.raises(FileExistsError, match="already exists"):
        publish_file(str(link), put(b"ours"))
    assert link_text(link) == str(target) and not target.exists()
    _only(tmp_path, "a")


def test_a_link_to_a_file_present_at_entry_leaves_the_target_alone(tmp_path):
    link, target = tmp_path / "a", tmp_path / "real"
    target.write_bytes(b"theirs")
    symlink_or_skip(link, target)
    with pytest.raises(FileExistsError, match="already exists"):
        publish_file(str(link), put(b"ours"))
    assert target.read_bytes() == b"theirs" and link.is_symlink()
    _only(tmp_path, "a", "real")


@pytest.mark.parametrize("exists", [False, True], ids=["dangling", "to-a-file"])
def test_a_link_created_while_writing_is_refused(tmp_path, exists):
    link, target = tmp_path / "a", tmp_path / "real"
    if exists:
        target.write_bytes(b"theirs")

    def write(p):
        Path(p).write_bytes(b"ours")
        symlink_or_skip(link, target)

    with pytest.raises(FileExistsError):
        publish_file(str(link), write)
    assert link.is_symlink() and link_text(link) == str(target)
    assert target.exists() == exists
    assert not exists or target.read_bytes() == b"theirs"
    _only(tmp_path, *(["a", "real"] if exists else ["a"]))


def test_a_blanket_overwrite_refuses_a_link_that_appears_while_writing(tmp_path):
    """replace=True without an identity: the name is re-resolved after the write, so
    a link that appeared meanwhile is refused, not followed (live or dangling)."""
    for exists in (False, True):
        link, target = tmp_path / f"l{exists}", tmp_path / f"t{exists}"
        if exists:
            target.write_bytes(b"theirs")

        def write(p, link=link, target=target):
            Path(p).write_bytes(b"ours")
            symlink_or_skip(link, target)

        with pytest.raises(FileExistsError, match="retargeted"):
            publish_file(str(link), write, replace=True)
        assert target.exists() == exists
        assert not exists or target.read_bytes() == b"theirs"
    assert not list(tmp_path.glob(".*.tmp"))


def test_a_blanket_overwrite_through_a_link_present_at_entry_replaces_the_target(
    tmp_path,
):
    """Documented behaviour, unchanged: replace=True follows a link that is already
    there and replaces what it points to (the link stays)."""
    link, target = tmp_path / "a", tmp_path / "real"
    target.write_bytes(b"old")
    symlink_or_skip(link, target)
    publish_file(str(link), put(b"ours"), replace=True)
    assert target.read_bytes() == b"ours" and link.is_symlink()
    _only(tmp_path, "a", "real")


def test_no_clobber_to_a_new_name_and_replace_over_a_file_still_work(tmp_path):
    new = tmp_path / "new"
    publish_file(str(new), put(b"x"))
    old = tmp_path / "old"
    old.write_bytes(b"old")
    publish_file(str(old), put(b"y"), replace=True)
    assert new.read_bytes() == b"x" and old.read_bytes() == b"y"
    _only(tmp_path, "new", "old")


# ------------------------------------------------- review round 24: spelling


def _repoint(link, to):
    link.unlink()
    symlink_or_skip(link, to)


def _spelling_that_does_not_open(tmp_path):
    """``report -> spare`` (a regular file), plus a callback re-pointing the link to
    ``spare/.``: stat of the link fails (ENOTDIR) but realpath still gives spare."""
    link, spare = tmp_path / "report.pdf", tmp_path / "spare.pdf"
    spare.write_bytes(b"theirs")
    symlink_or_skip(link, spare)

    def write(p):
        Path(p).write_bytes(b"ours")
        _repoint(link, "spare.pdf/.")

    return link, spare, write


@pytest.mark.parametrize("mode", ["confirmed", "blanket"])
def test_a_spelling_that_stops_opening_is_not_published(tmp_path, mode):
    link, spare, write = _spelling_that_does_not_open(tmp_path)
    seen = file_identity(link) if mode == "confirmed" else None
    with pytest.raises(FileExistsError, match="no longer resolves"):
        publish_file(str(link), write, replace=True, confirmed_identity=seen)
    assert spare.read_bytes() == b"theirs"
    assert os.readlink(link) == "spare.pdf/."
    _only(tmp_path, "report.pdf", "spare.pdf")


def test_a_spelling_re_pointed_to_another_live_file_is_refused(tmp_path):
    link, spare, other = tmp_path / "a", tmp_path / "spare", tmp_path / "other"
    spare.write_bytes(b"theirs")
    other.write_bytes(b"another")
    symlink_or_skip(link, spare)
    seen = file_identity(link)

    def write(p):
        Path(p).write_bytes(b"ours")
        _repoint(link, other)

    with pytest.raises(FileExistsError):
        publish_file(str(link), write, replace=True, confirmed_identity=seen)
    assert spare.read_bytes() == b"theirs" and other.read_bytes() == b"another"
    _only(tmp_path, "a", "spare", "other")


def test_a_live_link_chain_unchanged_during_staging_still_publishes(tmp_path):
    real, middle, link = tmp_path / "real", tmp_path / "middle", tmp_path / "a"
    real.write_bytes(b"old")
    symlink_or_skip(middle, real)
    symlink_or_skip(link, middle)
    publish_file(
        str(link), put(b"ours"), replace=True, confirmed_identity=file_identity(link)
    )
    assert real.read_bytes() == b"ours" and link.is_symlink() and middle.is_symlink()
    _only(tmp_path, "a", "middle", "real")


def test_relative_dotdot_and_linked_directory_spellings_still_publish(
    tmp_path, monkeypatch
):
    real = tmp_path / "real"
    real.mkdir()
    (real / "f").write_bytes(b"old")
    symlink_or_skip(tmp_path / "dirlink", real)
    monkeypatch.chdir(tmp_path)
    for spelling in ("real/f", "real/../real/f", "dirlink/f", "./dirlink/../real/f"):
        publish_file(spelling, put(b"ours"), replace=True)
        assert (real / "f").read_bytes() == b"ours"
        (real / "f").write_bytes(b"old")
    publish_file("dirlink/new", put(b"fresh"))
    assert (real / "new").read_bytes() == b"fresh"


# ------------------------------------------------- review round 25: parent spelling


def _aliased_directory(tmp_path):
    """``alias -> base``; the callback re-points it to ``missing/../base``: realpath
    is lexical and still gives base, but the OS cannot open ``alias/report.pdf``."""
    base, alias = tmp_path / "base", tmp_path / "alias"
    base.mkdir()
    symlink_or_skip(alias, base)

    def write(p):
        Path(p).write_bytes(b"ours")
        _repoint(alias, "missing/../base")

    return alias / "report.pdf", base, write


@pytest.mark.parametrize("replace", [False, True])
def test_a_parent_spelling_that_stops_opening_does_not_publish(tmp_path, replace):
    given, base, write = _aliased_directory(tmp_path)
    with pytest.raises(FileExistsError, match="no longer resolves"):
        publish_file(str(given), write, replace=replace)
    assert list(base.iterdir()) == []  # nothing published, no staging file left
    assert os.readlink(tmp_path / "alias") == "missing/../base"


def test_a_parent_re_pointed_to_another_live_directory_is_refused(tmp_path):
    base, other, alias = tmp_path / "base", tmp_path / "other", tmp_path / "alias"
    base.mkdir()
    other.mkdir()
    symlink_or_skip(alias, base)

    def write(p):
        Path(p).write_bytes(b"ours")
        _repoint(alias, other)

    with pytest.raises(FileExistsError):
        publish_file(str(alias / "report.pdf"), write)
    assert list(base.iterdir()) == [] and list(other.iterdir()) == []


def test_unchanged_parent_spellings_still_publish_a_new_name(tmp_path, monkeypatch):
    base = tmp_path / "base"
    (base / "sub").mkdir(parents=True)
    symlink_or_skip(tmp_path / "alias", base)
    publish_file(str(tmp_path / "alias" / "a"), put(b"1"))
    monkeypatch.chdir(base)
    publish_file("bare", put(b"2"))  # no directory part: the working directory
    publish_file("sub/../dotdot", put(b"3"), replace=True)
    publish_file("./sub/rel", put(b"4"))
    got = {p.name: p.read_bytes() for p in base.rglob("*") if p.is_file()}
    assert got == {"a": b"1", "bare": b"2", "dotdot": b"3", "rel": b"4"}
    assert not list(base.rglob(".*.tmp"))


# ------------------------------------------------- review round 26: leaf chain


def _dangling(tmp_path):
    """``r.pdf -> missing`` (dangling) and a callback that re-points it to
    ``missing/.``: realpath collapses both onto ``missing``, the OS opens neither
    the second spelling nor, after publication, a regular file called ``missing``."""
    link = tmp_path / "r.pdf"
    symlink_or_skip(link, "missing")

    def write(p):
        Path(p).write_bytes(b"ours")
        _repoint(link, "missing/.")

    return link, write


def test_a_dangling_leaf_re_pointed_to_a_non_file_spelling_is_not_published(tmp_path):
    link, write = _dangling(tmp_path)
    with pytest.raises(FileExistsError, match="no longer resolves"):
        publish_file(str(link), write, replace=True)
    assert not (tmp_path / "missing").exists()
    assert os.readlink(link) == "missing/."
    _only(tmp_path, "r.pdf")


def test_no_overwrite_refuses_the_same_re_pointing(tmp_path):
    """Refused already: the entry check (a link at the name) or the retarget check."""
    link, write = _dangling(tmp_path)
    with pytest.raises(FileExistsError):
        publish_file(str(link), write)
    assert not (tmp_path / "missing").exists()
    _only(tmp_path, "r.pdf")


def test_an_intact_dangling_link_is_still_followed_in_overwrite_mode(tmp_path):
    link = tmp_path / "r.pdf"
    symlink_or_skip(link, "missing")
    publish_file(str(link), put(b"ours"), replace=True)
    assert (tmp_path / "missing").read_bytes() == b"ours" and link.is_symlink()
    _only(tmp_path, "r.pdf", "missing")


def test_a_chain_of_dangling_links_unchanged_is_followed_and_a_bad_hop_refused(
    tmp_path,
):
    first, second = tmp_path / "r.pdf", tmp_path / "b"
    symlink_or_skip(first, "b")
    symlink_or_skip(second, "missing")
    publish_file(str(first), put(b"ours"), replace=True)
    assert (tmp_path / "missing").read_bytes() == b"ours"
    (tmp_path / "missing").unlink()

    def write(p):
        Path(p).write_bytes(b"ours")
        _repoint(second, "missing/.")  # the second hop

    with pytest.raises(FileExistsError, match="no longer resolves"):
        publish_file(str(first), write, replace=True)
    assert not (tmp_path / "missing").exists()
    _only(tmp_path, "r.pdf", "b")


def test_a_leaf_link_to_an_existing_file_unchanged_still_replaces_the_target(tmp_path):
    link, real = tmp_path / "a", tmp_path / "real"
    real.write_bytes(b"old")
    symlink_or_skip(link, real)
    publish_file(str(link), put(b"ours"), replace=True)
    assert real.read_bytes() == b"ours" and link.is_symlink()
    _only(tmp_path, "a", "real")


# ------------------------------------------------- review round 27: ELOOP


def _deep_directory(tmp_path, links=39):
    """``links`` directory symlinks to ``base``; opening ``<deep>/x`` takes ``links``
    traversals and a final-component link adds one (Linux allows 40 in a lookup)."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the 40-traversal limit is Linux's")
    base = tmp_path / "b"
    base.mkdir()
    previous = base
    for i in range(links):
        link = tmp_path / f"d{i}"
        try:
            os.symlink(previous, link)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not available here")
        previous = link
    return base, previous


def _opens_as_absent(path):
    with pytest.raises(FileNotFoundError):
        os.stat(path)


def test_a_spelling_that_gains_a_hop_and_hits_eloop_is_not_published(tmp_path):
    base, deep = _deep_directory(tmp_path)
    link = base / "r.pdf"
    symlink_or_skip(link, "new.pdf")
    given = str(deep / "r.pdf")
    _opens_as_absent(given)  # 39 directory links + 1 file link: within the limit
    after = []

    def write(p):
        Path(p).write_bytes(b"ours")
        _repoint(link, "next.pdf")
        symlink_or_skip(base / "next.pdf", "new.pdf")
        try:  # 41 traversals: the precondition of the scenario
            os.stat(given)
        except OSError as exc:
            after.append(exc.errno)

    with pytest.raises(FileExistsError, match="no longer resolves"):
        publish_file(given, write, replace=True)
    assert after == [errno.ELOOP]
    assert not (base / "new.pdf").exists()
    assert not list(base.glob(".*.tmp"))


def test_the_same_spelling_unchanged_still_creates_the_target(tmp_path):
    base, deep = _deep_directory(tmp_path)
    symlink_or_skip(base / "r.pdf", "new.pdf")
    given = str(deep / "r.pdf")
    _opens_as_absent(given)
    publish_file(given, put(b"ours"), replace=True)
    assert (base / "new.pdf").read_bytes() == b"ours"
    assert (base / "r.pdf").is_symlink()


def test_the_no_overwrite_mode_refuses_the_eloop_re_pointing_too(tmp_path):
    base, deep = _deep_directory(tmp_path)
    link = base / "r.pdf"
    symlink_or_skip(link, "new.pdf")

    def write(p):
        Path(p).write_bytes(b"ours")
        _repoint(link, "next.pdf")
        symlink_or_skip(base / "next.pdf", "new.pdf")

    with pytest.raises(FileExistsError):  # the round 23 entry check: a link is there
        publish_file(str(deep / "r.pdf"), write)
    assert not (base / "new.pdf").exists()


def test_a_file_appearing_behind_a_dangling_link_while_writing(tmp_path):
    """Pinned, unchanged behaviour. replace=True (blanket): what appeared at the
    link's target is replaced. Without replace the link at the name is refused at
    entry (round 23), and a plain new name that gains a file meanwhile is refused by
    os.link."""
    d = tmp_path / "t"
    d.mkdir()
    link, target = d / "r.pdf", d / "new.pdf"
    symlink_or_skip(link, "new.pdf")

    def write(p):
        Path(p).write_bytes(b"ours")
        target.write_bytes(b"theirs")

    publish_file(str(link), write, replace=True)
    assert target.read_bytes() == b"ours"

    plain = d / "plain"

    def write_plain(p):
        Path(p).write_bytes(b"ours")
        plain.write_bytes(b"theirs")

    with pytest.raises(FileExistsError):
        publish_file(str(plain), write_plain)
    assert plain.read_bytes() == b"theirs"
    assert not list(d.glob(".*.tmp"))


# ------------------------------------------------- review round 28: cross-directory


def test_an_unchanged_dangling_link_into_another_directory_creates_the_target(tmp_path):
    (tmp_path / "reports").mkdir()
    link = tmp_path / "r.pdf"
    # native separators throughout this round: Windows cannot resolve a link target
    # spelled with "/" (stat fails with EINVAL)
    to = os.path.join("reports", "new.pdf")
    symlink_or_skip(link, to)
    publish_file(str(link), put(b"ours"), replace=True)
    assert (tmp_path / "reports" / "new.pdf").read_bytes() == b"ours"
    assert os.readlink(link) == to
    assert not list((tmp_path / "reports").glob(".*.tmp"))


def test_a_relative_dangling_link_up_and_over_creates_the_target(tmp_path):
    (tmp_path / "work").mkdir()
    (tmp_path / "other").mkdir()
    link = tmp_path / "work" / "r.pdf"
    symlink_or_skip(link, os.path.join("..", "other", "new.pdf"))
    publish_file(str(link), put(b"ours"), replace=True)
    assert (tmp_path / "other" / "new.pdf").read_bytes() == b"ours"
    assert link.is_symlink()


def test_a_two_hop_chain_across_directories_creates_the_final_target(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "reports").mkdir()
    first = tmp_path / "r.pdf"
    symlink_or_skip(first, os.path.join("sub", "b.pdf"))
    symlink_or_skip(
        tmp_path / "sub" / "b.pdf", os.path.join("..", "reports", "new.pdf")
    )
    publish_file(str(first), put(b"ours"), replace=True)
    assert (tmp_path / "reports" / "new.pdf").read_bytes() == b"ours"
    assert first.is_symlink() and (tmp_path / "sub" / "b.pdf").is_symlink()


@pytest.mark.parametrize("confirmed", [True, False], ids=["confirmed", "blanket"])
def test_a_cross_directory_link_to_an_existing_file_replaces_the_target(
    tmp_path, confirmed
):
    """The existing-destination branch compares stat(given) with the probe, both
    following links, so a legitimate cross-directory link is not refused."""
    (tmp_path / "reports").mkdir()
    target = tmp_path / "reports" / "existing.pdf"
    target.write_bytes(b"old")
    link = tmp_path / "r.pdf"
    symlink_or_skip(link, os.path.join("reports", "existing.pdf"))
    seen = file_identity(link) if confirmed else None
    publish_file(str(link), put(b"ours"), replace=True, confirmed_identity=seen)
    assert target.read_bytes() == b"ours" and link.is_symlink()


def test_no_overwrite_still_refuses_a_cross_directory_dangling_link(tmp_path):
    (tmp_path / "reports").mkdir()
    link = tmp_path / "r.pdf"
    symlink_or_skip(link, os.path.join("reports", "new.pdf"))
    with pytest.raises(FileExistsError, match="already exists"):
        publish_file(str(link), put(b"ours"))
    assert not (tmp_path / "reports" / "new.pdf").exists()


@pytest.mark.parametrize("to", ["reports/new.pdf/.", "reports/missing/../new.pdf"])
def test_a_cross_directory_link_re_pointed_to_a_spelling_that_does_not_open(
    tmp_path, to
):
    (tmp_path / "reports").mkdir()
    link = tmp_path / "r.pdf"
    symlink_or_skip(link, os.path.join("reports", "new.pdf"))

    def write(p):
        Path(p).write_bytes(b"ours")
        _repoint(link, to)

    with pytest.raises(FileExistsError, match="no longer resolves"):
        publish_file(str(link), write, replace=True)
    assert not (tmp_path / "reports" / "new.pdf").exists()
    assert not list((tmp_path / "reports").glob(".*.tmp"))


# ------------------------------------------------- review-pr: staging cleanup


def _unlink_refused_for_staging(monkeypatch):
    real = os.unlink

    def unlink(path, *args, **kwargs):
        if str(path).endswith(".tmp"):
            raise PermissionError(errno.EACCES, "denied", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)


def test_a_staging_file_that_cannot_be_removed_does_not_fail_a_published_file(
    tmp_path, monkeypatch, caplog
):
    dst = tmp_path / "a"
    _unlink_refused_for_staging(monkeypatch)
    with caplog.at_level("WARNING"):
        publish_file(str(dst), put(b"ours"))
    assert dst.read_bytes() == b"ours"
    leftovers = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert len(leftovers) == 1
    assert any(
        r.levelname == "WARNING" and str(leftovers[0]) in r.getMessage()
        for r in caplog.records
    )


def test_the_original_error_wins_over_a_failed_cleanup(tmp_path, monkeypatch):
    _unlink_refused_for_staging(monkeypatch)

    def write(p):
        raise ValueError("the real failure")

    with pytest.raises(ValueError, match="the real failure"):
        publish_file(str(tmp_path / "a"), write)
