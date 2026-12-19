"""GUI tests for the mask editor's "Save Report..." action.

Every test runs with the four ``QMessageBox`` statics stubbed (``dialogs``): an
unstubbed modal dialog would hang CI. A question nobody answered fails the test.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from matplotlib.figure import Figure
from PySide6.QtWidgets import QFileDialog, QMessageBox

from tests.gui_interactive.test_simplemask_window import (  # noqa: F401
    _open_raw_with_partition,
    partition_window,
)
from tests.unit.simplemask.conftest import (
    _write_raw_scan,
    symlink_or_skip,
)
from tests.unit.simplemask.test_partition_report import _texts
from xpcsviewer.simplemask import SimpleMaskWindow, partition_report
from xpcsviewer.simplemask import simplemask_window as window_module
from xpcsviewer.simplemask.partition_file import partition_digest
from xpcsviewer.utils.atomic_publish import file_identity

PDF_MAGIC = b"%PDF-"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
YES = QMessageBox.StandardButton.Yes
NO = QMessageBox.StandardButton.No


@pytest.fixture(autouse=True)
def dialogs(monkeypatch):
    """Stub every modal dialog; record what was shown."""
    log = SimpleNamespace(
        warnings=[],
        questions=[],
        other=[],
        unexpected=[],
        answer=None,
        on_question=None,
    )

    def warning(*a, **k):
        log.warnings.append((a[1], a[2]))

    def question(*a, **k):
        log.questions.append(a[2])
        if log.on_question is not None:
            log.on_question()
        if log.answer is None:
            log.unexpected.append(a[2])
            return NO
        return log.answer

    def other(*a, **k):
        log.other.append(a[1:3])

    monkeypatch.setattr(QMessageBox, "warning", warning)
    monkeypatch.setattr(QMessageBox, "question", question)
    monkeypatch.setattr(QMessageBox, "information", other)
    monkeypatch.setattr(QMessageBox, "critical", other)
    yield log
    assert log.unexpected == [], f"unexpected question(s): {log.unexpected}"
    assert log.other == []


@pytest.fixture
def renders(monkeypatch):
    """Spy on the renderer the window calls (it still runs)."""
    calls = []
    real = partition_report.render_partition_report

    def spy(record, output, **kw):
        calls.append(SimpleNamespace(record=record, output=output, kw=kw))
        return real(record, output, **kw)

    monkeypatch.setattr(window_module, "render_partition_report", spy)
    return calls


@pytest.fixture
def footers(monkeypatch):
    """Every text drawn on each figure that is written, taken inside ``savefig``."""
    pages = []
    real = Figure.savefig

    def hook(self, *a, **k):
        pages.append(_texts(self))
        return real(self, *a, **k)

    monkeypatch.setattr(Figure, "savefig", hook)
    return pages


def pick(monkeypatch, path, *, before=None, seen=None, selected_filter=""):
    """Make the save dialog return ``path`` (after running ``before``) and the
    name filter the user had selected."""

    def chosen(*a, **k):
        if seen is not None:
            seen.append(k)
        if before is not None:
            before()
        return (str(path), selected_filter)

    monkeypatch.setattr(QFileDialog, "getSaveFileName", chosen)


def pick_files(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))


def status(window) -> str:
    return window.status_bar.currentMessage()


def inode(path) -> tuple[int, int]:
    st = os.stat(path)
    return (st.st_dev, st.st_ino)


def _mask_file(path: Path, shape=(8, 8), hole=None) -> Path:
    values = np.ones(shape, np.uint8)
    if hole is not None:
        values[hole] = 0
    with h5py.File(path, "w") as f:
        f["mask"] = values
    return path


def install_raw(window, path) -> None:
    """Finish a raw load and recompute the partition, as a load finishing would."""
    workers = []
    window.thread_pool = SimpleNamespace(start=workers.append)
    window.load_from_raw_file(str(path), "APS_8IDI")
    workers.pop().run()
    window.kernel.confirm_geometry({"bcx": 4.0, "bcy": 4.0})
    window.kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    window._refresh_partition_controls()


@pytest.fixture
def loaded(qtbot, tmp_path, monkeypatch):
    """A raw-opened 8x8 editor with a metadata sidecar, a loaded mask and a loaded
    blemish, and a fresh partition."""
    raw = tmp_path / "scan.h5"
    with h5py.File(raw, "w") as f:
        f["/entry/data/data"] = np.full((8, 8), 10.0)
    sidecar = Path(
        _write_raw_scan(
            tmp_path / "scan_metadata.hdf", np.full((8, 8), 10.0), distance=4.0
        )
    )
    window = _open_raw_with_partition(qtbot, raw)
    mask = _mask_file(tmp_path / "mask.h5")
    blemish = _mask_file(tmp_path / "blemish.h5", hole=(0, 1))
    pick_files(monkeypatch, mask)
    window._on_load_mask()
    pick_files(monkeypatch, blemish)
    window._on_load_blemish()
    window.kernel.compute_partition(dq_num=2, sq_num=4, dp_num=1, sp_num=1)
    window._refresh_partition_controls()
    kernel = window.kernel
    assert kernel.new_partition is not None
    assert kernel.mask_inputs and kernel.blemish_input_ids and window._raw_input_ids
    return SimpleNamespace(
        window=window, raw=raw, sidecar=sidecar, mask=mask, blemish=blemish
    )


# ------------------------------------------------------------------ the button


def test_button_is_disabled_without_a_partition(qtbot):
    window = SimpleMaskWindow()
    qtbot.addWidget(window)
    assert not window.btn_save_report.isEnabled()
    assert window.btn_save_report.toolTip() == (
        "Save a one-page PDF or PNG report of the partition"
    )


def test_button_tracks_freshness_like_save_partition(partition_window):
    w = partition_window
    assert w.btn_save_report.isEnabled() and w.btn_save_partition.isEnabled()
    w.spin_dq_num.setValue(3)  # a bin edit drops the partition
    assert not w.btn_save_report.isEnabled()
    assert w.btn_save_report.isEnabled() == w.btn_save_partition.isEnabled()


# ---------------------------------------------------------------------- writing


@pytest.mark.parametrize(
    ("name", "magic"), [("r.pdf", PDF_MAGIC), ("r.png", PNG_MAGIC)]
)
def test_new_name_writes_a_report_whose_footer_carries_the_digest(
    partition_window, tmp_path, monkeypatch, renders, footers, name, magic
):
    dst = tmp_path / name
    pick(monkeypatch, dst)
    partition_window.btn_save_report.click()

    assert dst.read_bytes().startswith(magic)
    digest = partition_digest(partition_window.kernel.build_partition_record())[:16]
    assert len(digest) == 16
    (page,) = footers
    text = "\n".join(page)
    assert f"content_sha256: {digest}" in text
    assert "layout_version: not stored" not in text  # the writer's constant is shown
    assert "image registration: the file's own image" in text
    kw = renders[0].kw
    assert kw["replace"] is False and kw["confirmed_identity"] is None
    assert kw["image_registration"] == "file" and "scattering" not in kw
    assert f"Report saved to {name}" in status(partition_window)


def test_dialog_keeps_the_native_overwrite_question_off(
    partition_window, tmp_path, monkeypatch, renders
):
    seen = []
    pick(monkeypatch, tmp_path / "r", seen=seen)
    partition_window.btn_save_report.click()
    assert seen[0]["options"] & QFileDialog.Option.DontConfirmOverwrite
    assert (tmp_path / "r.pdf").read_bytes().startswith(PDF_MAGIC)  # suffix added
    assert not (tmp_path / "r").exists()


@pytest.mark.parametrize("name", [".pdf", ".PNG", ".Pdf"])
def test_a_bare_suffix_is_refused_before_any_extension_is_appended(
    partition_window, tmp_path, monkeypatch, dialogs, renders, name
):
    pick(monkeypatch, tmp_path / name)
    partition_window.btn_save_report.click()
    assert sorted(p.name for p in tmp_path.iterdir()) == []
    assert len(dialogs.warnings) == 1 and renders == []


@pytest.mark.parametrize("existing", [False, True])
def test_an_unsupported_suffix_is_refused_with_a_warning_before_any_question(
    partition_window, tmp_path, monkeypatch, dialogs, renders, existing
):
    dst = tmp_path / "r.svg"
    if existing:
        dst.write_bytes(b"old")
    dialogs.answer = None  # a question would fail the test
    pick(monkeypatch, dst)
    partition_window.btn_save_report.click()
    assert len(dialogs.warnings) == 1 and "r.svg" in dialogs.warnings[0][1]
    assert dialogs.questions == [] and renders == []
    assert (dst.read_bytes() if existing else None) == (b"old" if existing else None)
    assert [p.name for p in tmp_path.iterdir()] == (["r.svg"] if existing else [])


def test_an_upper_case_suffix_is_accepted_unchanged(
    partition_window, tmp_path, monkeypatch, dialogs
):
    pick(monkeypatch, tmp_path / "R.PDF")
    partition_window.btn_save_report.click()
    assert [p.name for p in tmp_path.iterdir()] == ["R.PDF"]
    assert (tmp_path / "R.PDF").read_bytes().startswith(PDF_MAGIC)
    assert dialogs.warnings == []


def test_cancelling_the_dialog_writes_nothing(
    partition_window, tmp_path, monkeypatch, renders
):
    pick(monkeypatch, "")
    partition_window.btn_save_report.click()
    assert list(tmp_path.iterdir()) == [] and renders == []


def test_declining_the_replacement_keeps_the_file(
    partition_window, tmp_path, monkeypatch, dialogs, renders
):
    dst = tmp_path / "r.pdf"
    dst.write_bytes(b"old")
    dialogs.answer = NO
    pick(monkeypatch, dst)
    partition_window.btn_save_report.click()
    assert dst.read_bytes() == b"old" and renders == []
    assert len(dialogs.questions) == 1


def test_confirming_the_replacement_passes_the_confirmed_identity(
    partition_window, tmp_path, monkeypatch, dialogs, renders
):
    dst = tmp_path / "r.pdf"
    dst.write_bytes(b"old")
    identity = file_identity(dst)
    dialogs.answer = YES
    pick(monkeypatch, tmp_path / "r")  # suffix added: the question names r.pdf
    partition_window.btn_save_report.click()
    assert len(dialogs.questions) == 1 and "r.pdf" in dialogs.questions[0]
    assert renders[0].kw["replace"] is True
    assert renders[0].kw["confirmed_identity"] == identity
    assert dst.read_bytes().startswith(PDF_MAGIC)


def test_a_file_appearing_after_the_dialog_is_not_clobbered(
    partition_window, tmp_path, monkeypatch
):
    dst = tmp_path / "r.pdf"
    pick(monkeypatch, dst)
    build = partition_window.kernel.build_partition_record

    def late():
        dst.write_bytes(b"theirs")
        return build()

    monkeypatch.setattr(partition_window.kernel, "build_partition_record", late)
    partition_window.btn_save_report.click()
    assert dst.read_bytes() == b"theirs" and str(dst) in status(partition_window)


# ------------------------------------------------------------ input protection


@pytest.mark.parametrize("target", ["raw", "sidecar", "mask", "blemish"])
def test_a_pdf_link_to_an_input_is_refused_and_the_input_is_unchanged(
    loaded, tmp_path, monkeypatch, renders, target
):
    real = getattr(loaded, target)
    link = tmp_path / f"{target}.pdf"
    symlink_or_skip(link, real)
    before = real.read_bytes()
    pick(monkeypatch, link)
    loaded.window.btn_save_report.click()
    assert real.read_bytes() == before and renders == []
    assert "input file" in status(loaded.window)


def test_the_renderer_gets_every_input_path_and_identity(
    loaded, tmp_path, monkeypatch, renders
):
    w, k = loaded.window, loaded.window.kernel
    pick(monkeypatch, tmp_path / "r.pdf")
    w.btn_save_report.click()
    kw = renders[0].kw
    assert kw["input_identities"] == [*w._partition_identities(), *k.blemish_input_ids]
    ids = set(kw["input_identities"])
    assert set(k.input_identities()) <= ids and set(w._raw_input_ids) <= ids
    assert inode(loaded.raw) in ids and inode(loaded.mask) in ids
    assert inode(loaded.blemish) in ids and inode(loaded.sidecar) in ids
    assert kw["input_paths"] == [*w._protected_paths(), *k.mask_inputs]
    assert set(k.mask_inputs) <= set(kw["input_paths"])
    assert str(loaded.mask) in kw["input_paths"]
    assert (tmp_path / "r.pdf").read_bytes().startswith(PDF_MAGIC)


def test_a_mask_hard_linked_to_the_destination_after_the_dialog_is_refused(
    loaded, tmp_path, monkeypatch
):
    dst = tmp_path / "r.pdf"
    pick(monkeypatch, dst)
    real = partition_report.build_report_figure

    def late(*a, **k):  # after the renderer's own existence check, before publishing
        os.link(loaded.mask, dst)
        return real(*a, **k)

    monkeypatch.setattr(partition_report, "build_report_figure", late)
    before = loaded.mask.read_bytes()
    loaded.window.btn_save_report.click()
    assert loaded.mask.read_bytes() == before
    assert "input file" in status(loaded.window)


def test_a_blemish_renamed_onto_the_report_during_the_overwrite_question_is_refused(
    loaded, tmp_path, monkeypatch, dialogs
):
    dst = tmp_path / "r.pdf"
    dst.write_bytes(b"old")
    before = loaded.blemish.read_bytes()
    dialogs.answer = YES
    dialogs.on_question = lambda: os.replace(loaded.blemish, dst)
    pick(monkeypatch, dst)
    loaded.window.btn_save_report.click()
    assert dst.read_bytes() == before  # the blemish file's bytes survive
    assert "input file" in status(loaded.window)
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


def test_a_blemish_renamed_before_the_destination_is_identified_is_refused(
    loaded, tmp_path, monkeypatch, dialogs
):
    dst = tmp_path / "r.pdf"
    before = loaded.blemish.read_bytes()
    pick(monkeypatch, dst, before=lambda: os.replace(loaded.blemish, dst))
    loaded.window.btn_save_report.click()
    assert dst.read_bytes() == before
    assert "refusing to write" in status(loaded.window)


def test_a_virtual_blemish_never_has_an_existing_report_replaced(
    partition_window, tmp_path, monkeypatch, dialogs, renders
):
    source = tmp_path / "pieces.pdf"
    with h5py.File(source, "w") as f:
        f["image"] = np.ones((4, 4), np.uint8)
    blemish = tmp_path / "blemish.h5"
    with h5py.File(blemish, "w") as f:
        layout = h5py.VirtualLayout(shape=(4, 4), dtype="u1")
        layout[...] = h5py.VirtualSource("pieces.pdf", "/image", shape=(4, 4))
        f.create_virtual_dataset("/mask", layout)
    pick_files(monkeypatch, blemish)
    partition_window._on_load_blemish()
    partition_window.btn_compute_partition.click()
    assert partition_window.kernel.new_partition is not None
    assert partition_window.kernel.blemish_inputs_complete is False
    dialogs.answer = YES

    # the virtual dataset's source, when the loader did list it, is an input
    before = source.read_bytes()
    pick(monkeypatch, source)
    partition_window.btn_save_report.click()
    assert source.read_bytes() == before and "input file" in status(partition_window)

    # any other existing file might be one it could not list: not replaced
    other = tmp_path / "other.pdf"
    other.write_bytes(b"old")
    pick(monkeypatch, other)
    partition_window.btn_save_report.click()
    assert other.read_bytes() == b"old" and renders == []
    assert "cannot all be determined" in status(partition_window)


@pytest.mark.parametrize("unlisted", ["raw", "mask", "blemish"])
def test_unlisted_inputs_never_replace_an_existing_report_but_a_new_name_works(
    partition_window, tmp_path, monkeypatch, dialogs, renders, unlisted
):
    w = partition_window
    if unlisted == "raw":
        w._raw_inputs_complete = False
    elif unlisted == "mask":
        w.kernel.mask_inputs_complete = False
    else:
        w.kernel.blemish_inputs_complete = False
    dst = tmp_path / "r.pdf"
    dst.write_bytes(b"old")
    dialogs.answer = YES
    pick(monkeypatch, dst)
    w.btn_save_report.click()
    assert dst.read_bytes() == b"old" and renders == []
    assert "cannot all be determined" in status(w)
    pick(monkeypatch, tmp_path / "new.pdf")
    w.btn_save_report.click()
    assert (tmp_path / "new.pdf").read_bytes().startswith(PDF_MAGIC)


def test_a_load_leaving_inputs_unlisted_during_the_overwrite_prompt_is_refused(
    partition_window, tmp_path, monkeypatch, dialogs, renders
):
    w = partition_window
    dst = tmp_path / "r.pdf"
    dst.write_bytes(b"old")
    dialogs.answer = YES
    dialogs.on_question = lambda: setattr(w, "_raw_inputs_complete", False)
    pick(monkeypatch, dst)
    w.btn_save_report.click()
    assert dst.read_bytes() == b"old" and renders == []
    assert "cannot all be determined" in status(w)


def test_a_fresh_destination_is_not_blocked_by_a_load_during_the_dialog(
    partition_window, tmp_path, monkeypatch, renders
):
    w = partition_window
    dst = tmp_path / "r.pdf"
    pick(monkeypatch, dst, before=lambda: setattr(w, "_raw_inputs_complete", False))
    w.btn_save_report.click()
    assert dst.read_bytes().startswith(PDF_MAGIC)
    assert renders[0].kw["replace"] is False


@pytest.mark.parametrize("existing", [False, True])
def test_a_raw_load_during_the_dialog_does_not_mix_old_and_new_data(
    partition_window, tmp_path, monkeypatch, dialogs, renders, existing
):
    w = partition_window
    raw = _write_raw_scan(tmp_path / "later.h5", np.full((8, 8), 30.0))
    dst = tmp_path / "r.pdf"
    if existing:
        dst.write_bytes(b"old")
        dialogs.answer = YES
    pick(monkeypatch, dst, before=lambda: install_raw(w, raw))
    w.btn_save_report.click()

    (call,) = renders
    assert call.record.scattering.shape == (8, 8)
    assert np.all(call.record.scattering == 30.0)  # the data current after the dialog
    assert str(raw) in call.kw["input_paths"]
    assert inode(raw) in call.kw["input_identities"]
    assert call.kw["input_identities"] == [
        *w._partition_identities(),
        *w.kernel.blemish_input_ids,
    ]
    assert dst.read_bytes().startswith(PDF_MAGIC)
    assert call.kw["replace"] is existing


def test_a_load_without_a_new_partition_during_the_dialog_reports_it(
    partition_window, tmp_path, monkeypatch, dialogs, renders
):
    w = partition_window
    raw = _write_raw_scan(tmp_path / "later.h5", np.full((8, 8), 30.0))

    def load_only():
        workers = []
        w.thread_pool = SimpleNamespace(start=workers.append)
        w.load_from_raw_file(str(raw), "APS_8IDI")
        workers.pop().run()

    pick(monkeypatch, tmp_path / "r.pdf", before=load_only)
    w.btn_save_report.click()
    assert [title for title, _ in dialogs.warnings] == ["Report Not Saved"]
    assert not (tmp_path / "r.pdf").exists() and renders == []


# ------------------------------------------------------------ refusals + errors


def test_pending_edits_write_nothing(partition_window, monkeypatch):
    asked = []
    monkeypatch.setattr(
        partition_window,
        "resolve_pending_edits",
        lambda action, **k: asked.append((action, k)) or False,
    )
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *a, **k: pytest.fail("chooser shown")
    )
    partition_window._on_save_report()
    assert asked == [("save the report", {"uses_partition": True})]


def test_a_stale_partition_writes_nothing(
    partition_window, tmp_path, monkeypatch, dialogs, renders
):
    partition_window.spin_dq_num.setValue(3)  # drops the partition
    assert partition_window.kernel.new_partition is None
    pick(monkeypatch, tmp_path / "r.pdf")
    partition_window._on_save_report()
    assert [title for title, _ in dialogs.warnings] == ["Report Not Saved"]
    assert list(tmp_path.iterdir()) == [] and renders == []


def test_assumed_geometry_shows_report_not_saved(qtbot, tmp_path, monkeypatch, dialogs):
    w = SimpleMaskWindow()
    qtbot.addWidget(w)
    w.load_from_viewer(
        np.full((8, 8), 10.0),
        {"bcx": 4.0, "bcy": 4.0, "det_dist": 5000.0, "pix_dim": 0.075},
    )
    for spin, n in (
        (w.spin_dq_num, 2),
        (w.spin_sq_num, 4),
        (w.spin_dp_num, 1),
        (w.spin_sp_num, 1),
    ):
        spin.setValue(n)
    w.btn_compute_partition.click()
    pick(monkeypatch, tmp_path / "r.pdf")
    w.btn_save_report.click()
    ((title, text),) = dialogs.warnings
    assert title == "Report Not Saved" and "energy" in text
    assert list(tmp_path.iterdir()) == []


def test_a_renderer_oserror_keeps_the_old_file_and_leaves_no_temporary(
    partition_window, tmp_path, monkeypatch, dialogs
):
    dst = tmp_path / "r.pdf"
    dst.write_bytes(b"old")
    dialogs.answer = YES

    def disk_full(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(Figure, "savefig", disk_full)
    pick(monkeypatch, dst)
    partition_window.btn_save_report.click()
    assert dst.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["r.pdf"]
    assert "disk full" in status(partition_window)


@pytest.mark.parametrize(
    "error", [TypeError("bad dtype"), RuntimeError("backend failure"), ValueError("v")]
)
def test_other_renderer_errors_are_reported_not_raised(
    partition_window, tmp_path, monkeypatch, error
):
    def fail(*a, **k):
        raise error

    monkeypatch.setattr(window_module, "render_partition_report", fail)
    dst = tmp_path / "r.pdf"
    pick(monkeypatch, dst)
    partition_window.btn_save_report.click()
    assert str(dst) in status(partition_window) and str(error) in status(
        partition_window
    )
    assert not dst.exists()


# ------------------------------------------------------- review round 1


def test_a_pdf_link_to_a_former_only_input_is_accepted_after_a_load_in_the_dialog(
    loaded, tmp_path, monkeypatch, renders, dialogs
):
    dialogs.answer = YES  # discard the loaded mask: the load in the dialog proceeds
    w = loaded.window
    later = _write_raw_scan(tmp_path / "later.h5", np.full((8, 8), 30.0))
    link = tmp_path / "former.pdf"
    symlink_or_skip(link, loaded.raw)  # belonged only to the previous dataset
    assert str(loaded.raw) in w._protected_paths()
    pick(monkeypatch, link, before=lambda: install_raw(w, later))
    w.btn_save_report.click()
    assert str(loaded.raw) not in w._protected_paths()  # the premise
    assert len(renders) == 1, status(w)
    assert link.is_symlink() or link.read_bytes().startswith(PDF_MAGIC)


def test_a_pdf_link_to_a_current_input_is_refused_after_a_load_in_the_dialog(
    loaded, tmp_path, monkeypatch, renders, dialogs
):
    dialogs.answer = YES  # discard the loaded mask: the load in the dialog proceeds
    w = loaded.window
    later = Path(_write_raw_scan(tmp_path / "later.h5", np.full((8, 8), 30.0)))
    link = tmp_path / "current.pdf"
    symlink_or_skip(link, later)
    before = later.read_bytes()
    pick(monkeypatch, link, before=lambda: install_raw(w, later))
    w.btn_save_report.click()
    assert later.read_bytes() == before and renders == []
    assert "input file" in status(w)


@pytest.mark.parametrize("spelling", ["/", "/."])
def test_a_dangling_link_spelled_as_a_directory_is_refused_with_a_warning(
    partition_window, tmp_path, monkeypatch, dialogs, renders, spelling
):
    link, target = tmp_path / "r.pdf", tmp_path / "r.target"
    symlink_or_skip(link, target)
    pick(monkeypatch, f"{link}{spelling}")
    partition_window.btn_save_report.click()
    assert len(dialogs.warnings) == 1 and renders == []
    assert not target.exists()


# ------------------------------------------------------- review round 5


@pytest.mark.parametrize("chosen", ["sub/.", "sub/", "sub/..", ".", ".."])
def test_a_directory_spelled_chooser_result_gets_no_suffix_and_no_file(
    partition_window, tmp_path, monkeypatch, dialogs, renders, chosen
):
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path)
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    pick(monkeypatch, chosen)
    partition_window.btn_save_report.click()
    assert len(dialogs.warnings) == 1 and renders == []
    # refused for what was chosen, not for the name made by appending a suffix
    assert "spelled as a directory" in dialogs.warnings[0][1]
    after = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert after == before and not list(tmp_path.rglob("*.pdf"))


def test_suffixless_names_still_get_pdf_and_bare_suffixes_stay_refused(
    partition_window, tmp_path, monkeypatch, dialogs, renders
):
    pick(monkeypatch, tmp_path / "plain")
    partition_window.btn_save_report.click()
    assert (tmp_path / "plain.pdf").read_bytes().startswith(PDF_MAGIC)
    pick(monkeypatch, tmp_path / ".png")
    partition_window.btn_save_report.click()
    assert len(dialogs.warnings) == 1 and not (tmp_path / ".png.pdf").exists()


# ------------------------------------------------------- review round 8


def test_a_directory_named_like_the_stem_does_not_block_the_suffixed_name(
    partition_window, tmp_path, monkeypatch, dialogs, renders
):
    (tmp_path / "scan").mkdir()
    pick(monkeypatch, tmp_path / "scan")
    partition_window.btn_save_report.click()
    assert dialogs.warnings == []
    assert (tmp_path / "scan.pdf").read_bytes().startswith(PDF_MAGIC)
    assert list((tmp_path / "scan").iterdir()) == []


def test_a_directory_named_like_the_final_name_is_refused(
    partition_window, tmp_path, monkeypatch, dialogs, renders
):
    (tmp_path / "scan.pdf").mkdir()
    pick(monkeypatch, tmp_path / "scan.pdf")
    partition_window.btn_save_report.click()
    assert len(dialogs.warnings) == 1 and renders == []
    assert "is a directory" in dialogs.warnings[0][1]
    assert list((tmp_path / "scan.pdf").iterdir()) == []


# ------------------------------------------------- review round 20

PDF_FILTER, PNG_FILTER, ALL_FILTER = "PDF (*.pdf)", "PNG (*.png)", "All Files (*)"


@pytest.mark.parametrize(
    ("typed", "selected", "saved"),
    [
        ("r", PNG_FILTER, "r.png"),
        ("r", PDF_FILTER, "r.pdf"),
        ("r", ALL_FILTER, "r.pdf"),
        ("r", "", "r.pdf"),
        ("r", "Something (*.xyz)", "r.pdf"),
        ("x.png", PDF_FILTER, "x.png"),  # an explicit suffix is never rewritten
        ("x.pdf", PNG_FILTER, "x.pdf"),
        ("x.PNG", PDF_FILTER, "x.PNG"),
    ],
)
def test_a_suffixless_report_name_takes_the_selected_filters_suffix(
    partition_window, tmp_path, monkeypatch, typed, selected, saved
):
    pick(monkeypatch, tmp_path / typed, selected_filter=selected)
    partition_window.btn_save_report.click()
    assert (tmp_path / saved).exists()
    assert [
        p.name for p in tmp_path.iterdir() if p.suffix.lower() in (".pdf", ".png")
    ] == [saved]


def test_the_mask_and_partition_choosers_still_append_their_default_suffix(
    partition_window, tmp_path, monkeypatch
):
    for selected in ("", "HDF5 Files (*.h5 *.hdf5)", "All Files (*)"):
        pick(monkeypatch, tmp_path / "q", selected_filter=selected)
        chosen = partition_window._choose_destination("t", "q.h5")
        assert chosen is not None and chosen[0] == str(tmp_path / "q.h5")
        pick(monkeypatch, tmp_path / "q.hdf5", selected_filter=selected)
        chosen = partition_window._choose_destination("t", "q.h5")
        assert chosen is not None and chosen[0] == str(tmp_path / "q.hdf5")
