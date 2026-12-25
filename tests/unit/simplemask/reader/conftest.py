"""Synthetic detector-file fixtures for the reader tests."""

import struct
import sys
import types

import numpy as np
import pytest
import tifffile

_IMM_HEADER_BYTES = 1024
# Byte offsets of the four header fields the loader reads. Written here directly,
# not through the loader's format string, so a wrong format is caught.
_IMM_COMPRESSION, _IMM_ROWS, _IMM_COLS, _IMM_DLEN = 4, 108, 112, 152


def write_gray(path, arr, **kw):
    # without photometric, (5, 4, 3) is one 3-sample page, not five frames
    tifffile.imwrite(path, arr, photometric="minisblack", **kw)


def raw_frame(rows, cols, compression, dlen, payload=b""):
    """One IMM frame: a header carrying these four fields plus ``payload``, unchecked."""
    head = bytearray(_IMM_HEADER_BYTES)
    struct.pack_into("<i", head, _IMM_COMPRESSION, compression)
    struct.pack_into("<i", head, _IMM_ROWS, rows)
    struct.pack_into("<i", head, _IMM_COLS, cols)
    struct.pack_into("<I", head, _IMM_DLEN, dlen)
    return bytes(head) + payload


@pytest.fixture
def make_imm(tmp_path):
    """``make_imm(frames, sparse=False, name="data.imm") -> path`` from (n, rows, cols)."""

    def _make(frames, sparse=False, name="data.imm"):
        frames = np.asarray(frames)
        assert frames.ndim == 3
        assert 0 <= frames.min() and frames.max() <= (32767 if sparse else 65535)
        _, rows, cols = frames.shape
        out = []
        for frame in frames:
            flat = frame.ravel()
            if sparse:
                idx = np.flatnonzero(flat).astype("<i4")
                payload = idx.tobytes() + flat[idx].astype("<i2").tobytes()
                out.append(raw_frame(rows, cols, 6, idx.size, payload))
            else:
                payload = flat.astype("<u2").tobytes()
                out.append(raw_frame(rows, cols, 0, flat.size, payload))
        path = tmp_path / name
        path.write_bytes(b"".join(out))
        return str(path)

    return _make


@pytest.fixture
def make_imm_raw(tmp_path):
    """``make_imm_raw(rows, cols, [(indices, counts), ...]) -> path``: sparse, unchecked."""

    def _make(rows, cols, frames, name="raw.imm"):
        out = []
        for indices, counts in frames:
            idx, cnt = np.asarray(indices, "<i4"), np.asarray(counts, "<i2")
            assert idx.shape == cnt.shape
            payload = idx.tobytes() + cnt.tobytes()
            out.append(raw_frame(rows, cols, 6, idx.size, payload))
        path = tmp_path / name
        path.write_bytes(b"".join(out))
        return str(path)

    return _make


def rigaku_words(events, layout=None):
    """Pack ``[(frame, flat_index, count), ...]`` into ``<u8`` words (500k by default)."""
    if layout is None:
        # inside the function: the conftest loads without the Rigaku loader
        from xpcsviewer.simplemask.reader.formats.rigaku import LAYOUT_500K

        layout = LAYOUT_500K
    words = []
    for frame, index, count in events:
        if not (
            0 <= frame < 1 << (64 - layout.frame_shift)
            and 0 <= index < 1 << layout.index_bits
            and 0 <= count < 1 << layout.count_bits
        ):
            raise ValueError(f"event {(frame, index, count)} does not fit {layout}")
        words.append(
            (frame << layout.frame_shift) | (index << layout.index_shift) | count
        )
    return np.array(words, dtype="<u8")


@pytest.fixture
def make_rigaku(tmp_path):
    """``make_rigaku(events, layout=None, name="a.bin") -> path``, events in order given."""

    def _make(events, layout=None, name="a.bin"):
        path = tmp_path / name
        path.write_bytes(rigaku_words(events, layout).tobytes())
        return str(path)

    return _make


@pytest.fixture
def make_rigaku_3m(tmp_path):
    """``make_rigaku_3m(events_by_module=None, name="scan") -> stem``.

    Writes ``<name>.bin.000`` to ``.005`` and returns ``<tmp_path>/<name>.bin``.
    ``events_by_module`` maps a file number to its events; a number it omits gets
    one event ``(0, 0, number + 1)``, so each module's first pixel tells them apart.
    """

    def _make(events_by_module=None, name="scan"):
        given = events_by_module or {}
        for n in range(6):
            words = rigaku_words(given.get(n, [(0, 0, n + 1)]))
            (tmp_path / f"{name}.bin.00{n}").write_bytes(words.tobytes())
        return str(tmp_path / f"{name}.bin")

    return _make


@pytest.fixture
def fake_timepix(monkeypatch):
    """Install a stand-in ``timepix_dataset`` package; ``members`` shape its class."""

    def install(**members):
        cls = type(
            "TimepixRawDataset", (), {"__init__": lambda self, fname: None, **members}
        )
        pkg = types.ModuleType("timepix_dataset")
        mod = types.ModuleType("timepix_dataset.dataset")
        mod.TimepixRawDataset = cls
        monkeypatch.setitem(sys.modules, "timepix_dataset", pkg)
        monkeypatch.setitem(sys.modules, "timepix_dataset.dataset", mod)

    return install
