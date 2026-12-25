"""Synthetic detector-file fixtures for the reader tests."""

import struct

import numpy as np
import pytest

_IMM_HEADER_BYTES = 1024
# Byte offsets of the four header fields the loader reads. Written here directly,
# not through the loader's format string, so a wrong format is caught.
_IMM_COMPRESSION, _IMM_ROWS, _IMM_COLS, _IMM_DLEN = 4, 108, 112, 152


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
