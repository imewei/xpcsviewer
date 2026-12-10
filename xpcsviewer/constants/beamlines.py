"""Raw-reader registry, importable without Qt (``--help`` needs only the names)."""

from __future__ import annotations

# beamline -> (module, class) of its FileReader; the one place a beamline is added.
READERS: dict[str, tuple[str, str]] = {
    "APS_8IDI": ("xpcsviewer.simplemask.reader.beamlines.aps_8idi", "APS8IDIReader"),
}

SUPPORTED_BEAMLINES: tuple[str, ...] = tuple(READERS)
