"""Raw-reader registry, importable without Qt (``--help`` needs only the names)."""

from __future__ import annotations

# beamline -> (module, class) of its FileReader; where a reader is registered.
READERS: dict[str, tuple[str, str]] = {
    "APS_8IDI": ("xpcsviewer.simplemask.reader.beamlines.aps_8idi", "APS8IDIReader"),
    "APS_9IDD": ("xpcsviewer.simplemask.reader.beamlines.aps_9idd", "APS9IDDReader"),
    "NativeFiles": (
        "xpcsviewer.simplemask.reader.beamlines.native_files",
        "NativeFilesReader",
    ),
}

# Beamlines the CLI offers. Listed by hand: a reader can be registered before it
# is exposed.
SUPPORTED_BEAMLINES: tuple[str, ...] = ("APS_8IDI", "APS_9IDD", "NativeFiles")
