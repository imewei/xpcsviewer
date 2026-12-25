"""Plain TIFF images and stacks, with placeholder geometry."""

from __future__ import annotations

from typing import Any

from ..base_reader import LoaderReader, get_fake_metadata
from ..formats.tiff import TiffDataset


class NativeFilesReader(LoaderReader):
    """Reader for a TIFF file that comes with no instrument metadata.

    Energy, distance, pixel size and beam center are the placeholders of
    :func:`get_fake_metadata`, for the user to edit.
    """

    def __init__(self, fname: str, **kwargs: Any) -> None:
        super().__init__(fname, TiffDataset(fname))
        self.ftype = "NativeFiles"

    def get_metadata(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Return the placeholder metadata, flagged as such."""
        metadata = super().get_metadata(*args, **kwargs)
        self.metadata_is_placeholder = True
        return metadata

    def _get_metadata(self, metadata_fname: str | None = None) -> dict[str, Any]:
        return get_fake_metadata()
