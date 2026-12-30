"""Core kernel for SimpleMask operations.

This module provides the SimpleMaskKernel class that handles all mask operations,
Q-map computation, partition generation, and ROI management.

Adapted from pySimpleMask for integration with XPCS Viewer.
"""

import copy
import dataclasses
import errno
import json
import logging
import ntpath
import numbers
import operator
import os
from collections.abc import Iterable, Mapping
from decimal import Decimal
from typing import Any, Literal

import h5py
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore
from skimage.draw import polygon2mask

from xpcsviewer.backends._conversions import ensure_numpy
from xpcsviewer.fileIO.qmap_utils import Q_UNIT_DISPLAY
from xpcsviewer.simplemask import mask_io
from xpcsviewer.simplemask.area_mask import (
    EmptyMaskError,
    MaskAssemble,
    beamstop_disc,
)
from xpcsviewer.simplemask.calibration import compute_center_from_ring
from xpcsviewer.simplemask.ellipse import ellipse_coordinates, fit_ellipse
from xpcsviewer.simplemask.outlier_removal import (
    MAX_RINGS,
    OutlierReport,
    box_outliers,
    ring_outliers,
)
from xpcsviewer.simplemask.partition_file import (
    PartitionFile,
    PartitionUnavailableError,
    _string_list,
    is_windows_rooted,
    validate_partition,
    write_partition_file,
)
from xpcsviewer.simplemask.partition_options import PartitionOptions, as_integer
from xpcsviewer.simplemask.pyqtgraph_mod import ImageViewROI, LineROI
from xpcsviewer.simplemask.qmap import compute_qmap, validate_geometry_values
from xpcsviewer.simplemask.rasterize import label_inclusive_groups
from xpcsviewer.simplemask.reader.io_utils import file_ids, with_real_paths
from xpcsviewer.simplemask.roi_geometry import (
    pixel_centre,
    pixel_index_at,
    roi_to_polygon,
)
from xpcsviewer.simplemask.utils import (
    ANGULAR_AXES,
    PartitionValidationError,
    combine_partitions,
    generate_group_partitions,
    generate_partition,
    optimize_integer_array,
    validate_partition_maps,
)
from xpcsviewer.utils.atomic_publish import FileIdentity, file_identity, publish_file
from xpcsviewer.utils.export_guard import ExportCollisionError, ExportGuard

pg.setConfigOptions(imageAxisOrder="row-major")

logger = logging.getLogger(__name__)

GEOMETRY_KEYS: tuple[str, ...] = ("bcx", "bcy", "det_dist", "pix_dim", "energy")
GeometrySource = Literal["file", "assumed", "user", "fit"]
_UNSET: Any = object()  # a legacy argument that was not passed


def _plain_option(value: Any) -> Any:
    """A recorded partition option as a JSON-serializable Python scalar.

    ``None`` and anything that is not a number or boolean stay as they are.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return operator.index(value)  # as binned; a subclass can redefine int()
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def _option_fallback(value: Any) -> Any:
    """``json.dumps`` default for recorded options: never raises.

    The options are provenance only, so an unusual value must not fail a save.
    """
    try:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, (np.floating, numbers.Real, Decimal)):
            return float(value)
        if isinstance(value, np.generic):
            return value.item()
        return repr(value)
    except Exception:
        return "<unserializable option>"


def _options_json(options: Mapping[str, Any] | None) -> str:
    """The recorded options as JSON; ``"{}"`` if they cannot be serialized at all."""
    try:
        return json.dumps(options or {}, default=_option_fallback)
    except Exception:
        # Cyclic values, digit limits: the encoder, not the default. A constant
        # message: formatting the exception or the values could itself raise.
        logger.warning("Recorded partition options could not be serialized; storing {}")
        return "{}"


def _plain(value: Any) -> Any:
    """A NumPy scalar as the Python scalar it holds (anything else unchanged)."""
    return value.item() if isinstance(value, np.generic) else value


def _unchanged(new: Any, committed: Any) -> bool:
    """``new`` resends the committed value: the very same object, or one whose
    plain Python form equals the committed one's.

    Both operands are compared as plain scalars, so NumPy cannot round one to
    the other's precision. A boolean never equals a committed number
    (``True == 1.0`` must not let a flag replace a calibration value) and an
    array is never a resend (it gets a named refusal instead of an ambiguous
    truth value).
    """
    if new is committed:
        return True
    if isinstance(new, np.ndarray) or isinstance(committed, np.ndarray):
        return False
    flag = (bool, np.bool_)
    return isinstance(new, flag) == isinstance(committed, flag) and bool(
        _plain(new) == _plain(committed)
    )


def _snapshot_source(
    bound: Any,
) -> tuple[tuple[str, ...], tuple[tuple[int, int], ...]]:
    """The source file's real path and its device and inode identity.

    A file that is gone gives nothing (its path still protects it); inode 0
    (some Windows file systems) identifies nothing. Never raises.
    """
    if not isinstance(bound, str) or not bound or not os.path.exists(bound):
        return (), ()
    try:
        return (os.path.realpath(bound),), file_ids([bound])
    except (OSError, ValueError):  # bookkeeping only: the bound path still protects
        return (), ()


def _is_rooted(text: str, path: Any = os.path) -> bool:
    """``text`` names its root completely: a drive and root (or UNC share) on
    Windows, a leading separator elsewhere. ``D:raw.h5`` and ``\\raw.h5`` are not."""
    if path is ntpath:
        return is_windows_rooted(text)
    return path.isabs(text)


class SimpleMaskKernel:
    """Core kernel for SimpleMask operations.

    This class manages mask creation, editing, Q-map computation,
    and partition generation for XPCS analysis.

    Attributes:
        shape: Detector shape as (height, width)
        detector_image: 2D array of detector data
        mask: Current combined mask array
        qmap: Dictionary of Q-map arrays
        qmap_unit: Dictionary of Q-map units
        metadata: Geometry metadata dictionary
        seed_mask: The mask the editor started from (the file's applied mask),
            or None when it started with every pixel valid
    """

    def __init__(
        self,
        pg_hdl: ImageViewROI | None = None,
        infobar: Any | None = None,
    ):
        """Initialize SimpleMask kernel.

        Args:
            pg_hdl: PyQtGraph ImageView handle for display
            infobar: Status bar widget for messages
        """
        self.detector_image: np.ndarray | None = None
        self.shape: tuple[int, int] | None = None
        self.qmap: dict[str, np.ndarray] | None = None
        self.qmap_unit: dict[str, str] | None = None
        self.mask: np.ndarray | None = None
        self.seed_mask: np.ndarray | None = None
        self.mask_kernel: MaskAssemble | None = None
        self.new_partition: dict | None = None
        # MaskAssemble.revision the installed partition was computed at.
        self._partition_revision: int | None = None
        self._partition_options: dict[str, Any] | None = None
        # The attrs of a restored partition; None once it is computed or discarded.
        self.restored_attrs: dict[str, Any] | None = None
        self._geometry_pending = False
        self.metadata: dict[str, Any] = {}
        self._geometry_source: dict[str, GeometrySource] = {}
        # Files the loaded masks were read from; a partition save must not replace them.
        self.mask_inputs: tuple[str, ...] = ()
        self.mask_inputs_complete = True
        self._source_real: tuple[str, ...] = ()
        self._source_ids: tuple[tuple[int, int], ...] = ()
        self.mask_input_ids: tuple[tuple[int, int], ...] = ()
        # The blemish files among them: a mask save must not replace those either
        # (the mask file itself may be replaced).
        self.blemish_inputs: tuple[str, ...] = ()
        self.blemish_inputs_complete = True
        self.blemish_input_ids: tuple[tuple[int, int], ...] = ()
        # Whether the last mask/blemish file applied was an exact transpose.
        self.last_load_transposed = False
        # Why the last mask/blemish load returned False (None after a success).
        self.last_load_error: str | None = None

        self.hdl = pg_hdl
        self.infobar = infobar

        if self.hdl is not None:
            self.hdl.scene.sigMouseMoved.connect(self.show_location)

    def is_ready(self) -> bool:
        """Check if kernel has data loaded.

        Returns:
            True if detector image is loaded
        """
        return self.detector_image is not None

    def invalidate_partition(self) -> None:
        """Discard the partition derived from the previous inputs."""
        self.new_partition = None
        self._partition_revision = None
        self._partition_options = None
        self.restored_attrs = None

    def _install_partition(self, partition: dict) -> None:
        """Store ``partition`` as current, stamped with the applied-state revision."""
        self.new_partition = partition
        self._partition_revision = (
            self.mask_kernel.revision if self.mask_kernel is not None else None
        )

    def restore_partition(self, record: PartitionFile) -> dict:
        """Install a saved partition as the current one.

        The record must describe the loaded data: same image shape, applied mask,
        geometry, map names and blemish. Only a result file's mask is loaded with
        it, not its blemish, so a partition drawn with a blemish does not restore
        from its own result file (compute it again). The blemish of a record that
        lists it in ``restored_unknown`` is a placeholder and is not compared.

        Returns:
            The partition dictionary, lengths in millimetres.

        Raises:
            ValueError: ``record`` is invalid or differs from the loaded data,
                naming what differs. Nothing is changed.
        """
        validate_partition(record)
        attrs = dict(record.attrs)
        unknown = _string_list(attrs.get("restored_unknown", []), "restored_unknown")
        if "restored_unknown" in attrs:
            attrs["restored_unknown"] = unknown  # keep the decoded form we checked
        if self.mask_kernel is None or self.mask is None or self.qmap is None:
            raise ValueError("no data loaded")
        if self._geometry_pending:
            raise ValueError("geometry edits are not applied; generate the Q-map first")
        if record.mask.shape != self.shape:
            raise ValueError(
                f"mask: shape {record.mask.shape} differs from the image shape "
                f"{self.shape}"
            )
        mask = record.mask != 0
        if differs := np.count_nonzero(mask != self.mask):
            raise ValueError(f"mask differs from the applied mask in {differs} pixels")
        self._require_same_geometry(record.geometry)
        names = tuple(record.map_names)
        if names != ("eq", "ephi") and not set(names) <= set(self.qmap):
            raise ValueError(f"map_names {names} are not maps of this Q-map")
        blemish = self.mask_kernel.blemish
        if "blemish" not in unknown and not np.array_equal(
            record.blemish != 0, blemish
        ):
            raise ValueError(
                "blemish differs from the loaded one (a result file's blemish is "
                "not applied on load)"
            )

        center = self.display_center()
        partition = {
            "beam_center_x": center[0],
            "beam_center_y": center[1],
            "pixel_size": self.metadata["pix_dim"],
            "mask": mask,
            "blemish": np.array(blemish, dtype=bool),
            "energy": self.metadata["energy"],
            "detector_distance": self.metadata["det_dist"],
            "map_names": list(names),
            "map_units": list(record.map_units),
            "source_file": self.metadata.get("source_file", ""),
        }
        for prefix in ("dynamic", "static"):
            # compute_partition's label dtype; a file stores a narrower one
            partition[f"{prefix}_roi_map"] = np.array(
                getattr(record, f"{prefix}_roi_map"), dtype=np.uint32
            )
            partition[f"{prefix}_index_mapping"] = np.array(
                getattr(record, f"{prefix}_index_mapping")
            )
            partition[f"{prefix}_num_pts"] = list(getattr(record, f"{prefix}_num_pts"))
            for i, v_list in enumerate(getattr(record, f"{prefix}_v_list")):
                partition[f"{prefix}_v_list_dim{i}"] = np.array(v_list)

        self.invalidate_partition()
        self._install_partition(partition)
        self.restored_attrs = attrs
        return partition

    def _require_same_geometry(self, geometry: Mapping[str, Any]) -> None:
        """Raise naming the first geometry field that differs from the loaded one.

        The centre is compared on the image, where a partition file records it.
        """
        stype = self.metadata.get("stype", "Transmission")
        saved = geometry.get("stype", "Transmission")
        if saved != stype:
            raise ValueError(f"stype: saved {saved!r}, loaded {stype!r}")
        if stype != "Transmission":
            raise ValueError(f"stype: restoring a {stype} partition is not supported")
        x, y = self.display_center()
        metadata = self.metadata
        # field, saved, loaded, rtol, atol
        for name, found, expected, rtol, atol in (
            ("beam_center_x", geometry["beam_center_x"], x, 1e-9, 1e-9),
            ("beam_center_y", geometry["beam_center_y"], y, 1e-9, 1e-9),
            *(
                (
                    key,
                    geometry.get(key, 0.0),
                    metadata.get(key) or 0.0,
                    0.0,
                    1e-9,
                )
                for key in ("swing_angle_horizontal", "swing_angle_vertical")
            ),
            (
                "pixel_size",
                geometry["pixel_size_m"] * 1000.0,
                metadata["pix_dim"],
                1e-9,
                0.0,
            ),
            (
                "detector_distance",
                geometry["detector_distance_m"] * 1000.0,
                metadata["det_dist"],
                1e-9,
                0.0,
            ),
            ("energy", geometry["energy_kev"], metadata["energy"], 1e-9, 0.0),
        ):
            if not np.isclose(float(found), float(expected), rtol=rtol, atol=atol):
                raise ValueError(f"{name}: saved {found}, loaded {expected}")

    @property
    def partition_options(self) -> dict | None:
        """A copy of the options of the current partition, or ``None``."""
        return copy.deepcopy(self._partition_options)

    @property
    def geometry_pending(self) -> bool:
        """True while geometry edits are not applied to the Q-map."""
        return self._geometry_pending

    def set_geometry_pending(self, pending: bool) -> None:
        """Prevent partition computation while geometry edits are unapplied."""
        self._geometry_pending = pending
        if pending:
            self.invalidate_partition()

    def clear_data(self) -> None:
        """Discard the loaded detector data and derived results."""
        self.invalidate_partition()
        self.set_geometry_pending(False)
        self.detector_image = self.shape = self.mask = self.mask_kernel = None
        self.seed_mask = None
        self.qmap = self.qmap_unit = None
        self.metadata = {}
        self._geometry_source = {}
        self.mask_inputs, self.mask_inputs_complete = (), True
        self.mask_input_ids = ()
        self.blemish_inputs, self.blemish_inputs_complete = (), True
        self.blemish_input_ids = ()
        self._source_real = ()
        self._source_ids = ()

    def read_data(
        self,
        detector_image: np.ndarray,
        metadata: dict[str, Any],
        *,
        qmap_result: tuple[dict[str, np.ndarray], dict[str, str]] | None = None,
    ) -> bool:
        """Load detector data and initialize mask.

        Args:
            detector_image: 2D array of detector counts
            metadata: Dictionary with geometry parameters:

                - bcx: Beam center X (column)
                - bcy: Beam center Y (row)
                - det_dist: Detector distance (mm)
                - pix_dim: Pixel size (mm)
                - energy: X-ray energy (keV)
                - shape: Detector shape (height, width)
                - mask: optional 2-D array of ``shape`` (nonzero = valid pixel),
                  the file's own mask; it is the editor's base layer (kept as
                  ``seed_mask``). A missing key or a different shape starts with
                  every pixel accepted.
                - source_file: optional path of the analysis file the image
                  came from; no export may overwrite it (``_claim_output``).
            qmap_result: Precomputed Q-map and units for the supplied geometry.

        Returns:
            True if successful
        """
        image = detector_image.copy()
        shape = image.shape
        metadata = metadata.copy()
        metadata["shape"] = shape
        # Bound now: a relative source must not follow a later chdir.
        metadata["source_file"] = self._recorded_source_file(
            metadata.get("source_file")
        ) or metadata.get("source_file", "")
        # An array in the metadata would break dict comparisons (update_parameters).
        seed = metadata.pop("mask", None)
        base_mask = None
        if seed is not None:
            seed = np.asarray(seed)
            if seed.shape == shape:
                base_mask = np.isfinite(seed) & (seed > 0)
            else:
                logger.warning(
                    f"Ignoring the file's mask: its shape {seed.shape} differs "
                    f"from the detector image shape {shape}"
                )

        # Fill in defaults for missing geometry parameters so Q-map
        # computation can proceed even when HDF5 metadata is incomplete.
        # These match the spinbox defaults in simplemask_ui.py.
        _geometry_defaults = {
            "pix_dim": 0.075,
            "energy": 10.0,
            "det_dist": 5000.0,
            "bcx": shape[1] / 2.0,
            "bcy": shape[0] / 2.0,
        }
        defaulted = {k for k in GEOMETRY_KEYS if metadata.get(k) is None}
        placeholder = bool(metadata.pop("geometry_is_placeholder", False))
        # Reflection takes no default: compute_qmap names what is missing.
        if metadata.get("stype") == "Reflection":
            _geometry_defaults = {}
        for key, default in _geometry_defaults.items():
            if metadata.get(key) is None:
                logger.info(
                    f"Geometry parameter '{key}' missing from HDF5 metadata, "
                    f"using default: {default}"
                )
                metadata[key] = default

        mask_kernel = MaskAssemble(shape, image, initial_mask=base_mask)
        mask = mask_kernel.get_mask()
        # Resolved before any state changes: nothing below may abort the install.
        source_real, source_ids = _snapshot_source(metadata["source_file"])
        # A reflection map can be refused for its inputs, so compute it while the
        # previous state is still whole. A transmission failure empties the editor.
        if qmap_result is None and metadata.get("stype") == "Reflection":
            qmap_result = self._stage_geometry(metadata)
        self.clear_data()
        self._geometry_source = {
            k: "assumed" if placeholder or k in defaulted else "file"
            for k in GEOMETRY_KEYS
        }
        self.detector_image, self.shape, self.metadata = image, shape, metadata
        # The physical file now, beside the spelling, and the file itself: a link
        # retargeted or a rename later must not unprotect what was installed.
        self._source_real, self._source_ids = source_real, source_ids
        self.mask = mask
        self.seed_mask = None if base_mask is None else base_mask.copy()
        if qmap_result is None:
            self._apply_geometry(metadata)
        else:
            self.qmap, self.qmap_unit = qmap_result

        self.mask_kernel = mask_kernel
        self.mask_kernel.update_qmap(self.qmap)

        return True

    def compute_qmap(self) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        """Recompute Q-map from current metadata.

        Returns:
            Tuple of (qmap_dict, units_dict)
        """
        self.invalidate_partition()
        return self._apply_geometry(self.metadata)

    def _apply_geometry(
        self, metadata: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        qmap, units = self._stage_geometry(metadata)
        self._commit_geometry(metadata, qmap, units)
        return qmap, units

    def _stage_geometry(
        self, metadata: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        """Compute the Q-map for ``metadata`` without changing any state."""
        stype = metadata.get("stype", "Transmission")
        logger.debug(f"compute_qmap: stype={stype}, shape={metadata.get('shape')}")
        return compute_qmap(stype, metadata)

    def _commit_geometry(
        self,
        metadata: dict[str, Any],
        qmap: dict[str, np.ndarray],
        units: dict[str, str],
    ) -> None:
        self.metadata = metadata
        self.qmap, self.qmap_unit = qmap, units
        if self.mask_kernel is not None:
            self.mask_kernel.update_qmap(qmap)
        if logger.isEnabledFor(logging.DEBUG) and qmap:
            sqmap = qmap.get("sqmap")
            if sqmap is not None:
                logger.debug(f"compute_qmap: result sqmap shape={sqmap.shape}")

    def mask_action(self, action: Literal["undo", "redo", "reset"] = "undo") -> None:
        """Execute undo/redo/reset on mask history.

        Args:
            action: One of "undo", "redo", or "reset"
        """
        if self.mask_kernel is None:
            return
        self.mask_kernel.redo_undo(action=action)
        self.mask_apply()

    def mask_apply(
        self,
        target: str | None = None,
        *,
        blemish_source: str | None = None,
        group_labels: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply a mask type and update current mask.

        Args:
            target: Mask type to apply, or None to get current mask
            blemish_source: ``"<file>:<dataset>"`` of a ``mask_blemish`` apply
            group_labels: Labels stored with a ``mask_draw`` apply

        Returns:
            Current combined mask array

        Raises:
            ValueError: ``group_labels`` is given for a target other than
                ``mask_draw``, or the labels or a blemish source are invalid.
            EmptyMaskError: the apply would exclude every pixel; nothing changed.
        """
        if group_labels is not None and target != "mask_draw":
            msg = f"group_labels apply only to mask_draw, not {target!r}"
            raise ValueError(msg)
        if self.mask_kernel is None or self.mask is None:
            return self.mask if self.mask is not None else np.zeros((0, 0), dtype=bool)

        self.mask_kernel.apply(
            target, blemish_source=blemish_source, group_labels=group_labels
        )
        # Any change of applied state (labels, blemish too) moves the revision.
        if (
            self.new_partition is not None
            and self.mask_kernel.revision != self._partition_revision
        ):
            self.invalidate_partition()
        # A copy: the apply result is the stored history array.
        self.mask = self.mask_kernel.get_mask()
        return self.mask

    def preview_layer(self, target: str, **params: Any) -> np.ndarray:
        """Evaluate ``target`` and return the combined mask applying it would give.

        ``params`` are the worker's own parameters (``MaskBase.evaluate`` of the
        ``target`` worker). History, mask and partition are untouched. A file
        worker's read failure is not reported here: use ``load_mask`` /
        ``load_blemish`` for files.
        """
        if self.mask_kernel is None:
            msg = "no data loaded"
            raise RuntimeError(msg)
        self.mask_kernel.evaluate(target, **params)
        return self.mask_kernel.combined_with(target)

    def apply_layer(
        self,
        target: str,
        *,
        blemish_source: str | None = None,
        group_labels: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply the last evaluated ``target`` worker; return a copy of the mask.

        Raises:
            ValueError: as ``mask_apply`` (``group_labels`` only for ``mask_draw``).
            EmptyMaskError: the apply would exclude every pixel; nothing changed.
        """
        return self.mask_apply(
            target, blemish_source=blemish_source, group_labels=group_labels
        ).copy()

    def find_outliers(
        self,
        kind: Literal["rings", "boxes"],
        *,
        num: int,
        method: Literal["percentile", "mad"],
        cutoff: float,
        region: np.ndarray | None = None,
    ) -> OutlierReport:
        """Search the detector image for outlier pixels and stage them.

        The ``mask_outlier`` worker is set to the flagged pixels; nothing is
        applied. Applied exclusions are not eligible, so they never skew a
        region's statistics.

        Args:
            kind: ``"rings"`` (linear q partition) or ``"boxes"`` (adjacent tiles).
            num: Ring count for rings, box edge in pixels for boxes.
            method: ``"percentile"`` or ``"mad"``.
            cutoff: Multiple of the spread beyond which a pixel is flagged.
            region: Boxes only: boolean array whose bounding box limits the grid.

        Raises:
            ValueError: no data or Q-map, geometry edits pending, no eligible
                pixel, invalid parameters, more than ``MAX_RINGS`` rings or more
                than ``MAX_BOX_TILES`` boxes.
        """
        if (
            self.mask_kernel is None
            or self.detector_image is None
            or self.mask is None
            or self.shape is None
        ):
            msg = "no data loaded"
            raise ValueError(msg)
        if self._geometry_pending:
            msg = "geometry edits are not applied; generate the Q-map first"
            raise ValueError(msg)
        if kind not in ("rings", "boxes"):
            msg = f"kind must be 'rings' or 'boxes', got {kind!r}"
            raise ValueError(msg)
        if int(num) != num or num < 1:
            msg = f"num must be a positive integer, got {num!r}"
            raise ValueError(msg)
        image = self.detector_image
        if kind == "rings":
            if num > MAX_RINGS:
                msg = f"at most {MAX_RINGS} rings, got {num}"
                raise ValueError(msg)
            if self.qmap is None:
                msg = "no Q-map: generate the Q-map first"
                raise ValueError(msg)
            q = self.qmap["q"]
            eligible = self.mask & np.isfinite(image) & np.isfinite(q)
            if not eligible.any():
                msg = "no eligible pixel (valid in the mask with a finite value and q)"
                raise ValueError(msg)
            pack = generate_partition("q", eligible, q, int(num), style="linear")
            report = ring_outliers(
                pack["v_list"], pack["partition"], image, method, cutoff
            )
        else:
            if not (self.mask & np.isfinite(image) & (image > 0)).any():
                msg = "no eligible pixel (valid in the mask with a finite value > 0)"
                raise ValueError(msg)
            report = box_outliers(
                image, self.mask, int(num), method, cutoff, region=region
            )
            if not report.examined:  # eligible pixels, but none inside the region
                msg = "no eligible pixel in the region"
                raise ValueError(msg)
        self.mask_kernel.evaluate("mask_outlier", zero_loc=report.zero_loc)
        return report

    def roi_region(self, label: str) -> np.ndarray | None:
        """Boolean image of the pixels under the ROI ``label``; None if absent."""
        if self.hdl is None or self.shape is None:
            return None
        roi = self.hdl.roi_items.get(label)
        if roi is None:
            return None
        return polygon2mask(self.shape, roi_to_polygon(roi, self.hdl.imageItem))

    def blemish_sources(self) -> tuple[str, ...]:
        """Blemish files applied up to the current history state, in order."""
        return self.mask_kernel.blemish_sources() if self.mask_kernel else ()

    def _claim_output(
        self,
        path: str,
        what: str,
        input_paths: Iterable[str] = (),
        identities: Iterable[tuple[int, int]] | None = None,
    ) -> str:
        """The write gate: refuse a destination that is a file in use as input.

        The loaded detector's own source file is always protected, besides the
        ``input_paths`` the caller knows about (raw file, files of the viewer).

        Raises:
            ExportCollisionError: ``path`` resolves to one of those files.
        """
        return ExportGuard(
            self._protected_inputs(input_paths),
            self.source_identities() if identities is None else identities,
        ).claim(path, what)

    def _protected_inputs(self, input_paths: Iterable[str]) -> list[str]:
        """``input_paths`` plus the loaded source file: what no export may replace."""
        return [*input_paths, *self.source_inputs()]

    def source_identities(self) -> tuple[tuple[int, int], ...]:
        """Device and inode of the source file as installed (empty if unknown)."""
        return self._source_ids

    def input_identities(self) -> tuple[tuple[int, int], ...]:
        """The source's and the loaded masks' device and inode: what a partition
        is built from, whatever it was renamed to since."""
        return (*self._source_ids, *self.mask_input_ids)

    def source_inputs(self) -> list[str]:
        """The analysis file the image came from, as bound at install (and as the
        record spells it) and as it resolved then: both must be protected."""
        source = self.metadata.get("source_file")
        text = self._recorded_source_file(source)
        spelled = [text] if text else []
        return list(dict.fromkeys([*with_real_paths(spelled), *self._source_real]))

    def save_mask(
        self,
        save_name: str,
        input_paths: Iterable[str] = (),
        fmt: Literal["hdf5", "tiff"] = "hdf5",
        *,
        replace: bool = True,
        confirmed_identity: FileIdentity | None = None,
        input_identities: Iterable[tuple[int, int]] = (),
    ) -> None:
        """Save the mask (True = valid) as HDF5 or TIFF, atomically.

        The loaded blemish files are protected here too (path and inode), but the
        loaded mask file may be replaced.

        Args:
            save_name: Output file path
            input_paths: Files that must never be overwritten (see `_claim_output`)
            fmt: ``"hdf5"`` (``/mask``, uint8) or ``"tiff"`` (uint8, 1 = valid)
            replace: Replace an existing file (default True; the editor passes False
                when it publishes a new name)
            confirmed_identity: Identity of the file the user confirmed replacing;
                a file that was deleted, changed or re-linked since is not written.
                Needs ``replace=True``.
            input_identities: Device and inode of further inputs the caller read
                (the raw loader's files), protected whatever they were renamed to

        The mask is staged beside the target and published by ``publish_file``,
        so a failed save leaves the previous file as it was. A link is followed
        and the file's permission bits are kept. In a directory the user cannot
        write, an existing file is written in place instead.

        Raises:
            ValueError: ``confirmed_identity`` is given with ``replace=False``.
            ExportCollisionError: ``save_name`` is one of the input files.
            FileExistsError: the file exists and ``replace`` is False, or it
                changed after ``confirmed_identity`` was taken, or ``replace`` is
                set over an existing file while the loaded blemish files cannot
                all be listed.
            OSError: the file cannot be written, or is read-only
                (``PermissionError``).
        """
        if confirmed_identity is not None and not replace:
            msg = "confirmed_identity confirms a replacement: pass replace=True"
            raise ValueError(msg)
        if self.mask is None:
            logger.warning("No mask to save")
            return

        input_paths = (*input_paths, *self.blemish_inputs)  # a generator is used up
        ids = (
            *self.source_identities(),
            *input_identities,
            *self.blemish_input_ids,
        )
        save_name = self._claim_output(save_name, "mask", input_paths, ids)
        if not self.blemish_inputs_complete:
            # as save_partition does for the loaded masks: an existing destination
            # might be one of the unlisted files, a new name is published unreplaced
            if replace and os.path.lexists(save_name):
                raise FileExistsError(
                    f"{save_name}: not replaced, because the files the loaded "
                    "blemish was read from cannot all be determined; choose a new "
                    "file name"
                )
            if confirmed_identity is not None:
                raise FileExistsError(
                    f"{save_name} changed after you confirmed replacing it"
                )
            replace = False
        keep = self.mask
        inputs = self._protected_inputs(input_paths)

        # Only for the identity and permission checks and the in-place fallback:
        # publish_file gets the name itself, so it can see a link re-pointed
        # while the mask was written.
        target = os.path.realpath(save_name)
        directory = os.path.dirname(target)
        try:
            exists = os.path.exists(target)
            if confirmed_identity is not None:
                if not replace or file_identity(target) != confirmed_identity:
                    raise FileExistsError(
                        errno.EEXIST,
                        "file changed after you confirmed replacing it",
                        target,
                    )
            elif exists and not replace:
                raise FileExistsError(errno.EEXIST, "file exists", target)
            if exists and not os.access(target, os.W_OK):
                raise PermissionError(errno.EACCES, "file is read-only", target)
            if not exists or os.access(directory, os.W_OK | os.X_OK):
                publish_file(
                    save_name,
                    lambda path: mask_io.write_mask(path, keep, fmt),
                    replace=replace,
                    input_paths=inputs,
                    confirmed_identity=confirmed_identity,
                )
            else:
                # shortcut: a directory the user cannot write keeps the in-place
                # write; upgrade if such a save must also survive a failure.
                # Opened once, without truncating, and checked on the handle: a
                # file swapped in from here on is never written.
                with open(target, "r+b") as handle:
                    opened = os.fstat(handle.fileno())
                    if os.path.realpath(save_name) != target or (
                        confirmed_identity is not None
                        and file_identity(handle.fileno()) != confirmed_identity
                    ):
                        raise FileExistsError(
                            errno.EEXIST,
                            "file changed after you confirmed replacing it",
                            save_name,
                        )
                    if fmt == "hdf5" and h5py.is_hdf5(target):
                        # HDF5 refuses this while a reader or writer has the file
                        # open; a plain handle would truncate it under them
                        h5py.File(target, "r+").close()
                    handle.truncate(0)
                    mask_io.write_mask(handle, keep, fmt)
                if not os.path.samestat(os.stat(save_name), opened):
                    raise FileExistsError(
                        errno.EEXIST,
                        "file changed while the mask was written",
                        save_name,
                    )
        except ExportCollisionError:
            raise  # a ValueError, but not a failed write
        except (OSError, RuntimeError, ValueError, TypeError) as e:
            logger.error(f"Failed to save mask to {save_name}: {e}")
            if not isinstance(e, OSError):  # how h5py reports some write errors
                raise OSError(str(e)) from e
            raise

    def load_mask(self, fname: str, key: str | None = "mask") -> bool:
        """Load mask from an HDF5 or TIFF file.

        Args:
            fname: Path to the mask file (.h5/.hdf5/.hdf or .tif/.tiff)
            key: Dataset key for mask data; None for a TIFF file, or to take an
                HDF5 file's only candidate

        Returns:
            True if a mask of the detector shape (or its transpose) was read
            and applied; False leaves the current mask and history unchanged
            (including a file that would exclude every pixel).
        """
        return self._load_layer("mask_file", fname, key)

    def load_blemish(self, fname: str, key: str | None, *, source: str) -> bool:
        """Load a blemish layer from ``fname``/``key`` and apply it.

        Args:
            fname: Path to the file
            key: Dataset key (None lets the reader choose)
            source: ``"<file>:<dataset>"`` recorded with the applied layer

        Returns:
            True if the layer was read and applied; False changes nothing and
            records no source.
        """
        return self._load_layer("mask_blemish", fname, key, blemish_source=source)

    def _load_layer(
        self,
        target: str,
        fname: str,
        key: str | None,
        blemish_source: str | None = None,
    ) -> bool:
        self.last_load_transposed = False
        self.last_load_error = None
        if self.mask_kernel is None:
            self.last_load_error = "no data is loaded"
            return False

        # MaskAssemble.evaluate returns a description, not a success flag.
        worker = self.mask_kernel.workers[target]
        loaded = worker.evaluate(fname=fname, key=key)
        # Even a refused file was read, and nothing may replace it while its
        # content could have shaped the partition.
        self.mask_inputs = tuple(
            dict.fromkeys([*self.mask_inputs, *worker.input_files])
        )
        self.mask_inputs_complete = self.mask_inputs_complete and worker.inputs_complete
        self.mask_input_ids = tuple(
            dict.fromkeys([*self.mask_input_ids, *worker.input_ids])
        )
        if target == "mask_blemish":
            self.blemish_inputs = tuple(
                dict.fromkeys([*self.blemish_inputs, *worker.input_files])
            )
            self.blemish_inputs_complete = (
                self.blemish_inputs_complete and worker.inputs_complete
            )
            self.blemish_input_ids = tuple(
                dict.fromkeys([*self.blemish_input_ids, *worker.input_ids])
            )
        if not loaded:
            self.last_load_error = worker.last_error
            return False
        try:
            self.mask_apply(target, blemish_source=blemish_source)
        except EmptyMaskError:
            self.last_load_error = "it would exclude every pixel"
            return False
        self.last_load_transposed = worker.transposed
        return True

    @staticmethod
    def _recorded_source_file(source: str | os.PathLike[str] | None) -> str:
        """Absolute spelling of the source: a given absolute path is kept as is and
        a relative one is joined to the working directory (``abspath`` would
        collapse ``..`` behind a symlink to another file)."""
        if not isinstance(source, (str, os.PathLike)) or not os.fspath(source):
            return ""
        text = os.fspath(source)
        if _is_rooted(text):
            return text
        # Windows: the native call binds 'D:raw.h5' and '\\raw.h5' to their drive's
        # directory. POSIX: join, since abspath would collapse '..' behind a symlink.
        return (
            os.path.abspath(text)
            if os.name == "nt"
            else os.path.join(os.getcwd(), text)
        )

    def build_partition_record(self) -> PartitionFile:
        """Build the standalone-file record of the current partition.

        Everything is copied; lengths go from millimetres to metres.

        Raises:
            PartitionUnavailableError: no fresh partition exists.
            PartitionValidationError: some geometry is still an assumed default.
        """
        partition = self.new_partition
        if partition is None or self.detector_image is None:
            raise PartitionUnavailableError(
                "No fresh partition to save: compute the partition first"
            )
        assumed = self.assumed_geometry()
        if assumed:
            raise PartitionValidationError(
                "assumed geometry: " + ", ".join(sorted(assumed))
            )

        restored = self.restored_attrs
        attrs: dict[str, Any]
        if restored is None:
            attrs = {
                "partition_options": _options_json(self._partition_options),
                # Any blemish change drops the partition, so these match the mask.
                "blemish_sources": json.dumps(list(self.blemish_sources())),
            }
        else:  # what the saved partition said, and nothing it did not say
            attrs = {
                key: restored[key]
                for key in (
                    "partition_options",
                    "blemish_sources",
                    "restored_unknown",
                    "combined_from",
                    "combine_note",
                )
                if key in restored
            }
            if "restored_unknown" in attrs:  # the only mutable one
                attrs["restored_unknown"] = list(attrs["restored_unknown"])
        attrs["geometry_source"] = json.dumps(self.geometry_source(), sort_keys=True)
        if "source_frames" in self.metadata:
            attrs["source_frames"] = json.dumps(self.metadata["source_frames"])
        stype = str(self.metadata.get("stype", "Transmission"))
        reflection = stype == "Reflection"
        geometry = {
            "beam_center_x": float(partition["beam_center_x"]),
            "beam_center_y": float(partition["beam_center_y"]),
            "pixel_size_m": float(partition["pixel_size"]) / 1000.0,
            "detector_distance_m": float(partition["detector_distance"]) / 1000.0,
            "energy_kev": float(partition["energy"]),
            "stype": stype,
        }
        # The reflection Q-map has no swing, so the centre above is the stored one.
        for key in ("swing_angle_horizontal", "swing_angle_vertical"):
            geometry[key] = 0.0 if reflection else float(self.metadata.get(key) or 0.0)
        if reflection:
            for key in ("alpha_i_deg", "specular_x", "specular_y"):
                geometry[key] = float(self.metadata[key])
        return PartitionFile(
            mask=np.asarray(partition["mask"]).astype(np.uint8),
            blemish=np.asarray(partition["blemish"]).astype(np.uint8),
            dynamic_roi_map=optimize_integer_array(
                np.array(partition["dynamic_roi_map"])
            ),
            static_roi_map=optimize_integer_array(
                np.array(partition["static_roi_map"])
            ),
            dynamic_num_pts=(
                int(partition["dynamic_num_pts"][0]),
                int(partition["dynamic_num_pts"][1]),
            ),
            static_num_pts=(
                int(partition["static_num_pts"][0]),
                int(partition["static_num_pts"][1]),
            ),
            dynamic_v_list=(
                np.array(partition["dynamic_v_list_dim0"]),
                np.array(partition["dynamic_v_list_dim1"]),
            ),
            static_v_list=(
                np.array(partition["static_v_list_dim0"]),
                np.array(partition["static_v_list_dim1"]),
            ),
            dynamic_index_mapping=np.array(partition["dynamic_index_mapping"]),
            static_index_mapping=np.array(partition["static_index_mapping"]),
            map_names=(partition["map_names"][0], partition["map_names"][1]),
            map_units=(partition["map_units"][0], partition["map_units"][1]),
            geometry=geometry,
            source_file=self._recorded_source_file(partition.get("source_file")),
            scattering=self.detector_image.astype(np.float32),
            attrs=attrs,
            length_unit_source="file",
            frame_note=self.metadata.get("source_frame_note", ""),
        )

    def save_partition(
        self,
        save_fname: str,
        root: str = "/qmap",
        input_paths: Iterable[str] = (),
        *,
        replace: bool = False,
        confirmed_identity: FileIdentity | None = None,
        input_identities: Iterable[tuple[int, int]] = (),
    ) -> None:
        """Save the partition as a standalone HDF5 file, atomically.

        Args:
            save_fname: Output file path (.h5/.hdf5)
            root: HDF5 group path for partition data; only ``/qmap`` is supported
            input_paths: Files that must never be overwritten (see `_claim_output`)
            replace: Replace an existing destination (see ``publish_file``)
            confirmed_identity: Identity of the destination the user confirmed
                replacing; a destination that changed since is not overwritten
            input_identities: Device and inode of further inputs the caller read
                (the raw loader's files), protected whatever they were renamed to

        The partition itself is left unchanged.

        Raises:
            ValueError: ``root`` is not ``/qmap``.
            PartitionUnavailableError: no fresh partition exists.
            ExportCollisionError: ``save_fname`` is one of the input files.
            PartitionValidationError: the geometry is assumed or the record invalid.
            FileExistsError: the destination exists (or changed since confirmed),
                or ``replace`` is set over an existing file while the loaded mask's
                files cannot all be listed.
        """
        if root != "/qmap":
            raise ValueError(f'root must be "/qmap", got {root!r}')
        if self.new_partition is None:
            raise PartitionUnavailableError(
                "No fresh partition to save: compute the partition first"
            )
        if confirmed_identity is not None and not replace:
            raise ValueError("confirmed_identity requires replace=True")
        if not self.mask_inputs_complete:
            # The loaded mask's files cannot all be listed: an existing destination
            # might be one. A new name is safe only if it is published without
            # replacing, even if another writer creates it while staging. A
            # confirmed replacement is never downgraded (that would recreate a
            # destination that vanished since).
            if replace and os.path.lexists(save_fname):
                raise FileExistsError(
                    f"{save_fname}: not replaced, because the files the loaded mask "
                    "was read from cannot all be determined; choose a new file name"
                )
            if confirmed_identity is not None:
                raise FileExistsError(
                    f"{save_fname} changed after you confirmed replacing it"
                )
            replace = False
        inputs = (*input_paths, *self.source_inputs(), *self.mask_inputs)
        ids = (*self.input_identities(), *input_identities)
        self._claim_output(save_fname, "partition", inputs, ids)
        write_partition_file(
            self.build_partition_record(),
            save_fname,
            input_paths=inputs,
            input_identities=ids,
            replace=replace,
            confirmed_identity=confirmed_identity,
        )

    def show_location(self, pos) -> None:
        """Display pixel coordinates and Q values at mouse position.

        Args:
            pos: Mouse scene position
        """
        if self.hdl is None or self.shape is None:
            return
        if not self.hdl.scene.itemsBoundingRect().contains(pos):
            return

        mouse_point = self.hdl.getView().mapSceneToView(pos)
        col, row = pixel_index_at(self.hdl.imageItem, mouse_point.x(), mouse_point.y())
        msg = self.location_text(col, row)
        if msg is None or self.infobar is None:
            return
        # The value drawn under the cursor (log or linear); overlays are not 2D.
        shown = self.hdl.imageItem.image
        if shown is not None and shown.shape == self.shape:
            msg += f", shown={shown[row, col]:.3f}"
        self.infobar.clearMessage()
        self.infobar.showMessage(msg)

    def location_text(self, col: int, row: int) -> str | None:
        """Describe pixel ``(col, row)``, or None outside the image."""
        if self.shape is None or not (
            0 <= row < self.shape[0] and 0 <= col < self.shape[1]
        ):
            return None
        parts = [f"x={col}", f"y={row}"]
        qmap = self.qmap or {}
        parts += [
            f"{key}={qmap[key][row, col]:.3f} deg"
            for key in ("phi", "TTH")
            if key in qmap
        ]
        q_map = qmap.get("q", qmap.get("sqmap"))
        if q_map is not None:
            parts.append(f"q={q_map[row, col]:.4f} {Q_UNIT_DISPLAY}")
        if self.detector_image is not None:
            parts.append(f"I={self.detector_image[row, col]:.1f}")
        return ", ".join(parts)

    def show_saxs(
        self,
        cmap: str = "jet",
        log: bool = True,
        plot_center: bool = True,
    ) -> None:
        """Display detector image with optional beam center marker.

        Args:
            cmap: Matplotlib colormap name
            log: Whether to use log scale (unused, kept for API compatibility)
            plot_center: Whether to display beam center marker
        """
        if self.detector_image is None or self.hdl is None:
            return

        self.hdl.clear()
        center = self.display_center()

        # Create display data (original + mask overlay)
        # Convert to NumPy to guard against JAX arrays at PyQtGraph boundary (BUG-027)
        data = self.detector_image.copy()
        self.hdl.setImage(ensure_numpy(data))
        self.hdl.adjust_viewbox()
        self.hdl.set_colormap(cmap)

        if plot_center and center[0] is not None and center[1] is not None:
            t = pg.ScatterPlotItem()
            x, y = pixel_centre(self.hdl.imageItem, center[0], center[1])
            t.addPoints(x=[x], y=[y], symbol="+", size=15)
            self.hdl.add_item(t, label="center")

    def drawable_masks(self) -> list[tuple[str, np.ndarray]]:
        """``(sl_mode, filled)`` for each pending ``roi_`` item that would
        change the mask, rasterising each ROI exactly once.

        Skips ROIs without ``sl_mode``, with non-finite or collinear vertices
        (rank < 2, not signed area: a self-crossing polyline has zero area yet
        fills pixels), or that cover no image pixel.
        """
        if self.hdl is None or self.shape is None:
            return []
        drawn = []
        for key, roi in self.hdl.roi_items.items():
            if not key.startswith("roi_") or not hasattr(roi, "sl_mode"):
                continue
            v = roi_to_polygon(roi, self.hdl.imageItem)
            if (
                not np.isfinite(v).all()
                or len(v) < 3
                or np.linalg.matrix_rank(v - v.mean(axis=0), tol=1e-9) < 2
            ):
                continue
            filled = polygon2mask(self.shape, v)
            if filled.any():
                drawn.append((roi.sl_mode, filled))
        return drawn

    def apply_drawing(
        self, drawn: list[tuple[str, np.ndarray]] | None = None
    ) -> np.ndarray:
        """Combine the pending drawing ROIs into the draw layer and remove them.

        The draw layer is replaced on every Apply, so the new layer starts from
        the drawn exclusions already in the current history state: exclusive
        shapes add to them, "erase" shapes subtract from them (and from nothing
        else: other mask layers are separate), and "inclusive" shapes keep only
        their own region.

        Args:
            drawn: result of `drawable_masks` from the same Apply, so the
                caller's emptiness check does not rasterise a second time.

        Returns:
            Boolean keep-mask of ``self.shape`` (all True when nothing is drawn)
        """
        if self.detector_image is None or self.hdl is None or self.shape is None:
            return np.ones(self.shape, dtype=bool) if self.shape else np.array([])

        if drawn is None:
            drawn = self.drawable_masks()
        keep = self.drawing_layer(drawn)
        self.clear_drawings()
        return keep

    def drawing_layer(self, drawn: list[tuple[str, np.ndarray]]) -> np.ndarray:
        """Keep-mask of ``drawn`` composed with the current draw layer.

        Exclusive shapes are OR-ed with the exclusions already in the current
        ``mask_draw`` layer, erase shapes are subtracted from that union, and
        inclusive shapes, if any, restrict the result to their union. The order
        of ``drawn`` does not matter. Nothing is rasterised or removed here.
        """
        # Same rule as rasterize.rasterize, on the already filled polygons.
        exclusive = np.zeros(self.shape, dtype=bool)
        inclusive = np.zeros(self.shape, dtype=bool)
        erase = np.zeros(self.shape, dtype=bool)
        has_inclusive = False
        for mode, filled in drawn:
            if mode == "inclusive":
                has_inclusive = True
                inclusive |= filled
            elif mode == "erase":
                erase |= filled
            else:
                exclusive |= filled
        previous = (
            self.mask_kernel.current_layer("mask_draw") if self.mask_kernel else None
        )
        if previous is not None:
            exclusive |= ~previous
        exclusive &= ~erase
        keep_inclusive = inclusive if has_inclusive else np.ones(self.shape, bool)
        return np.logical_and(~exclusive, keep_inclusive)

    def drawing_groups(self, drawn: list[tuple[str, np.ndarray]]) -> np.ndarray | None:
        """Group labels of the inclusive shapes in ``drawn`` (None if there are none)."""
        inclusive = [filled for mode, filled in drawn if mode == "inclusive"]
        return label_inclusive_groups(inclusive) if inclusive else None

    def commit_drawing(self, drawn: list[tuple[str, np.ndarray]]) -> np.ndarray:
        """Apply ``drawn`` as the draw layer in one history state; ROIs stay.

        Raises:
            EmptyMaskError: it would exclude every pixel; nothing changed.
        """
        self.preview_layer("mask_draw", arr=~self.drawing_layer(drawn))
        return self.apply_layer("mask_draw", group_labels=self.drawing_groups(drawn))

    def group_labels(self) -> np.ndarray | None:
        """Copy of the stored group labels: int32 of detector shape, 0 = no group.

        Raw labels, not combined with the mask (a group the mask removes keeps
        its label). None when no group has been applied.
        """
        labels = self.mask_kernel.current_group_labels() if self.mask_kernel else None
        return None if labels is None else labels.copy()

    def has_group_labels(self) -> bool:
        """Whether ``group_labels()`` would return labels, without copying them."""
        return (
            self.mask_kernel is not None
            and self.mask_kernel.current_group_labels() is not None
        )

    def clear_drawings(self) -> None:
        """Remove the pending drawing ROIs."""
        if self.hdl is not None:
            self.hdl.remove_rois(filter_str="roi_")

    def add_drawing(
        self,
        sl_type: Literal[
            "Rectangle", "Circle", "Ellipse", "Polygon", "Line"
        ] = "Polygon",
        sl_mode: Literal["exclusive", "inclusive", "erase"] = "exclusive",
        num_edges: int | None = None,
        radius: float = 60,
        color: str = "r",
        width: int = 3,
        second_point: tuple[float, float] | None = None,
        label: str | None = None,
        movable: bool = True,
    ) -> pg.ROI | None:
        """Add a drawing ROI to the view.

        Args:
            sl_type: Shape type - Rectangle, Circle, Ellipse, Polygon, or Line
            sl_mode: "exclusive" masks pixels, "inclusive" keeps only its region,
                "erase" removes its region from the drawn exclusions
            num_edges: Number of edges for Polygon (random 6-10 if None)
            radius: Default radius for Polygon; default length for Line
            color: Pen color
            width: Pen width; also the width in pixels of a Line strip
            second_point: Circle edge point or Line end point, in the pixel-index
                frame of the beam centre (the Line default is horizontal)
            label: ROI label (auto-generated if None)
            movable: Whether ROI can be moved

        Returns:
            Created ROI object, or None if creation failed
        """
        if self.hdl is None or self.shape is None:
            return None

        if label is not None and label in self.hdl.roi_items:
            self.hdl.remove_item(label)

        bcx, bcy = self.display_center()
        if bcx is None or bcy is None or bcx < 0 or bcy < 0:
            cx, cy = float(self.shape[1] // 2), float(self.shape[0] // 2)
        elif bcx > self.shape[1] or bcy > self.shape[0]:
            logger.warning("Beam center out of range, using image center")
            cx, cy = float(self.shape[1] // 2), float(self.shape[0] // 2)
        else:
            cx, cy = float(bcx), float(bcy)

        # Pixel-index frame -> the frame ROIs are drawn in, through the image item.
        item = self.hdl.imageItem
        ox, oy = pixel_centre(item, cx, cy)

        if sl_mode in ("inclusive", "erase"):
            pen = pg.mkPen(color=color, width=width, style=QtCore.Qt.DotLine)
        else:
            pen = pg.mkPen(color=color, width=width)

        handle_pen = pg.mkPen(color=color, width=width)

        kwargs = {
            "pen": pen,
            "removable": True,
            "hoverPen": pen,
            "handlePen": handle_pen,
            "movable": movable,
        }

        new_roi: pg.ROI | None = None

        if sl_type == "Ellipse":
            new_roi = pg.EllipseROI((ox, oy), [60, 80], **kwargs)
            # Midpoint handles (4)
            new_roi.addScaleHandle([0.5, 0], [0.5, 1])
            new_roi.addScaleHandle([0.5, 1], [0.5, 0])
            new_roi.addScaleHandle([0, 0.5], [1, 0.5])
            new_roi.addScaleHandle([1, 0.5], [0, 0.5])
            # Corner handles (4) - positions adjusted for ellipse geometry
            new_roi.addScaleHandle([0.1464, 0.1464], [1, 1])
            new_roi.addScaleHandle([0.1464, 0.8536], [1, 0])
            new_roi.addScaleHandle([0.8536, 0.1464], [0, 1])
            new_roi.addScaleHandle([0.8536, 0.8536], [0, 0])

        elif sl_type == "Circle":
            radius = 10.0
            if second_point is not None:
                sx, sy = pixel_centre(item, second_point[0], second_point[1])
                radius = float(np.hypot(sx - ox, sy - oy))
            new_roi = pg.CircleROI(
                pos=[ox - radius, oy - radius], radius=radius, **kwargs
            )
            # Add 2 opposite-side handles for uniform scaling
            new_roi.addScaleHandle([0.5, 0], [0.5, 0.5])
            new_roi.addScaleHandle([0.5, 1], [0.5, 0.5])

        elif sl_type == "Polygon":
            if num_edges is None:
                num_edges = np.random.randint(6, 11)
            offset = np.random.randint(0, 360)
            theta = np.linspace(0, np.pi * 2, num_edges + 1) + np.deg2rad(offset)
            x = radius * np.cos(theta) + ox
            y = radius * np.sin(theta) + oy
            pts = np.vstack([x, y]).T
            new_roi = pg.PolyLineROI(pts, closed=True, **kwargs)

        elif sl_type == "Rectangle":
            new_roi = pg.RectROI((ox, oy), [200, 150], **kwargs)
            # Corner handles (4)
            new_roi.addScaleHandle([0, 0], [1, 1])  # bottom-left
            new_roi.addScaleHandle([0, 1], [1, 0])  # top-left
            new_roi.addScaleHandle([1, 0], [0, 1])  # bottom-right
            new_roi.addScaleHandle([1, 1], [0, 0])  # top-right
            # Midpoint handles (4)
            new_roi.addScaleHandle([0, 0.5], [1, 0.5])  # left-mid
            new_roi.addScaleHandle([1, 0.5], [0, 0.5])  # right-mid
            new_roi.addScaleHandle([0.5, 0], [0.5, 1])  # bottom-mid
            new_roi.addScaleHandle([0.5, 1], [0.5, 0])  # top-mid

        elif sl_type == "Line":
            if second_point is None:
                # A movable default: horizontal, towards the side with room.
                length = float(max(1, min(radius, min(self.shape) // 2)))
                reach = cx + length
                second_point = (
                    reach if reach <= self.shape[1] - 1 else cx - length,
                    cy,
                )
            end = pixel_centre(item, second_point[0], second_point[1])
            new_roi = LineROI((ox, oy), end, float(width), **kwargs)

        else:
            raise TypeError(f"ROI type not implemented: {sl_type}")

        if new_roi is not None:
            new_roi.sl_mode = sl_mode
            roi_key = self.hdl.add_item(new_roi, label)
            new_roi.sigRemoveRequested.connect(lambda: self.remove_roi(roi_key))

        return new_roi

    def remove_roi(self, roi_key: str) -> None:
        """Remove an ROI by key.

        Args:
            roi_key: Label of the ROI to remove
        """
        if self.hdl is not None:
            self.hdl.remove_item(roi_key)

    def compute_partition(
        self,
        mode: str | None = _UNSET,
        dq_num: int | None = _UNSET,
        sq_num: int | None = _UNSET,
        dp_num: int | None = _UNSET,
        sp_num: int | None = _UNSET,
        style: str | None = _UNSET,
        phi_offset: float | None = _UNSET,
        symmetry_fold: int | None = _UNSET,
        *,
        options: PartitionOptions | None = None,
    ) -> dict | None:
        """Compute Q-space partition for XPCS analysis.

        Pass either ``options`` or the legacy arguments; for a legacy argument,
        omitted and ``None`` both mean the ``PartitionOptions`` default.

        Args:
            mode: "q-phi", "x-y", "ellipse" or "A-B" for any two Q-map keys
            dq_num: Number of dynamic bins on axis 0
            sq_num: Number of static bins on axis 0, a multiple of ``dq_num``
            dp_num: Number of dynamic bins on axis 1
            sp_num: Number of static bins on axis 1, a multiple of ``dp_num``
            style: Axis 0 binning, "linear" or "logarithmic"
            phi_offset: Offset in degrees of an angular axis
            symmetry_fold: Symmetry fold of an angular axis
            options: All of the above as one object

        Returns:
            Partition dictionary or None if data or applied geometry is missing.
            Its "mask" is the applied mask without the pixels left unbinned.

        Raises:
            TypeError: ``options`` together with a legacy argument.
            PartitionValidationError: invalid options, no pixel left to bin, or
                no ellipse to fit (under 3 pixels, all on one line, image too large).
                Per group also: no groups, a group with no pixel left to bin, or
                too many bins over all groups for the 32-bit labels.
        """
        legacy: dict[str, Any] = {
            "mode": mode,
            "dq_num": dq_num,
            "sq_num": sq_num,
            "dp_num": dp_num,
            "sp_num": sp_num,
            "style": style,
            "phi_offset": phi_offset,
            "symmetry_fold": symmetry_fold,
        }
        if options is not None and any(
            v is not _UNSET and v is not None for v in legacy.values()
        ):
            raise TypeError("pass either options or the legacy arguments, not both")

        self.invalidate_partition()
        if (
            self._geometry_pending
            or self.detector_image is None
            or self.qmap is None
            or self.mask is None
        ):
            return None

        legacy_call = options is None
        if options is None:
            options = PartitionOptions.from_legacy(
                **{k: None if v is _UNSET else v for k, v in legacy.items()}
            )
        options.validate(self.qmap.keys())

        # validate() does not convert: compute and record these, never the raw fields
        used: dict[str, Any] = {
            n: as_integer(n, getattr(options, n))
            for n in ("dq_num", "sq_num", "dp_num", "sp_num", "symmetry_fold")
        }
        used["phi_offset"] = float(options.phi_offset)
        dq, sq, dp, sp, fold, offset = used.values()
        if legacy_call:
            # recorded as passed; only a non-number gives way to the number used
            defaults = PartitionOptions().to_json_dict()
            record = {}
            for k, v in legacy.items():
                if v is _UNSET:
                    v = defaults[k]
                elif v is not None and not isinstance(
                    v, (int, float, np.integer, np.floating, np.bool_)
                ):
                    v = used.get(k, v)
                record[k] = _plain_option(v)
        else:
            record = options.to_json_dict()
        name0, name1 = options.axes
        logger.info(f"Computing partition on axes {name0}, {name1}")

        if options.per_group:
            labels = self.group_labels()
            if labels is None:
                raise PartitionValidationError("no groups defined")
            raw = labels
            # before any masking, so a group the mask empties is still known
            group_ids = np.unique(raw[raw > 0]).tolist()
            if not group_ids:
                raise PartitionValidationError("no groups defined")
            if len(group_ids) * sq * sp >= 2**32:
                raise PartitionValidationError(
                    f"{len(group_ids)} groups x {sq} x {sp} static bins "
                    "do not fit the 32-bit labels"
                )

            def require_every_group(region: np.ndarray, where: str) -> None:
                empty = np.setdiff1d(group_ids, raw[region])
                if empty.size:
                    raise PartitionValidationError(
                        f"group {empty[0]} has no pixel in the {where}"
                    )

        # The effective mask; the editor's applied mask stays as it is
        names = ("x", "y") if options.is_ellipse else options.axes
        values = [ensure_numpy(self.qmap[name]) for name in names]
        applied = ensure_numpy(self.mask) > 0
        finite = applied & np.isfinite(values[0]) & np.isfinite(values[1])
        base = finite
        if options.per_group:
            base = finite & (raw > 0)
            require_every_group(base, "mask with finite axis values")
        if options.is_ellipse:
            # eq and ephi are derived from x and y by the fit, not Q-map keys
            if options.per_group:
                # every pixel of a group holds the coordinates of that group's fit
                x, y = values
                values = [np.zeros(x.shape), np.zeros(x.shape)]
                fits = []
                for group_id in group_ids:
                    member = raw == group_id
                    try:
                        fit = fit_ellipse(base & member)
                    except PartitionValidationError as error:
                        raise PartitionValidationError(
                            f"group {group_id}: {error}"
                        ) from error
                    values[0][member], values[1][member] = ellipse_coordinates(
                        fit, x[member], y[member]
                    )
                    fits.append(dataclasses.asdict(fit))
                record["ellipse"] = fits
            elif base.any():  # if not, the check below says what was excluded
                fit = fit_ellipse(base)
                values = list(ellipse_coordinates(fit, *values))
                record["ellipse"] = dataclasses.asdict(fit)
            units = ["1", "deg"]
        else:
            units = [(self.qmap_unit or {}).get(name, "") for name in options.axes]
        effective = base
        if options.style == "logarithmic":
            effective = base & (values[0] > 0)
        excluded = {
            "nonfinite": int(np.count_nonzero(applied & ~finite)),
            "outside_groups": int(np.count_nonzero(finite & ~base)),
            "nonpositive": int(np.count_nonzero(base & ~effective)),
        }
        if options.per_group:
            require_every_group(effective, "effective mask")
            record["group_count"] = len(group_ids)
        elif not effective.any():
            raise PartitionValidationError(
                f"no pixel left to partition (excluded: {excluded})"
            )

        def axis_pack(axis: int, num_pts: int, subdivisions: int) -> dict:
            name = options.axes[axis]
            angular: dict[str, Any] = (
                {"phi_offset": offset, "symmetry_fold": fold}
                if name in ANGULAR_AXES
                else {}
            )
            binning: dict[str, Any] = {
                "style": options.style if axis == 0 else "linear",
                "subdivisions": subdivisions,
                **angular,
            }
            if options.per_group:
                return generate_group_partitions(
                    name, effective, raw, group_ids, values[axis], num_pts, **binning
                )
            return generate_partition(name, effective, values[axis], num_pts, **binning)

        # Same fine grid for both, so static bins nest in dynamic bins
        dynamic_map = combine_partitions(
            axis_pack(0, dq, sq // dq), axis_pack(1, dp, sp // dp), prefix="dynamic"
        )
        static_map = combine_partitions(
            axis_pack(0, sq, 1), axis_pack(1, sp, 1), prefix="static"
        )

        # Check consistency
        d_map = ensure_numpy(dynamic_map["dynamic_roi_map"])
        s_map = ensure_numpy(static_map["static_roi_map"])
        validate_partition_maps(effective, d_map, s_map)

        center = self.display_center()

        # Warn when using default physical constants
        _defaults = {"pix_dim": 0.075, "energy": 10.0, "det_dist": 5000.0}
        for _key, _default in _defaults.items():
            if _key not in self.metadata or self.metadata[_key] is None:
                logger.warning(
                    f"Using default {_key}={_default} — no value found in metadata"
                )

        partition = {
            "beam_center_x": center[0],
            "beam_center_y": center[1],
            "pixel_size": self.metadata.get("pix_dim", 0.075),
            "mask": effective,
            "blemish": self.mask_kernel.blemish if self.mask_kernel else self.mask,
            "energy": self.metadata.get("energy", 10.0),
            "detector_distance": self.metadata.get("det_dist", 5000.0),
            "map_names": [name0, name1],
            "map_units": units,
            "source_file": self.metadata.get("source_file", ""),
        }
        partition.update(dynamic_map)
        partition.update(static_map)

        # Built before the install: nothing may raise once a partition is in place.
        record["excluded_pixels"] = excluded
        self._partition_options = record
        self._install_partition(partition)
        return partition

    def update_parameters(
        self, new_metadata: dict[str, Any], *, source: GeometrySource = "user"
    ) -> None:
        """Update geometry parameters and recompute Q-map.

        Args:
            new_metadata: Dictionary with updated geometry values
            source: Provenance recorded for each geometry key that changed
                or was still assumed
        """
        old = self.metadata
        requested = frozenset(new_metadata)
        # One decision per key, for the refusal, the invalidation and the
        # provenance below. Resending the committed value (a file's own odd
        # value, the very same object) is not a request; it keeps the committed
        # object. Only the values identified as new become plain scalars.
        changed = {
            k
            for k, v in new_metadata.items()
            if k not in old or not _unchanged(v, old[k])
        }
        new_metadata = {k: _plain(new_metadata[k]) for k in changed}
        metadata = old | new_metadata
        # A refusal raises here, before anything (partition, provenance,
        # pending flag, Q-map) has changed.
        validate_geometry_values(new_metadata)
        qmap, units = self._stage_geometry(metadata)
        if changed:
            self.invalidate_partition()
        self._commit_geometry(metadata, qmap, units)
        for key in GEOMETRY_KEYS:
            if key in requested and (
                key in changed or self._geometry_source.get(key) == "assumed"
            ):
                self._geometry_source[key] = source
        self.set_geometry_pending(False)

    def geometry_source(self) -> dict[str, GeometrySource]:
        """Return where each geometry value came from (a copy)."""
        return dict(self._geometry_source)

    def assumed_geometry(self) -> frozenset[str]:
        """Return the geometry keys still holding an assumed default."""
        return frozenset(k for k, s in self._geometry_source.items() if s == "assumed")

    def confirm_geometry(self, values: Mapping[str, float]) -> None:
        """Accept ``values`` as the user's own, even when equal to the default."""
        self.update_parameters(dict(values), source="user")

    def get_center(
        self, mode: Literal["xy", "vh"] = "xy"
    ) -> tuple[float | None, float | None]:
        """Get beam center coordinates.

        Args:
            mode: "xy" for (x, y) = (column, row), "vh" for (vertical, horizontal)

        Returns:
            Beam center coordinates
        """
        if not self.metadata:
            return (None, None)

        bcx = self.metadata.get("bcx")
        bcy = self.metadata.get("bcy")

        if bcx is None or bcy is None:
            return (None, None)

        if mode == "vh":
            return (bcy, bcx)
        return (bcx, bcy)

    def _swing_shift(self) -> tuple[float, float]:
        """``D * tan(swing) / pixel`` per axis: display minus metadata centre."""
        if self.metadata.get("stype") == "Reflection":
            return (0.0, 0.0)  # the reflection Q-map has no swing
        swing_h = float(self.metadata.get("swing_angle_horizontal") or 0.0)
        swing_v = float(self.metadata.get("swing_angle_vertical") or 0.0)
        if swing_h == 0.0 and swing_v == 0.0:
            return (0.0, 0.0)
        scale = (self.metadata.get("det_dist") or 5000.0) / (
            self.metadata.get("pix_dim") or 0.075
        )
        return (
            scale * float(np.tan(np.deg2rad(swing_h))),
            scale * float(np.tan(np.deg2rad(swing_v))),
        )

    def display_center(self) -> tuple[float | None, float | None]:
        """Beam position on the detector, as pySimpleMask saves it.

        The metadata centre is the direct-beam pixel of an unswung detector; a
        swung detector sees it shifted by ``D * tan(swing) / pixel`` along
        each axis. With zero swing the centre is returned untouched.
        """
        bcx, bcy = self.get_center()
        if bcx is None or bcy is None:
            return (bcx, bcy)
        shift_x, shift_y = self._swing_shift()
        if shift_x == 0.0 and shift_y == 0.0:
            return (bcx, bcy)
        return (bcx + shift_x, bcy + shift_y)

    def display_to_metadata(self, x: float, y: float) -> tuple[float, float]:
        """Invert ``display_center``: detector position to stored centre."""
        shift_x, shift_y = self._swing_shift()
        return (x - shift_x, y - shift_y)

    def _require_current_qmap(self) -> None:
        if self._geometry_pending or self.qmap is None:
            raise ValueError("Generate Q-map to apply geometry changes first.")

    def _require_known_swing(self) -> None:
        """Refuse a swing correction built on an assumed distance or pixel size."""
        if self._swing_shift() == (0.0, 0.0):
            return
        if assumed := self.assumed_geometry() & {"det_dist", "pix_dim"}:
            raise ValueError(
                f"Confirm {', '.join(sorted(assumed))} first: the swing "
                "correction depends on it."
            )

    def set_display_center(
        self, x: float, y: float, *, source: Literal["user", "fit"] = "user"
    ) -> None:
        """Put the beam centre at detector position ``(x, y)``.

        Args:
            x: Column, on the image as displayed.
            y: Row, on the image as displayed.
            source: Provenance recorded for ``bcx``/``bcy``.

        Raises:
            ValueError: For a non-finite position or another source, while
                geometry is pending or there is no Q-map, or with a swung
                detector whose distance or pixel size is assumed.
        """
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError("The beam centre must be finite.")
        if source not in ("user", "fit"):
            raise ValueError(f"A centre source is 'user' or 'fit', not {source!r}.")
        self._require_current_qmap()
        self._require_known_swing()
        bcx, bcy = self.display_to_metadata(float(x), float(y))
        self.update_parameters({"bcx": bcx, "bcy": bcy}, source=source)

    def swap_center(self) -> None:
        """Exchange the stored ``bcx`` and ``bcy``.

        Raises:
            ValueError: While geometry is pending or there is no Q-map, or
                while either value is assumed.
        """
        self._require_current_qmap()
        assumed = self.assumed_geometry() & {"bcx", "bcy"}
        if assumed:
            raise ValueError(f"Cannot swap an assumed {', '.join(sorted(assumed))}.")
        self.update_parameters(
            {"bcx": self.metadata["bcy"], "bcy": self.metadata["bcx"]},
            source="user",
        )

    def apply_beamstop(self, diameter_px: float) -> np.ndarray:
        """Exclude a disc around the current beam centre.

        A second apply replaces the first; moving the centre leaves it in place.

        Returns:
            Copy of the combined mask.

        Raises:
            ValueError: For a diameter that is not finite and positive, without
                data or a centre, while geometry is pending, with an assumed
                centre, or swung with an assumed distance or pixel size.
            EmptyMaskError: The disc would exclude every pixel; nothing changed.
        """
        if not (np.isfinite(diameter_px) and diameter_px > 0):
            raise ValueError("beamstop diameter must be finite and positive")
        x, y = self.display_center()
        if x is None or y is None or self.mask_kernel is None:
            raise ValueError("No beam centre: load data first.")
        self._require_current_qmap()
        if assumed := self.assumed_geometry() & {"bcx", "bcy"}:
            raise ValueError(
                f"Set the beam centre first: {', '.join(sorted(assumed))} assumed."
            )
        self._require_known_swing()
        disc = beamstop_disc(self.mask_kernel.shape, (x, y), diameter_px)
        self.mask_kernel.evaluate("mask_beamstop", arr=disc)
        return self.apply_layer("mask_beamstop")

    def ring_fit_center(
        self, intensity_threshold: float | None = None
    ) -> tuple[float, float, dict]:
        """Fit the beam position to the diffraction ring, committing nothing.

        Args:
            intensity_threshold: Threshold for detecting ring pixels.
                If None, uses mean + 2*std of the (masked) image.

        Returns:
            Tuple of (x, y, diagnostics_dict), ``(x, y)`` on the image.

        Raises:
            RuntimeError: If no detector image is loaded, or the JAX
                backend is unavailable.
            ValueError: For reflection data, if the Q-map is not current, or
                if insufficient ring pixels are detected.
        """
        if self.metadata.get("stype") == "Reflection":
            raise ValueError("beam-centre fitting assumes a transmission ring pattern")
        if self.detector_image is None:
            raise RuntimeError("No detector image loaded.")
        self._require_current_qmap()

        shown_x, shown_y = self.display_center()
        initial_center = None
        if shown_x is not None and shown_y is not None:
            initial_center = (shown_x, shown_y)

        return compute_center_from_ring(
            self.detector_image,
            mask=self.mask,
            intensity_threshold=intensity_threshold,
            initial_center=initial_center,
        )

    def find_beam_center(
        self, intensity_threshold: float | None = None
    ) -> tuple[float, float, dict]:
        """Auto-detect the beam centre from the ring pattern and commit it.

        Args:
            intensity_threshold: As for ``ring_fit_center``.

        Returns:
            Tuple of (bcx, bcy, diagnostics_dict). The centre is the stored
            one, of the unswung detector, as the geometry fields show it.

        Raises:
            RuntimeError: As ``ring_fit_center``.
            ValueError: As ``ring_fit_center`` and ``set_display_center``.
        """
        x, y, diagnostics = self.ring_fit_center(intensity_threshold)
        self.set_display_center(x, y, source="fit")
        # The stored centre, as set_display_center has just converted it.
        return (*self.display_to_metadata(x, y), diagnostics)
