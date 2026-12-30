"""``xpcsviewer combine-qmap`` and ``qmap-report``: headless Q-map file tools.

This module is imported by the argument parser, which must stay free of Qt and
matplotlib: every SimpleMask import happens inside a command function or one of
the call-through functions below (which tests replace with ``monkeypatch``).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from xpcsviewer.cli.build_qmap import positive_int
from xpcsviewer.constants import beamlines

if TYPE_CHECKING:  # annotations only: the parser must stay free of Qt and matplotlib
    from xpcsviewer.simplemask.partition_file import PartitionInputs
    from xpcsviewer.simplemask.raw_file_worker import RawLoad


def load_raw_average(
    path: str,
    beamline: str,
    *,
    begin_idx: int = 0,
    num_frames: int = -1,
    check_cancelled: Callable[[], None] | None = None,
    label: str | None = None,
) -> RawLoad:
    """Call-through to ``raw_file_worker.load_raw_average`` (imported on first use)."""
    from xpcsviewer.simplemask.raw_file_worker import load_raw_average as real

    return real(
        path,
        beamline,
        begin_idx=begin_idx,
        num_frames=num_frames,
        check_cancelled=check_cancelled,
        label=label,
    )


def read_partition_with_inputs(
    path: str | os.PathLike[str], *, length_unit: Literal["m", "mm"] | None = None
) -> PartitionInputs:
    """Call-through to ``partition_file.read_partition_with_inputs``."""
    from xpcsviewer.simplemask.partition_file import read_partition_with_inputs as real

    return real(path, length_unit=length_unit)


# shortcut: the report renderer has 13 parameters; its call-through stays variadic
# (typed only by its result) rather than copying that signature, until it changes.
def render_partition_report(*args: Any, **kwargs: Any) -> Path:
    """Call-through to ``partition_report.render_partition_report``."""
    from xpcsviewer.simplemask.partition_report import render_partition_report as real

    return real(*args, **kwargs)


def add_combine_qmap_parser(
    subparsers: argparse._SubParsersAction,
) -> argparse.ArgumentParser:
    """Register ``combine-qmap`` on ``subparsers`` and return its parser."""
    p = subparsers.add_parser(
        "combine-qmap",
        help="Combine Q-map partition files of disjoint pixels into one file",
    )
    p.add_argument(
        "inputs", nargs="+", metavar="IN", help="partition files (at least two)"
    )
    p.add_argument("-o", "--output", required=True, help="combined file to write")
    p.add_argument(
        "--overwrite", action="store_true", help="replace an existing output file"
    )
    p.add_argument(
        "--assume-length-unit",
        choices=("m", "mm"),
        default=None,
        help="length unit of input files that state none",
    )
    return p


def add_qmap_report_parser(
    subparsers: argparse._SubParsersAction,
) -> argparse.ArgumentParser:
    """Register ``qmap-report`` on ``subparsers`` and return its parser."""
    p = subparsers.add_parser(
        "qmap-report", help="Write a PDF or PNG report of a Q-map partition file"
    )
    p.add_argument("qmap", help="partition file to report")
    p.add_argument(
        "-o",
        "--output",
        help="report file, .pdf or .png (default: the Q-map name with .pdf)",
    )
    p.add_argument(
        "--dataset", metavar="RAW", help="raw detector file whose image is shown"
    )
    p.add_argument(
        "--beamline", choices=beamlines.SUPPORTED_BEAMLINES, default="APS_8IDI"
    )
    p.add_argument("--begin-idx", type=int, default=0, help="first frame to average")
    p.add_argument(
        "--num-frames",
        type=positive_int,
        default=0,
        help="frames to average (default: all from --begin-idx)",
    )
    p.add_argument(
        "--accept-unregistered-image",
        action="store_true",
        help="report an image whose geometry differs from the Q-map's",
    )
    p.add_argument(
        "--crop-half-size",
        type=positive_int,
        default=100,
        metavar="N",
        help="half width of the beam-centre crop, pixels",
    )
    p.add_argument(
        "--orientation", choices=("landscape", "portrait"), default="landscape"
    )
    p.add_argument(
        "--overwrite", action="store_true", help="replace an existing report"
    )
    p.add_argument(
        "--assume-length-unit",
        choices=("m", "mm"),
        default=None,
        help="length unit of a Q-map that states none",
    )
    return p


def _fail(command: str, message: str, status: int = 1) -> int:
    # One line: a name or an HDF5 error may hold line breaks.
    text = message.replace("\r", "\\r").replace("\n", "\\n")
    print(f"{command}: {text}", file=sys.stderr)
    return status


def _message(exc: Exception) -> str:
    """``exc`` for the user: errors with a stand-alone message as they are, the
    rest with their type (an empty or key-only message says nothing)."""
    from xpcsviewer.simplemask.partition_file import PartitionUnavailableError
    from xpcsviewer.simplemask.reader.exceptions import RawDataReadError
    from xpcsviewer.simplemask.utils import PartitionValidationError
    from xpcsviewer.utils.export_guard import ExportCollisionError

    clean = (
        OSError,
        ExportCollisionError,
        PartitionUnavailableError,
        PartitionValidationError,
        RawDataReadError,
    )
    return str(exc) if isinstance(exc, clean) else f"{type(exc).__name__}: {exc}"


def _incomplete(name: str) -> str:
    return (
        f"{name}: its source files cannot all be determined (virtual datasets or "
        "unresolved links); write to a new file instead of using --overwrite"
    )


def run_combine_qmap(args: argparse.Namespace) -> int:
    """Run ``combine-qmap``: 0 on success, 1 on any failure, 2 on fewer than two inputs."""
    inputs: Sequence[str] = args.inputs
    if len(inputs) < 2:  # before any read
        return _fail("combine-qmap", "needs at least two inputs", 2)
    try:
        from xpcsviewer.simplemask.partition_combine import combine_partition_files

        combined = combine_partition_files(
            inputs,
            args.output,
            replace=args.overwrite,
            length_unit=args.assume_length_unit,
        )
    except FileExistsError as exc:
        if not args.overwrite and os.path.lexists(args.output):
            return _fail(
                "combine-qmap", f"{args.output} exists; pass --overwrite to replace it"
            )
        return _fail("combine-qmap", _message(exc))
    except Exception as exc:
        return _fail("combine-qmap", _message(exc))
    note = combined.attrs.get("combine_note")
    if note:  # the only output of a successful run: what the combination left out
        print(f"combine-qmap: {note}", file=sys.stderr)
    return 0


def run_qmap_report(args: argparse.Namespace) -> int:
    """Run ``qmap-report``: 0 on success, 1 on any failure."""
    command = "qmap-report"
    if args.output is not None:  # an empty name must reach report_format
        out = args.output
    else:
        try:
            out = str(Path(args.qmap).with_suffix(".pdf"))
        except ValueError:  # "." or "": no file name to derive one from
            return _fail(command, f"{args.qmap!r}: no report name to derive; pass -o")
    try:
        from xpcsviewer.simplemask.partition_report import (
            check_image_registration,
            describe_frames,
            report_format,
        )
        from xpcsviewer.simplemask.utils import PartitionValidationError
        from xpcsviewer.utils.atomic_publish import (
            check_destination,
            destination_exists,
        )

        try:
            report_format(out)  # before anything is read
            check_destination(out)
        except ValueError as exc:
            return _fail(command, str(exc))
        if not args.overwrite and destination_exists(out):  # a dangling link counts
            return _fail(command, f"{out} exists; pass --overwrite to replace it")
        record, found, found_ids, complete = read_partition_with_inputs(
            args.qmap, length_unit=args.assume_length_unit
        )
        inputs, ids = list(found), list(found_ids)
        if args.overwrite and not complete:
            return _fail(command, _incomplete(args.qmap))
        scattering = image_registration = image_note = registration_note = None
        notes: list[str] = []
        if args.dataset is not None:
            load = load_raw_average(
                args.dataset,
                args.beamline,
                begin_idx=args.begin_idx,
                num_frames=args.num_frames,
            )
            notes = load.get("notes", [])
            inputs += load["input_paths"]
            ids += load["input_ids"]
            if args.overwrite and not load["inputs_complete"]:
                return _fail(command, _incomplete(args.dataset))
            hint = "pass --accept-unregistered-image to report it anyway"
            if load["metadata_is_placeholder"]:  # its geometry is made up
                if not args.accept_unregistered_image:
                    return _fail(
                        command,
                        f"{args.dataset}: placeholder metadata cannot register "
                        f"the image; {'. '.join([hint, *notes])}",
                    )
                image_registration, registration_note = (
                    "accepted-unregistered",
                    "placeholder metadata",
                )
            else:
                try:
                    check_image_registration(record, load["metadata"])
                    image_registration = "registered"
                except PartitionValidationError as exc:
                    if not args.accept_unregistered_image:
                        return _fail(command, f"{args.dataset}: {exc}; {hint}")
                    image_registration = "accepted-unregistered"
                    registration_note = str(exc)
            frames = describe_frames(
                load["frame_range"], load["frame_count"], load["frame_note"]
            )
            image_note = f"{args.dataset}, {frames}"
            scattering = load["scattering"]
        render_partition_report(
            record,
            out,
            scattering=scattering,
            image_registration=image_registration,
            registration_note=registration_note,
            image_note=image_note,
            crop_half_size=args.crop_half_size,
            orientation=args.orientation,
            replace=args.overwrite,
            title=os.path.basename(args.qmap),
            input_paths=list(dict.fromkeys(inputs)),
            input_identities=ids,
        )
    except Exception as exc:
        return _fail(command, _message(exc))
    if notes:
        print(f"{command}: {'. '.join(notes)}", file=sys.stderr)
    return 0
