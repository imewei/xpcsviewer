"""``xpcsviewer build-qmap``: headless raw file -> standalone Q-map partition file."""

from __future__ import annotations

import argparse
import sys
from typing import Any, cast

from xpcsviewer.constants import beamlines


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def add_build_qmap_parser(
    subparsers: argparse._SubParsersAction,
) -> argparse.ArgumentParser:
    """Register ``build-qmap`` on ``subparsers`` and return its parser."""
    p = subparsers.add_parser(
        "build-qmap", help="Build a Q-map partition file from a raw detector file"
    )
    p.add_argument("raw", help="raw detector file (HDF5 image or frame stack)")
    p.add_argument("-o", "--output", required=True, help="partition file to write")
    p.add_argument("--beamline", choices=tuple(beamlines.READERS), default="APS_8IDI")
    p.add_argument("--begin-idx", type=int, default=0, help="first frame to average")
    p.add_argument(
        "--num-frames",
        type=_positive_int,
        default=None,
        help="frames to average (default: all from --begin-idx)",
    )
    p.add_argument(
        "--mask",
        help="mask file, HDF5 or single-page TIFF (1 = valid); refused if it has "
        "non-finite values or would exclude every pixel",
    )
    p.add_argument(
        "--mask-key", default="mask", help="HDF5 mask dataset key (ignored for TIFF)"
    )
    p.add_argument("--bcx", type=float, help="beam center x (column), pixels")
    p.add_argument("--bcy", type=float, help="beam center y (row), pixels")
    p.add_argument("--det-dist-mm", type=float, help="detector distance, mm")
    p.add_argument("--pix-dim-mm", type=float, help="pixel size, mm")
    p.add_argument("--energy-kev", type=float, help="X-ray energy, keV")
    p.add_argument(
        "--mode",
        choices=("q-phi", "x-y", "ellipse", "general"),  # partition_options.MODES
        default="q-phi",
        help="partition axes (default: q-phi)",
    )
    p.add_argument("--axes", metavar="A,B", help="two Q-map keys, --mode general only")
    p.add_argument(
        "--style",
        choices=("linear", "logarithmic"),
        default="linear",
        help="binning of the first axis",
    )
    p.add_argument(
        "--phi-offset",
        type=float,
        default=0.0,
        metavar="DEG",
        help="offset of the angular axis, degrees",
    )
    p.add_argument(
        "--symmetry-fold",
        type=int,
        default=1,
        metavar="N",
        help="symmetry fold of the angular axis",
    )
    p.add_argument("--dq-num", type=int, default=10, help="dynamic bins, first axis")
    p.add_argument("--sq-num", type=int, default=100, help="static bins, first axis")
    p.add_argument("--dp-num", type=int, default=36, help="dynamic bins, second axis")
    p.add_argument("--sp-num", type=int, default=360, help="static bins, second axis")
    p.add_argument(
        "--overwrite", action="store_true", help="replace an existing output file"
    )
    return p


def _fail(message: str, status: int = 1) -> int:
    # One line: a name or an HDF5 error may hold line breaks.
    text = message.replace("\r", "\\r").replace("\n", "\\n")
    print(f"build-qmap: {text}", file=sys.stderr)
    return status


def run_build_qmap(args: argparse.Namespace) -> int:
    """Run ``build-qmap``.

    Returns 0 on success, 1 on any load, validation or write failure, and 2 on
    a bad ``--mode``/``--axes`` combination.
    """
    names: list[str] = []
    if args.mode == "general":
        names = [name.strip() for name in (args.axes or "").split(",")]
        if len(names) != 2 or not all(names):
            return _fail("--mode general needs --axes A,B (two axis names)", 2)
        if {"eq", "ephi"} & set(names):
            return _fail("--axes may not name eq or ephi; use --mode ellipse", 2)
    elif args.axes is not None:
        return _fail("--axes is only valid with --mode general", 2)
    clean: tuple[type[BaseException], ...] = (OSError,)  # messages that stand alone
    try:
        # Imported here so that ``--help`` and the other commands need no Qt.
        from xpcsviewer.simplemask.partition_file import PartitionUnavailableError
        from xpcsviewer.simplemask.partition_options import (
            MODES,
            PartitionOptions,
            excluded_notes,
        )
        from xpcsviewer.simplemask.raw_file_worker import load_raw_average
        from xpcsviewer.simplemask.reader.exceptions import RawDataReadError
        from xpcsviewer.simplemask.simplemask_kernel import SimpleMaskKernel
        from xpcsviewer.simplemask.utils import PartitionValidationError
        from xpcsviewer.utils.export_guard import ExportCollisionError

        clean = (
            OSError,
            ExportCollisionError,
            PartitionUnavailableError,
            PartitionValidationError,
            RawDataReadError,
        )
        load = load_raw_average(
            args.raw,
            args.beamline,
            begin_idx=args.begin_idx,
            num_frames=args.num_frames or 0,
        )
        if args.overwrite and not load["inputs_complete"]:
            return _fail(
                f"{args.raw}: its source files cannot all be determined (virtual "
                "datasets or unresolved links); write to a new file instead of "
                "using --overwrite"
            )
        metadata: dict[str, Any] = {
            **load["metadata"],
            "geometry_is_placeholder": load["metadata_is_placeholder"],
            "source_file": load["source_path"],
        }
        if load["frame_range"] is not None:
            begin, end = load["frame_range"]
            metadata["source_frames"] = {
                "begin": begin,
                "end": end,
                "total": load["frame_count"],
            }
        if load["frame_note"]:
            metadata["source_frame_note"] = load["frame_note"]

        kernel = SimpleMaskKernel()
        kernel.read_data(load["scattering"], metadata, qmap_result=load["qmap_result"])
        given = {
            key: value
            for key, value in (
                ("bcx", args.bcx),
                ("bcy", args.bcy),
                ("det_dist", args.det_dist_mm),
                ("pix_dim", args.pix_dim_mm),
                ("energy", args.energy_kev),
            )
            if value is not None
        }
        if given:
            try:
                kernel.confirm_geometry(given)
            except ValueError as exc:
                return _fail(f"{args.raw}: invalid geometry: {exc}")
        assumed = kernel.assumed_geometry()
        if assumed:
            return _fail(
                f"{args.raw}: assumed geometry: {', '.join(sorted(assumed))}; pass "
                "--bcx/--bcy/--det-dist-mm/--pix-dim-mm/--energy-kev"
            )
        if args.mask and not kernel.load_mask(args.mask, key=args.mask_key):
            return _fail(
                f"could not load a mask from {args.mask}: "
                f"{kernel.last_load_error or 'unknown error, see the log'}"
            )
        if args.overwrite and not kernel.mask_inputs_complete:
            return _fail(
                f"{args.mask}: its source files cannot all be determined (virtual "
                "datasets or unresolved links); write to a new file instead of "
                "using --overwrite"
            )
        try:
            first, second = MODES[args.mode] or names
            kernel.compute_partition(
                options=PartitionOptions(
                    axes=(first, second),
                    dq_num=args.dq_num,
                    sq_num=args.sq_num,
                    dp_num=args.dp_num,
                    sp_num=args.sp_num,
                    style=args.style,
                    phi_offset=args.phi_offset,
                    symmetry_fold=args.symmetry_fold,
                )
            )
        except ValueError as exc:  # PartitionValidationError, or a bad bin count
            return _fail(f"{args.raw}: {exc}")
        try:
            kernel.save_partition(
                args.output,
                input_paths=[*load["input_paths"], *([args.mask] if args.mask else [])],
                replace=args.overwrite,
                input_identities=load["input_ids"],  # a renamed input stays one
            )
        except PartitionValidationError as exc:
            return _fail(f"{args.output}: {exc}")
        record = cast(dict, kernel.partition_options)
        notes = excluded_notes(record["excluded_pixels"], first)
        if notes:
            print(f"build-qmap: {'. '.join(notes)}", file=sys.stderr)
    except Exception as exc:
        # An unexpected error may have an empty or key-only message: name its type.
        return _fail(
            str(exc) if isinstance(exc, clean) else f"{type(exc).__name__}: {exc}"
        )
    return 0
