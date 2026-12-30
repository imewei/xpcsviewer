"""``xpcsviewer build-qmap``: headless raw file -> standalone Q-map partition file."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, cast

from xpcsviewer.constants import beamlines


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def render_partition_report(*args: Any, **kwargs: Any) -> Any:
    """Call-through to ``partition_report.render_partition_report``.

    Imported on first use: the parser modules must stay free of Qt and matplotlib.
    """
    from xpcsviewer.simplemask.partition_report import render_partition_report as real

    return real(*args, **kwargs)


def describe_frames(*args: Any, **kwargs: Any) -> str:
    """Call-through to ``partition_report.describe_frames``."""
    from xpcsviewer.simplemask.partition_report import describe_frames as real

    return real(*args, **kwargs)


def add_build_qmap_parser(
    subparsers: argparse._SubParsersAction,
) -> argparse.ArgumentParser:
    """Register ``build-qmap`` on ``subparsers`` and return its parser."""
    p = subparsers.add_parser(
        "build-qmap", help="Build a Q-map partition file from a raw detector file"
    )
    p.add_argument("raw", help="raw detector file (HDF5, IMM, Rigaku or TIFF)")
    p.add_argument("-o", "--output", required=True, help="partition file to write")
    p.add_argument(
        "--beamline",
        choices=beamlines.SUPPORTED_BEAMLINES,
        default="APS_8IDI",
        help="instrument of the raw file; NativeFiles: TIFF with geometry from flags",
    )
    p.add_argument("--begin-idx", type=int, default=0, help="first frame to average")
    p.add_argument(
        "--num-frames",
        type=positive_int,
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
        "--report",
        metavar="FILE",
        help="also write a PDF or PNG report of the partition (.pdf or .png)",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing output file (and report)",
    )
    return p


def _fail(message: str, status: int = 1) -> int:
    # One line: a name or an HDF5 error may hold line breaks.
    text = message.replace("\r", "\\r").replace("\n", "\\n")
    print(f"build-qmap: {text}", file=sys.stderr)
    return status


def _reason(exc: Exception, clean: tuple[type[BaseException], ...]) -> str:
    # An unexpected error may have an empty or key-only message: name its type.
    return str(exc) if isinstance(exc, clean) else f"{type(exc).__name__}: {exc}"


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
        from xpcsviewer.utils.export_guard import ExportCollisionError, ExportGuard

        clean = (
            OSError,
            ExportCollisionError,
            PartitionUnavailableError,
            PartitionValidationError,
            RawDataReadError,
        )
        from xpcsviewer.utils.atomic_publish import (
            check_destination,
            destination_exists,
        )

        # first, so a bad name fails before anything is read or written
        if args.report is not None:
            from xpcsviewer.simplemask.partition_report import (
                for_report,
                report_format,
            )
            from xpcsviewer.simplemask.reader.io_utils import file_ids, with_real_paths

            try:
                report_format(args.report)
            except ValueError as exc:
                return _fail(str(exc))
        try:
            for destination in (args.output, args.report):
                if destination is not None:
                    check_destination(destination)
        except ValueError as exc:
            return _fail(str(exc))
        load = load_raw_average(
            args.raw,
            args.beamline,
            begin_idx=args.begin_idx,
            num_frames=args.num_frames or 0,
        )
        if load["partition_problem"]:  # a rejected mask is not applied: say so
            applied = "applied" if "mask" in load["metadata"] else "not applied"
            print(
                f"build-qmap: {args.raw}: saved partition not used: "
                f"{load['partition_problem']} (file mask {applied})",
                file=sys.stderr,
            )
        # the loader runs once; these are reused at the preflight and at the save, so
        # a one-shot iterable is not spent by the first use
        input_paths = tuple(load["input_paths"])
        input_ids = tuple(load["input_ids"])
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
                ". ".join(
                    [
                        f"{args.raw}: assumed geometry: {', '.join(sorted(assumed))}; "
                        "pass --bcx/--bcy/--det-dist-mm/--pix-dim-mm/--energy-kev",
                        *load.get("notes", []),
                    ]
                )
            )
        if args.mask is not None and not kernel.load_mask(args.mask, key=args.mask_key):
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
        if args.report is not None:
            # Everything above only read. Both outputs are checked against every
            # input (the mask's and the sidecar's files too) and each other.
            inputs = list(
                dict.fromkeys(
                    [
                        *input_paths,
                        *([args.mask] if args.mask is not None else []),
                        *kernel.source_inputs(),
                        *kernel.mask_inputs,
                    ]
                )
            )
            ids = [*input_ids, *kernel.input_identities()]
            guard = ExportGuard(inputs, ids)
            guard.claim(args.output, "the partition")
            guard.claim(args.report, "the report")
            if not args.overwrite:  # a dangling link counts as existing
                for name in (args.report, args.output):
                    if destination_exists(name):
                        return _fail(f"{name} exists; pass --overwrite to replace it")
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
        except PartitionValidationError as exc:
            return _fail(f"{args.raw}: {exc}")
        try:
            kernel.save_partition(
                args.output,
                input_paths=[
                    *input_paths,
                    *([args.mask] if args.mask is not None else []),
                ],
                replace=args.overwrite,
                input_identities=input_ids,  # a renamed input stays one
            )
        except PartitionValidationError as exc:
            return _fail(f"{args.output}: {exc}")
        if args.report is not None:  # right after the save: the file as published
            out_ids = file_ids([args.output])
        record = cast(dict, kernel.partition_options)
        notes = [
            *load.get("notes", []),
            *excluded_notes(record["excluded_pixels"], first),
        ]
        if args.report is not None:
            # The saved partition is an input of the renderer, so a report name that
            # now resolves to it is refused and the partition stays intact. A failure
            # from here on leaves the partition published.
            frames = describe_frames(
                load["frame_range"], load["frame_count"], load["frame_note"]
            )
            try:
                render_partition_report(
                    for_report(kernel.build_partition_record()),
                    args.report,
                    title=os.path.basename(args.output),
                    image_note=f"{args.raw}, {frames}",
                    input_paths=list(
                        dict.fromkeys([*inputs, *with_real_paths([args.output])])
                    ),
                    input_identities=[*ids, *out_ids],
                    replace=args.overwrite,
                )
            except Exception as exc:
                # the one stderr line also carries the notes the success path prints
                return _fail(
                    f"partition saved to {args.output}; report not written: "
                    f"{_reason(exc, clean)}" + "".join(f". {n}" for n in notes)
                )
        # last: a report failure above already returned with these notes folded into
        # its one stderr line, so they are printed only when everything succeeded
        if notes:
            print(f"build-qmap: {'. '.join(notes)}", file=sys.stderr)
    except Exception as exc:
        # An unexpected error may have an empty or key-only message: name its type.
        return _fail(_reason(exc, clean))
    return 0
