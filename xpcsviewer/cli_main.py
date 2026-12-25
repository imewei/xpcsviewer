"""Command-line interface entry points for XPCS Viewer.

This module provides the main entry points for both the GUI and CLI:

    main_gui(): Launch the graphical interface (xpcsviewer-gui command)
    main(): CLI entry point with subcommands (xpcsviewer command)

The CLI supports batch processing operations like twotime correlation analysis,
while the GUI provides interactive visualization and analysis.

Example:
    Launch GUI::

        $ xpcsviewer-gui /path/to/data

    Run twotime batch processing::

        $ xpcsviewer twotime --input /data --output /results --q 0.05
"""

import argparse
import atexit
import os
import signal
import sys

from xpcsviewer.utils.exceptions import convert_exception
from xpcsviewer.utils.logging_config import (
    get_logger,
    initialize_logging,
    set_log_level,
    setup_exception_logging,
)

logger = get_logger(__name__)

# Global flag to track if we're shutting down
_shutting_down = False


def safe_shutdown():
    """Safely shutdown the application to prevent segfaults."""
    global _shutting_down
    if _shutting_down:
        return
    _shutting_down = True

    logger.info("Starting safe shutdown sequence...")

    # 1. Shutdown threading components first
    try:
        from xpcsviewer.threading.cleanup_optimized import (
            CleanupPriority,
            get_object_registry,
            schedule_type_cleanup,
            shutdown_optimized_cleanup,
        )

        # Use optimized registry lookup instead of expensive gc.get_objects()
        registry = get_object_registry()
        worker_managers = registry.get_objects_by_type("WorkerManager")
        for manager in worker_managers:
            manager.shutdown()

        logger.debug(f"Shutdown {len(worker_managers)} WorkerManager instances")
    except (ImportError, AttributeError, RuntimeError) as e:
        # Expected errors during shutdown - module not available or already cleaned up
        logger.debug(f"Worker manager shutdown issue (expected): {e}")
    except Exception as e:
        # Unexpected errors - convert and log but continue shutdown
        xpcs_error = convert_exception(
            e, "Unexpected error during worker manager shutdown"
        )
        logger.warning(
            f"Unexpected shutdown error: {xpcs_error}"
        )  # Log but continue shutdown

    # 2. Clear HDF5 connection pool
    try:
        from xpcsviewer.fileIO.hdf_reader import _connection_pool

        _connection_pool.clear_pool(from_destructor=True)
    except (ImportError, AttributeError) as e:
        # Expected - HDF5 module not available or already cleaned up
        logger.debug(f"HDF5 cleanup issue (expected): {e}")
    except Exception as e:
        # Unexpected HDF5 cleanup errors
        xpcs_error = convert_exception(
            e, "Unexpected error clearing HDF5 connection pool"
        )
        logger.warning(f"HDF5 cleanup error: {xpcs_error}")  # Log but continue shutdown

    # 3. Schedule XpcsFile cache clearing in background (non-blocking)
    try:
        from xpcsviewer.threading.cleanup_optimized import (
            CleanupPriority,
            schedule_type_cleanup,
        )

        # Schedule high-priority cleanup for XpcsFile objects
        schedule_type_cleanup("XpcsFile", CleanupPriority.HIGH)

        logger.debug("Scheduled background cleanup for XpcsFile objects")
    except (ImportError, AttributeError, TypeError) as e:
        # Expected - cleanup module not available or configuration issues
        logger.debug(f"Cleanup scheduling issue (expected): {e}")
    except Exception as e:
        # Unexpected cleanup scheduling errors
        xpcs_error = convert_exception(e, "Unexpected error scheduling cleanup")
        logger.warning(
            f"Cleanup scheduling error: {xpcs_error}"
        )  # Log but continue shutdown

    # 4. Smart garbage collection (non-blocking)
    try:
        from xpcsviewer.threading.cleanup_optimized import smart_gc_collect

        smart_gc_collect("shutdown")
        logger.info("Safe shutdown sequence completed")
    except (ImportError, AttributeError, MemoryError) as e:
        # Expected - GC module issues or memory pressure during shutdown
        logger.debug(f"Garbage collection issue (expected): {e}")
    except Exception as e:
        # Unexpected garbage collection errors
        xpcs_error = convert_exception(e, "Unexpected error during garbage collection")
        logger.warning(
            f"Garbage collection error: {xpcs_error}"
        )  # Log but continue shutdown

    # 5. Shutdown cleanup system
    try:
        from xpcsviewer.threading.cleanup_optimized import shutdown_optimized_cleanup

        shutdown_optimized_cleanup()
    except (ImportError, AttributeError, RuntimeError) as e:
        # Expected - cleanup system not available or already shut down
        logger.debug(f"Cleanup system shutdown issue (expected): {e}")
    except Exception as e:
        # Unexpected cleanup system errors
        xpcs_error = convert_exception(
            e, "Unexpected error during cleanup system shutdown"
        )
        logger.warning(
            f"Cleanup system error: {xpcs_error}"
        )  # Log but continue shutdown


def signal_handler(signum, frame):
    """Handle termination signals gracefully."""
    logger.info(f"Received signal {signum}, shutting down gracefully...")
    safe_shutdown()
    sys.exit(0)


def _get_version():
    """Get package version (deferred import for faster startup)."""
    from xpcsviewer import __version__

    return __version__


def _resolve_startup_path(args):
    """Return ``(path, explicit)``; a directory the user named wins over the
    saved session's workspace, a plain launch opens ``./`` implicitly."""
    named = args.positional_path if args.positional_path is not None else args.path
    return ("./" if named is None else named), named is not None


def _start_gui(path, label_style, path_explicit=False):
    """Start the GUI application (deferred import for faster startup)."""
    from xpcsviewer.xpcs_viewer import main_gui

    return main_gui(path, label_style, path_explicit)


def _run_twotime_batch(args):
    """Run twotime batch processing (deferred import for faster startup)."""
    from xpcsviewer.cli.twotime_batch import run_twotime_batch

    return run_twotime_batch(args)


def main_gui():
    """GUI entry point - launches the XPCS Viewer GUI directly."""
    argparser = argparse.ArgumentParser(
        description="XPCS Viewer GUI: Interactive XPCS data analysis"
    )

    argparser.add_argument(
        "--version", action="version", version=f"xpcsviewer: {_get_version()}"
    )
    # default=None is an omitted-value sentinel: "--path ./" typed by the user
    # is explicit, a plain launch opens the current directory.
    argparser.add_argument(
        "--path",
        type=str,
        help="path to the result folder (default: current directory)",
        default=None,
    )
    argparser.add_argument(
        "positional_path",
        nargs="?",
        default=None,
        help="positional path to the result folder",
    )
    argparser.add_argument(
        "--label_style",
        type=str,
        help="comma-separated positions of the '_'-separated file name parts "
        "to use as the plot label, e.g. 0,2",
        default=None,
    )
    argparser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="set logging level (default: INFO)",
    )

    args = argparser.parse_args()

    # Setup signal handlers for graceful shutdown
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    atexit.register(safe_shutdown)

    # Initialize logging system
    initialize_logging()

    # Set log level if specified
    if args.log_level is not None:
        set_log_level(args.log_level)
        logger.info(f"Log level set to {args.log_level}")

    # Setup exception logging for uncaught exceptions
    setup_exception_logging()

    # Initialize optimized cleanup system
    try:
        from xpcsviewer.threading.cleanup_optimized import initialize_optimized_cleanup

        initialize_optimized_cleanup()
        logger.debug("Optimized cleanup system initialized")
    except (ImportError, ModuleNotFoundError):
        pass
    except Exception as e:
        xpcs_error = convert_exception(e, "Failed to initialize cleanup system")
        logger.warning(f"Cleanup initialization error: {xpcs_error}")

    # Resolve path
    path, path_explicit = _resolve_startup_path(args)
    logger.info(f"Starting XPCS Viewer GUI with path: {path}")

    try:
        exit_code = _start_gui(path, args.label_style, path_explicit)
        logger.info(f"XPCS Viewer GUI exited with code: {exit_code}")
        safe_shutdown()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        safe_shutdown()
        sys.exit(0)
    except (ImportError, ModuleNotFoundError) as e:
        logger.error(f"Missing required dependencies for GUI: {e}")
        logger.error(
            "Please ensure all required packages are installed: pip install -e ."
        )
        safe_shutdown()
        sys.exit(2)
    except Exception as e:
        xpcs_error = convert_exception(e, "Critical error starting XPCS Viewer")
        logger.error(f"Critical startup failure: {xpcs_error}", exc_info=True)
        safe_shutdown()
        sys.exit(1)


def _existing_path(value: str) -> str:
    """argparse type: a path that exists."""
    if not os.path.exists(value):
        raise argparse.ArgumentTypeError(f"path does not exist: {value}")
    return value


def _run_mask_editor(args: argparse.Namespace) -> int:
    """Run the mask editor on its own; return the Qt exit code."""
    from xpcsviewer.gui.qt_compat import QApplication, QtCore
    from xpcsviewer.simplemask.reader import RAW_SOURCES
    from xpcsviewer.simplemask.simplemask_window import SimpleMaskWindow

    app = QApplication.instance() or QApplication(sys.argv)
    window = SimpleMaskWindow(standalone=True)
    is_folder = args.path is not None and os.path.isdir(args.path)
    if is_folder:
        window.set_start_directory(args.path)
    window.show()
    if args.path is not None and not is_folder:
        name = args.path.lower()
        beamline = next(
            (s.beamline for s in RAW_SOURCES if name.endswith(s.suffixes)), "APS_8IDI"
        )
        QtCore.QTimer.singleShot(
            0, lambda: window.load_from_raw_file(args.path, beamline)
        )
    return app.exec()


def main():
    """CLI entry point - provides command-line interface for XPCS Viewer."""
    argparser = argparse.ArgumentParser(
        description="XPCS Viewer CLI: Command-line tools for XPCS data analysis",
        epilog="Use 'xpcsviewer-gui' to launch the graphical interface.",
    )

    argparser.add_argument(
        "--version", action="version", version=f"xpcsviewer: {_get_version()}"
    )

    # Create subparsers for different commands
    subparsers = argparser.add_subparsers(
        dest="command", help="Available commands", required=True
    )

    # Standalone mask editor
    mask_parser = subparsers.add_parser("mask-editor", help="Open the mask editor")
    mask_parser.add_argument(
        "--path",
        type=_existing_path,
        default=None,
        help="Raw detector file to open (HDF5, IMM, Rigaku or TIFF), or folder to "
        "start the file dialog in",
    )

    # Twotime batch processing command
    twotime_parser = subparsers.add_parser(
        "twotime", help="Batch process twotime correlation data"
    )
    twotime_parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="HDF file path or directory containing HDF files",
    )
    twotime_parser.add_argument(
        "--output",
        "-o",
        type=str,
        required=True,
        help="Output directory for generated images",
    )

    # Mutually exclusive group for q/phi selection
    selection_group = twotime_parser.add_mutually_exclusive_group(required=True)
    selection_group.add_argument(
        "--q",
        type=float,
        help="Q-value to process (saves images at all phi angles for this q), "
        "in inverse angstrom unless --q-unit says otherwise; it is converted "
        "to each file's own Q unit. The nearest bin is used only if the value "
        "lies within half a bin spacing of it (inside the file's axis range "
        "extended by half a bin; within 5%% of the value for a single-bin axis; "
        "the same rule applies to --phi and --q-phi, angles on the circle); "
        "otherwise the file is skipped with a warning naming the nearest value",
    )
    selection_group.add_argument(
        "--phi",
        type=float,
        help="Phi-value in DEGREES to process (saves images at this phi angle for "
        "all q values); a file that stores radians is converted, and the "
        "'_phi' token of the image names is in degrees",
    )
    selection_group.add_argument(
        "--q-phi",
        type=str,
        help="Specific q-phi pair as 'q,phi' (saves single image for this exact "
        "combination); q is in the --q-unit unit (inverse angstrom by default), "
        "phi in degrees (a file that stores radians is converted)",
    )
    twotime_parser.add_argument(
        "--q-unit",
        type=str,
        default=None,
        help="Unit of the --q / --q-phi value, e.g. 'A^-1' or 'nm^-1' "
        "(default: inverse angstrom); use 'px' for a Cartesian map in pixels",
    )

    twotime_parser.add_argument(
        "--dpi", type=int, default=300, help="Image resolution in DPI (default: 300)"
    )
    twotime_parser.add_argument(
        "--format",
        type=str,
        default="png",
        choices=["png", "jpg", "jpeg", "pdf", "svg"],
        help="Image format (default: png)",
    )

    from xpcsviewer.cli.build_qmap import add_build_qmap_parser

    add_build_qmap_parser(subparsers)

    from xpcsviewer.cli.qmap_tools import (
        add_combine_qmap_parser,
        add_qmap_report_parser,
    )

    add_combine_qmap_parser(subparsers)
    add_qmap_report_parser(subparsers)

    # Global arguments
    argparser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="set logging level (default: INFO)",
    )

    args = argparser.parse_args()

    # Setup signal handlers for graceful shutdown
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    atexit.register(safe_shutdown)

    # Initialize logging system
    initialize_logging()

    # Set log level if specified
    if hasattr(args, "log_level") and args.log_level is not None:
        set_log_level(args.log_level)
        logger.info(f"Log level set to {args.log_level}")

    # Setup exception logging for uncaught exceptions
    setup_exception_logging()

    # Initialize optimized cleanup system
    try:
        from xpcsviewer.threading.cleanup_optimized import initialize_optimized_cleanup

        initialize_optimized_cleanup()
        logger.debug("Optimized cleanup system initialized")
    except (ImportError, ModuleNotFoundError):
        pass
    except Exception as e:
        xpcs_error = convert_exception(e, "Failed to initialize cleanup system")
        logger.warning(f"Cleanup initialization error: {xpcs_error}")

    logger.info(f"XPCS Viewer CLI started: {args.command}")

    # Route to appropriate command handler
    if args.command == "twotime":
        logger.debug(f"Twotime Arguments: input='{args.input}', output='{args.output}'")
        try:
            exit_code = _run_twotime_batch(args)
            logger.info(f"Twotime batch processing completed with code: {exit_code}")
            safe_shutdown()
            sys.exit(exit_code)
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
            safe_shutdown()
            sys.exit(0)
        except Exception as e:
            xpcs_error = convert_exception(e, "Error in twotime batch processing")
            logger.error(f"Twotime processing failed: {xpcs_error}", exc_info=True)
            safe_shutdown()
            sys.exit(1)
    elif args.command == "mask-editor":
        try:
            exit_code = _run_mask_editor(args)
            safe_shutdown()
            sys.exit(exit_code)
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
            safe_shutdown()
            sys.exit(0)
        except Exception as e:
            xpcs_error = convert_exception(e, "Error in the mask editor")
            logger.error(f"Mask editor failed: {xpcs_error}", exc_info=True)
            safe_shutdown()
            sys.exit(1)
    elif args.command == "build-qmap":
        from xpcsviewer.cli.build_qmap import run_build_qmap

        try:
            exit_code = run_build_qmap(args)
            safe_shutdown()
            sys.exit(exit_code)
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
            safe_shutdown()
            sys.stderr.write("build-qmap: interrupted\n")
            sys.exit(130)
    elif args.command in ("combine-qmap", "qmap-report"):
        from xpcsviewer.cli import qmap_tools

        run = (
            qmap_tools.run_combine_qmap
            if args.command == "combine-qmap"
            else qmap_tools.run_qmap_report
        )
        try:
            exit_code = run(args)
            safe_shutdown()
            sys.exit(exit_code)
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
            safe_shutdown()
            sys.stderr.write(f"{args.command}: interrupted\n")
            sys.exit(130)
    else:
        logger.error(f"Unknown command: {args.command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
