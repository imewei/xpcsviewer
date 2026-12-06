"""Pure safety checks shared by every averaging route."""

import contextlib
import os
from collections.abc import Iterable


def resolve_entry(path: str) -> str:
    """Return ``path`` with its existing parent resolved and the leaf kept.

    The parent is resolved strictly, so a missing or dangling parent raises
    ``FileNotFoundError`` as the filesystem does. ``os.path.abspath`` would
    collapse ``..`` lexically and non-strict ``realpath`` could turn an invalid
    path into a valid one. A final symlink is deliberately not followed.
    """
    parent = os.path.realpath(os.path.dirname(path) or ".", strict=True)
    return os.path.join(parent, os.path.basename(path))


def _same_file(a: str, b: str) -> bool:
    if os.path.exists(a) and os.path.exists(b):
        return os.path.samefile(a, b)
    return os.path.realpath(a) == os.path.realpath(b)


def check_output_not_input(save_path: str, input_paths: Iterable[str]) -> None:
    """Raise ``ValueError`` when ``save_path`` is (a link to) one of the inputs.

    Each input is compared under both identities: ``abspath`` (what the pooled
    reader opens) and ``resolve_entry`` (what a direct open uses). An operand
    that does not resolve is left out.
    """
    for p in input_paths:
        operands = {os.path.abspath(p)}
        with contextlib.suppress(OSError):
            operands.add(resolve_entry(p))
        if any(_same_file(save_path, operand) for operand in operands):
            raise ValueError(f"output path {save_path} is an input file ({p})")
