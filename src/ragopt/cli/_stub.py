"""Shared behaviour for commands that are not implemented yet."""

from __future__ import annotations

import sys

EXIT_NOT_IMPLEMENTED = 2


def not_implemented(command: str) -> int:
    """Report an unimplemented command and return a failing exit code."""
    print(f"{command}: not implemented", file=sys.stderr)
    return EXIT_NOT_IMPLEMENTED
