#!/usr/bin/env python3
"""Compatibility helper for running code through the configured Tritium VM."""

import os
from pathlib import Path

from scripts.make_dataset import DEFAULT_INTERPRETER, run_bf


def verify(code: str, expected: str | None = None, input_data: str = ""):
    """Return the legacy (status, output/message) tuple for one BF program."""
    interpreter = Path(os.environ.get("BRAINFUCK_INTERPRETER", DEFAULT_INTERPRETER))
    try:
        actual = run_bf(interpreter.expanduser().resolve(), code, input_data)
    except Exception as error:
        return ("ERR", str(error))
    if expected is not None and actual != expected:
        return ("FAIL", f"expected {expected!r} got {actual!r}")
    return ("PASS", actual)
