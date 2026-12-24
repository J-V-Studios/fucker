#!/usr/bin/env python3
"""Deprecated compatibility entry point; use scripts/make_dataset.py."""

import sys

from scripts.make_dataset import main


if __name__ == "__main__":
    print(
        "generate_data.py is deprecated; forwarding to scripts/make_dataset.py",
        file=sys.stderr,
    )
    raise SystemExit(main())
