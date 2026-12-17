#!/usr/bin/env python3
"""Deprecated: use `python search_engine/build_index.py image` instead."""

import sys

from build_index import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("image")
    main()
