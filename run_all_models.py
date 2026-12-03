#!/usr/bin/env python3
"""Compatibility entry point for the current uncertainty experiments.

The old estimation runner was removed with the legacy training code. Use
`run_all_models_uncertainty.py` directly for new runs; this wrapper keeps the
old command working.
"""

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("run_all_models_uncertainty.py")), run_name="__main__")
