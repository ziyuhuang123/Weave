"""Public alias and CLI entry point for ``weave-calibrate``."""

import sys

from ..mega.costmodel_calibrate import *  # noqa: F401,F403
from ..mega.costmodel_calibrate import main

if __name__ == "__main__":
    sys.exit(main())
