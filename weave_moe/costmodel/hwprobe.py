"""Public alias and CLI entry point for ``weave-hwprobe``."""

import sys

from ..mega.hwprobe import *  # noqa: F401,F403
from ..mega.hwprobe import main

if __name__ == "__main__":
    sys.exit(main())
