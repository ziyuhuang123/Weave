"""Allow ``python -m weave_moe <subcommand>``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
