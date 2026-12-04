"""``python -m worldline``: the command line of :mod:`worldline.cli`."""

import sys

from .cli import main

# The guard matters: a worker process that explore starts with "spawn" imports
# this module again under another name, and must not run a command when it does.
if __name__ == "__main__":
    sys.exit(main(prog="python -m worldline"))
