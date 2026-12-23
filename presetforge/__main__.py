import multiprocessing
import sys

from presetforge.cli import main

# Guarded: worker processes re-import the main module, and a frozen exe needs freeze_support.
if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
