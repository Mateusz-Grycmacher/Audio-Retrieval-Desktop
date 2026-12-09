"""PyInstaller entry script (LLD §11.2): the frozen app starts here."""

import sys

from ard.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
