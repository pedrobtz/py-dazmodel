"""``python -m dazmodel``: the command line, as the ``dazmodel`` script runs it (design §9)."""

import sys

from dazmodel._cli import main

if __name__ == "__main__":
    sys.exit(main())
