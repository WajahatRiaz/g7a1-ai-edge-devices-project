"""Put the harness package and BFCL's backends on the import path for tests.

BFCL comes from the gorilla submodule (see setup.sh). Set A1_BFCL_PATH to use
a different checkout of berkeley-function-call-leaderboard.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BFCL = Path(
    os.environ.get(
        "A1_BFCL_PATH",
        ROOT / "third_party/gorilla/berkeley-function-call-leaderboard",
    )
)

for path in (ROOT / "src", BFCL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
