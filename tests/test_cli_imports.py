"""Start-up imports of the command-line interface.

A plain ``nzcvm generate`` doesn't need the distributed scheduler, so loading
the command-line tool must not import it.
"""

from __future__ import annotations

import subprocess
import sys

DEFERRED = ("distributed", "dask.distributed")


def test_importing_the_cli_defers_distributed() -> None:
    """Checked in a fresh interpreter, since this one may have imported it."""
    code = (
        "import sys\n"
        "import nzcvm.scripts.nzcvm_cli\n"
        f"print(','.join(m for m in {DEFERRED!r} if m in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert result.stdout.strip() == ""
