"""Start-up imports of the command-line interface.

A plain ``nzcvm generate`` doesn't need the distributed scheduler, the
progress bar or the syntax highlighter, so loading the command-line tool
must not import them.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from nzcvm.scripts.nzcvm_cli import app

DEFERRED = ("distributed", "dask.distributed", "tqdm.dask", "rich.syntax")


def test_importing_the_cli_defers_optional_modules() -> None:
    """Checked in a fresh interpreter, since this one may have imported them."""
    code = (
        "import sys\n"
        "import nzcvm.scripts.nzcvm_cli\n"
        f"print(','.join(m for m in {DEFERRED!r} if m in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert result.stdout.strip() == ""


def test_syntax_errors_still_print(tmp_path: Path) -> None:
    """The deferred highlighter still loads when a config fails to parse."""
    config = tmp_path / "broken.toml"
    config.write_text("[[layers]\ntype = 'query'\n")
    result = CliRunner().invoke(app, ["generate", str(config), str(tmp_path / "o")])
    assert result.exit_code == 1
    assert "Syntax Error" in result.output
