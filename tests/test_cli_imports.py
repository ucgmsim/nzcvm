"""Start-up imports of the command-line interface.

A plain ``nzcvm generate`` doesn't need the distributed scheduler, the
progress bar or the syntax highlighter, so loading the command-line tool
must not import them. The checks run in a fresh interpreter, since this
process may have imported them already.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nzcvm.scripts.nzcvm_cli import app

DEFERRED = ("distributed", "dask.distributed", "tqdm.dask", "rich.syntax")

#: Run first in each child. nzcvm has no switch to skip its plugins, and an
#: installed plugin could import anything, so this hides the entry points in
#: nzcvm's groups from the child. It keeps every other package's.
NO_PLUGINS = """
import importlib.metadata as metadata

_entry_points = metadata.entry_points


def _without_nzcvm_plugins(**params):
    if str(params.get("group", "")).startswith("nzcvm."):
        return metadata.EntryPoints(())
    return _entry_points(**params)


metadata.entry_points = _without_nzcvm_plugins
"""


def _run(code: str) -> str:
    """Run `code` in a fresh interpreter without plugins and return its stdout."""
    result = subprocess.run(
        [sys.executable, "-c", NO_PLUGINS + code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_importing_the_cli_defers_optional_modules() -> None:
    loaded = _run(
        "import sys\n"
        "import nzcvm.scripts.nzcvm_cli\n"
        f"print(','.join(m for m in {DEFERRED!r} if m in sys.modules))\n"
    )
    assert loaded.strip() == ""


def test_importing_the_cli_registers_hdf5_filters() -> None:
    """Readers of filter-compressed HDF5 rely on the import registering them."""
    assert (
        _run(
            "import sys\nimport nzcvm.scripts.nzcvm_cli\n"
            "print('hdf5plugin' in sys.modules)"
        ).strip()
        == "True"
    )


#: Prints the level, propagation and handlers of distributed's loggers.
LOGGER_STATE = """
import logging


def logger_state():
    state = {}
    for name in ("distributed", "distributed.client", "tornado", "bokeh"):
        logger = logging.getLogger(name)
        handlers = [
            (type(h).__name__, getattr(getattr(h, "stream", None), "name", None))
            for h in logger.handlers
        ]
        state[name] = (logger.level, logger.propagate, handlers)
    return state
"""


def test_distributed_keeps_its_own_log_handlers(tmp_path: Path) -> None:
    """``--distributed`` leaves distributed's loggers as the top-level import did.

    That import ran before ``configure_logging``, so distributed gave its
    loggers their own stderr handler. The child stops ``generate`` right
    after it configures logging, before any cluster starts.
    """
    config = tmp_path / "config.toml"
    config.write_text("")
    generate = _run(
        LOGGER_STATE
        + f"""
import nzcvm.scripts.nzcvm_cli as cli

configure_logging = cli.configure_logging


class Configured(Exception):
    pass


def stop_after(*args):
    configure_logging(*args)
    print(logger_state())
    raise Configured


cli.configure_logging = stop_after
try:
    cli.app(["generate", {str(config)!r}, "out", "--distributed"])
except Configured:
    pass
"""
    )
    reference = _run(
        LOGGER_STATE
        + """
import dask.distributed
from nzcvm.logging import configure_logging

configure_logging("WARNING", None)
print(logger_state())
"""
    )
    assert generate == reference
    assert "'<stderr>'" in reference


@pytest.mark.parametrize(
    "args",
    [
        ["--help"],
        ["generate", "--help"],
        ["basin", "--help"],
        ["tomography", "--help"],
        ["surface", "--help"],
        ["view", "--help"],
        ["convert-tiff", "--help"],
        ["synthetic", "--help"],
        ["plugins"],
    ],
)
def test_commands_still_run(args: list[str]) -> None:
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output


def test_syntax_errors_still_print(tmp_path: Path) -> None:
    """The deferred highlighter still loads when a config fails to parse."""
    config = tmp_path / "broken.toml"
    config.write_text("[[layers]\ntype = 'query'\n")
    result = CliRunner().invoke(app, ["generate", str(config), str(tmp_path / "o")])
    assert result.exit_code == 1
    assert "Syntax Error" in result.output
