"""Command-line tests.

These tests check that every top-level subcommand accepts ``--help`` and
exits cleanly (exit code 0), that commands reject out-of-range options
as usage errors before any work starts, and that configs that don't parse or
don't validate are reported in a readable panel.  The last few tests generate a
model over the synthetic root, with each scheduler option.
"""

import io
import itertools
import json
import re
import tomllib
from importlib.metadata import EntryPoint
from json import JSONDecodeError
from pathlib import Path
from tomllib import TOMLDecodeError

import pytest
import xarray as xr
from mashumaro import MissingField
from mashumaro.exceptions import InvalidFieldValue
from rich.console import Console, Group
from rich.panel import Panel
from rich.syntax import Syntax
from typer.testing import CliRunner

from nzcvm import plugins
from nzcvm.scripts import nzcvm_cli
from nzcvm.scripts.nzcvm_cli import app

runner = CliRunner()

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(output: str) -> str:
    """Strip the colour codes Rich adds when CI forces colour."""
    return ANSI.sub("", output)


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["generate"],
        ["basin"],
        ["tomography"],
        ["surface"],
        ["view"],
        ["synthetic"],
        ["plugins"],
    ],
)
def test_help_exits_cleanly(args: list[str]) -> None:
    result = runner.invoke(app, args + ["--help"])
    assert result.exit_code == 0


@pytest.mark.parametrize("spacing", ["0", "-5"])
def test_surface_convert_rejects_non_positive_spacing(
    tmp_path: Path, spacing: str
) -> None:
    surface = tmp_path / "surface.h5"
    surface.touch()
    result = runner.invoke(
        app,
        ["surface", "convert", str(surface), str(tmp_path / "out.zarr")]
        + ["--spacing", spacing],
    )
    assert result.exit_code == 2
    assert "--spacing" in plain(result.output)


@pytest.mark.parametrize("downsample", ["0", "-2"])
def test_convert_tiff_rejects_non_positive_downsample(
    tmp_path: Path, downsample: str
) -> None:
    result = runner.invoke(
        app,
        ["convert-tiff", "main", str(tmp_path / "in.tif"), "1"]
        + [str(tmp_path / "out.zarr"), "--downsample", downsample],
    )
    assert result.exit_code == 2
    assert "--downsample" in plain(result.output)


def test_generate_prints_config_syntax_errors(tmp_path: Path) -> None:
    config = tmp_path / "broken.toml"
    config.write_text("[[layers]\ntype = 'query'\n")
    result = runner.invoke(app, ["generate", str(config), str(tmp_path / "out")])
    assert result.exit_code == 1
    assert "Syntax Error" in plain(result.output)


# ---------------------------------------------------------------------------
# Syntax error snippets
# ---------------------------------------------------------------------------

TEN_LINES = "".join(f"line{i}\n" for i in range(1, 11))


@pytest.mark.parametrize(
    ("lineno", "expected", "start_line"),
    [
        # Two lines either side of the broken one, lines kept whole.
        (5, "line3\nline4\nline5\nline6\nline7\n", 3),
        # Near the top, the context is clipped at the first line.
        (1, "line1\nline2\nline3\n", 1),
        (2, "line1\nline2\nline3\nline4\n", 1),
        (3, "line1\nline2\nline3\nline4\nline5\n", 1),
        (4, "line2\nline3\nline4\nline5\nline6\n", 2),
        # Near the bottom, at the last line.
        (10, "line8\nline9\nline10\n", 8),
    ],
)
def test_extract_error_snippet_slices_context(
    lineno: int, expected: str, start_line: int
) -> None:
    assert nzcvm_cli._extract_error_snippet(TEN_LINES, lineno) == (
        expected,
        start_line,
    )


def test_extract_error_snippet_of_empty_document() -> None:
    assert nzcvm_cli._extract_error_snippet("", 1) == ("", 1)


class RecordingConsole(Console):
    """A console that keeps what it prints, and renders it as plain text."""

    def __init__(self) -> None:
        super().__init__(file=io.StringIO(), width=120, color_system=None)
        self.printed: list = []

    def print(self, *objects, **kwargs) -> None:
        self.printed.extend(objects)
        super().print(*objects, **kwargs)

    @property
    def text(self) -> str:
        return self.file.getvalue()  # ty: ignore[unresolved-attribute]

    def panel(self) -> Panel:
        (panel,) = [obj for obj in self.printed if isinstance(obj, Panel)]
        return panel


@pytest.fixture()
def recording_console(monkeypatch: pytest.MonkeyPatch) -> RecordingConsole:
    console = RecordingConsole()
    monkeypatch.setattr(nzcvm_cli, "console", console)
    return console


def _render(renderable) -> str:
    """Render in full colour, so theme and lexer differences show."""
    console = Console(
        file=io.StringIO(), force_terminal=True, color_system="truecolor", width=100
    )
    console.print(renderable)
    return console.file.getvalue()  # ty: ignore[unresolved-attribute]


def _decode_error(lang: str, doc: str) -> TOMLDecodeError | JSONDecodeError:
    try:
        if lang == "json":
            json.loads(doc)
        else:
            tomllib.loads(doc)
    except (TOMLDecodeError, JSONDecodeError) as e:
        return e
    raise AssertionError("document parsed")


JSON_DOC = (
    '{\n "a": 1,\n "b": 2,\n "c": 3,\n "d": 4,,\n "e": 5,\n "f": 6,\n "g": 7\n}\n'
)
TOML_DOC = "a = 1\nb = 2\nc = 3\nd = 4\ne = = 5\nf = 6\ng = 7\nh = 8\n"


@pytest.mark.parametrize(("lang", "doc"), [("json", JSON_DOC), ("toml", TOML_DOC)])
def test_print_syntax_error_shows_the_broken_lines(
    recording_console: RecordingConsole, lang: str, doc: str
) -> None:
    exc = _decode_error(lang, doc)
    assert exc.lineno == 5  # ty: ignore[unresolved-attribute]

    nzcvm_cli.print_syntax_error(exc)

    panel = recording_console.panel()
    assert panel.title == f"[bold red]{lang.upper()} Syntax Error[/bold red]"
    assert isinstance(panel.renderable, Group)
    header, syntax = panel.renderable.renderables
    assert header == (
        f"  [bold]Line:[/bold]     5, [bold]Column:[/bold] {exc.colno}, "  # ty: ignore[unresolved-attribute]
        f"[bold]Error:[/bold] {exc.msg}\n"  # ty: ignore[unresolved-attribute]
    )
    assert isinstance(syntax, Syntax)
    lines = doc.splitlines(keepends=True)
    expected = Syntax(
        "".join(lines[2:7]),
        lang,
        theme="ansi_dark",
        line_numbers=True,
        start_line=3,
        highlight_lines={5},
    )
    assert _render(syntax) == _render(expected)

    text = recording_console.text
    assert f"Line:     5, Column: {exc.colno}, Error: {exc.msg}" in text  # ty: ignore[unresolved-attribute]
    # Numbered context lines 3-7, with the broken line marked.
    numbered = [line.strip("│ ").rstrip() for line in text.splitlines()]
    assert f"❱ 5 {lines[4].rstrip()}" in numbered
    for number in (3, 4, 6, 7):
        assert f"{number} {lines[number - 1].rstrip()}" in numbered
    assert lines[1].strip() not in text
    assert lines[7].strip() not in text


def test_print_syntax_error_without_a_snippet_shows_only_the_header(
    recording_console: RecordingConsole,
) -> None:
    exc = JSONDecodeError("Expecting value", "", 0)

    nzcvm_cli.print_syntax_error(exc)

    panel = recording_console.panel()
    assert panel.title == "[bold red]JSON Syntax Error[/bold red]"
    assert isinstance(panel.renderable, Group)
    assert not any(isinstance(r, Syntax) for r in panel.renderable.renderables)
    assert "Line:     1, Column: 1, Error: Expecting value" in recording_console.text


# ---------------------------------------------------------------------------
# Configuration errors
# ---------------------------------------------------------------------------


class VelocityModelConfigStub:
    """Stands in for a config class holding a bad field."""


def _chain(*excs: Exception) -> Exception:
    """Link *excs* so each is the ``__context__`` of the one before it."""
    for outer, inner in itertools.pairwise(excs):
        outer.__context__ = inner
    return excs[0]


def test_print_config_error_reports_the_innermost_invalid_field(
    recording_console: RecordingConsole,
) -> None:
    class Section:
        pass

    exc = _chain(
        InvalidFieldValue("grid", dict, {}, VelocityModelConfigStub),
        # No field name: skipped in the path.
        InvalidFieldValue("", dict, {}, VelocityModelConfigStub),
        InvalidFieldValue("extent_x", float, "wide", Section, msg="must be a number"),
    )

    nzcvm_cli.print_config_error(exc)

    panel = recording_console.panel()
    assert panel.title == "[bold red]Configuration Invalid[/bold red]"
    assert panel.renderable == (
        "  [bold]Location:[/bold]  [bold blue]grid.extent_x[/bold blue]\n"
        "  [bold]Section:[/bold]   Section\n"
        "  [bold]Type:[/bold]      float\n"
        "  [bold]Reason:[/bold]    [white]must be a number[/white]"
    )


def test_print_config_error_falls_back_to_the_exception_text(
    recording_console: RecordingConsole,
) -> None:
    # A holder that is not a class (no __name__) is shown by its str().
    exc = InvalidFieldValue("", "list[int]", [1], "Holder")  # ty: ignore[invalid-argument-type]

    nzcvm_cli.print_config_error(exc)

    # No field names, a type and holder without __name__, and no msg.
    assert recording_console.panel().renderable == (
        "  [bold]Location:[/bold]  [bold blue]Unknown Configuration Property[/bold blue]\n"
        "  [bold]Section:[/bold]   Holder\n"
        "  [bold]Type:[/bold]      list[int]\n"
        f"  [bold]Reason:[/bold]    [white]{exc}[/white]"
    )


def test_print_config_error_reports_a_missing_field(
    recording_console: RecordingConsole,
) -> None:
    exc = _chain(
        InvalidFieldValue("grid", dict, {}, VelocityModelConfigStub),
        MissingField("extent_x", float, VelocityModelConfigStub),
    )

    nzcvm_cli.print_config_error(exc)

    assert recording_console.panel().renderable == (
        "[bold red]Missing Required Field:[/bold red]\n\n"
        "  [bold]Missing Location:[/bold]  [yellow]grid.extent_x[/yellow]\n"
        "  [bold]Section Context:[/bold]   VelocityModelConfigStub"
    )


def test_print_config_error_prints_other_errors_verbatim(
    recording_console: RecordingConsole,
) -> None:
    nzcvm_cli.print_config_error(ValueError("something else broke"))
    assert recording_console.panel().renderable == "something else broke"


GRID_TOML = """\
[grid]
type = "regular"
surface = "dem.zarr"
{extent_x}
extent_y = 36000.0
thickness = 2000.0
resolution_x = 1000.0
resolution_y = 1000.0
resolution_z = 200.0

[grid.orientation]
crs = 'EPSG:2193'
azimuth = 0.0
origin_lon = 172.3
origin_lat = -43.6
"""


@pytest.mark.parametrize(
    ("extent_x", "expected"),
    [
        (
            "",
            [
                "Missing Required Field:",
                "Missing Location:  grid.extent_x",
                "Section Context:   RegularGridConfig",
            ],
        ),
        (
            'extent_x = "wide"',
            [
                "Location:  grid.extent_x",
                "Section:   RegularGridConfig",
                "Type:      float",
                "has invalid value 'wide'",
            ],
        ),
    ],
)
def test_generate_reports_invalid_configs(
    tmp_path: Path, extent_x: str, expected: list[str]
) -> None:
    config = tmp_path / "config.toml"
    config.write_text(GRID_TOML.format(extent_x=extent_x))
    output = tmp_path / "out.h5"
    result = runner.invoke(
        app, ["generate", str(config), str(output)], env={"COLUMNS": "200"}
    )
    assert result.exit_code == 1
    text = plain(result.output)
    assert "Configuration Invalid" in text
    for fragment in expected:
        assert fragment in text
    assert not output.exists()


def test_generate_reports_json_syntax_errors_as_json(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    config.write_text('{"grid": {"type": "regular",\n "a": 1,,\n}}\n')
    result = runner.invoke(
        app, ["generate", str(config), str(tmp_path / "out")], env={"COLUMNS": "200"}
    )
    assert result.exit_code == 1
    text = plain(result.output)
    assert "JSON Syntax Error" in text
    assert "Line:     2, Column: 9" in text
    assert '❱ 2  "a": 1,,' in text


# ---------------------------------------------------------------------------
# CPU count
# ---------------------------------------------------------------------------


class _Process:
    def cpu_affinity(self) -> list[int]:
        return [0, 2, 5]


def test_num_cores_counts_the_cpus_the_process_may_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nzcvm_cli.psutil, "Process", _Process)
    monkeypatch.setattr(nzcvm_cli.psutil, "cpu_count", lambda: 64)
    assert nzcvm_cli.num_cores() == 3


def test_num_cores_without_affinity_uses_the_cpu_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nzcvm_cli.psutil, "Process", object)
    monkeypatch.setattr(nzcvm_cli.psutil, "cpu_count", lambda: 6)
    assert nzcvm_cli.num_cores() == 6


def test_num_cores_raises_when_the_count_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nzcvm_cli.psutil, "Process", object)
    monkeypatch.setattr(nzcvm_cli.psutil, "cpu_count", lambda: None)
    with pytest.raises(RuntimeError, match="Cannot determine CPU count"):
        nzcvm_cli.num_cores()


# ---------------------------------------------------------------------------
# nzcvm plugins
# ---------------------------------------------------------------------------


def _table_rows(output: str) -> set[tuple[str, ...]]:
    return {
        tuple(cell.strip() for cell in line.split("│")[1:-1])
        for line in plain(output).splitlines()
        if line.startswith("│")
    }


def test_plugins_lists_builtin_types(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plugins, "failed_plugins", list)
    result = runner.invoke(app, ["plugins"], env={"COLUMNS": "250"})
    assert result.exit_code == 0, result.output
    rows = _table_rows(result.output)
    assert ("layer", "clamp", "nzcvm.layers.clamp.ClampLayer", "builtin") in rows
    assert ("format", "zarr", "nzcvm.formats.datatree.to_zarr", "builtin") in rows
    assert "Failed plugins" not in result.output


def test_plugins_lists_failed_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    broken = EntryPoint("broken", "broken_mod:thing", "nzcvm.layer_impls")
    monkeypatch.setattr(
        plugins,
        "failed_plugins",
        lambda: [plugins.PluginStatus(broken, ModuleNotFoundError("broken_mod"))],
    )
    result = runner.invoke(app, ["plugins"], env={"COLUMNS": "250"})
    assert result.exit_code == 0, result.output
    assert "Failed plugins" in plain(result.output)
    assert (
        "nzcvm.layer_impls",
        "broken",
        "broken_mod:thing",
        "",
        "ModuleNotFoundError('broken_mod')",
    ) in _table_rows(result.output)


# ---------------------------------------------------------------------------
# nzcvm generate over the synthetic root
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_toml(models_path: Path) -> Path:
    return models_path.parent / "synthetic.toml"


@pytest.fixture(scope="module")
def threaded_model(
    synthetic_toml: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    output = tmp_path_factory.mktemp("threaded") / "model.h5"
    result = runner.invoke(
        app, ["generate", str(synthetic_toml), str(output), "--n-threads", "2"]
    )
    assert result.exit_code == 0, result.output
    return output


def test_generate_with_progress_and_monitor(
    synthetic_toml: Path, threaded_model: Path, tmp_path: Path
) -> None:
    output = tmp_path / "model.h5"
    result = runner.invoke(
        app,
        ["generate", str(synthetic_toml), str(output), "--n-threads", "1"]
        + ["--progress", "--monitor"],
    )
    assert result.exit_code == 0, result.output
    # tqdm reports its progress bar on stderr.
    assert "100%" in result.output
    with xr.open_datatree(output) as got, xr.open_datatree(threaded_model) as want:
        xr.testing.assert_identical(got, want)


def test_generate_distributed_matches_threaded(
    synthetic_toml: Path, threaded_model: Path, tmp_path: Path
) -> None:
    output = tmp_path / "model.h5"
    result = runner.invoke(
        app,
        ["generate", str(synthetic_toml), str(output), "--distributed"]
        + ["--n-threads", "2"],
    )
    assert result.exit_code == 0, result.output
    with xr.open_datatree(output) as got, xr.open_datatree(threaded_model) as want:
        xr.testing.assert_identical(got, want)


def test_generate_distributed_rejects_progress(
    synthetic_toml: Path, tmp_path: Path
) -> None:
    output = tmp_path / "model.h5"
    result = runner.invoke(
        app,
        ["generate", str(synthetic_toml), str(output), "--distributed"]
        + ["--progress", "--n-threads", "1"],
    )
    assert isinstance(result.exception, ValueError)
    assert "does not support --progress" in str(result.exception)
    assert not output.exists()
