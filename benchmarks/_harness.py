"""A small timing harness shared by the benchmark scripts.

Each benchmark is a :class:`Case` with a name and a setup function. The
setup function returns a callable that takes no arguments, and the harness
times only that callable. Setup runs only for the cases ``--filter``
selects, so setup that several cases share belongs in a cached function.
:func:`main` runs the selected cases and prints a Markdown table to stdout, which CI appends to ``$GITHUB_STEP_SUMMARY``.
Everything else (progress, subprocess output) goes to stderr.

Timings are wall clock from :func:`time.perf_counter`. A case runs once to
warm up (imports, lazy loads, first-touch allocations), then *repeat* more
times with a garbage collection before each, and reports the minimum and
median. The minimum is the number to compare between branches, since noise
on a shared machine only ever adds time.

A case with ``memory=True`` runs once more under :mod:`tracemalloc` and
reports the peak traced allocation. tracemalloc traces every allocation made
through Python's allocators, which includes NumPy array buffers, but not
memory the Rust extension allocates for itself. The peak is that of the call
alone, as the trace starts afresh for it.

``--json`` saves the results, and ``--compare`` reads a saved file back and
adds a column with the ratio of each minimum to the saved one, so a later
branch can show its change against a baseline::

    uv run --dev python benchmarks/benchmark_queries.py --json base.json
    git switch other-branch
    uv run --dev python benchmarks/benchmark_queries.py --compare base.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Case:
    """One benchmark.

    Attributes
    ----------
    name :
        Name of the benchmark, ``group/what[parameters]``.
    setup :
        Does the untimed setup and returns the work to time, a callable that
        takes no arguments. The harness discards its result.
    repeat :
        Number of timed runs after the warm-up run.
    points :
        Number of points one run processes, for the per-point column.
    memory :
        Whether to also measure the peak traced allocation of one run.
    """

    name: str
    setup: Callable[[], Callable[[], object]]
    repeat: int = 5
    points: int | None = None
    memory: bool = False


@dataclass
class Result:
    """Timings of one :class:`Case`, in seconds, and its peak in bytes."""

    name: str
    times: list[float]
    points: int | None = None
    peak_bytes: int | None = None

    @property
    def best(self) -> float:
        """The shortest run."""
        return min(self.times)

    @property
    def median(self) -> float:
        """The median run."""
        return statistics.median(self.times)


@dataclass
class Report:
    """Every result from one invocation, plus where it ran."""

    results: list[Result]
    machine: dict[str, str] = field(default_factory=dict)


def measure(case: Case) -> Result:
    """Time *case*, and trace its peak allocation if it asks for that.

    Parameters
    ----------
    case :
        The benchmark to run.

    Returns
    -------
    Result
        The timings of each repeat and the traced peak, if measured.
    """
    run = case.setup()
    run()
    times = []
    for _ in range(case.repeat):
        gc.collect()
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)

    peak = None
    if case.memory:
        gc.collect()
        tracemalloc.start()
        try:
            run()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    return Result(case.name, times, case.points, peak)


def _machine() -> dict[str, str]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {
        "commit": commit,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpus": str(os.cpu_count()),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _format_time(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} µs"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.3f} s"


def _load(path: Path) -> dict[str, Result]:
    data = json.loads(path.read_text())
    return {result["name"]: Result(**result) for result in data["results"]}


def markdown(report: Report, title: str, baseline: dict[str, Result] | None) -> str:
    """Render *report* as a Markdown table.

    Parameters
    ----------
    report :
        The results to render.
    title :
        Heading above the table.
    baseline :
        Saved results to compare against, by name, or None.

    Returns
    -------
    str
        The heading, table and a footer that describes the machine.
    """
    header = ["Benchmark", "Min", "Median", "µs/point (min)", "Peak traced"]
    if baseline is not None:
        header += ["Baseline min", "Min / baseline"]
    lines = [
        f"### {title}",
        "",
        "| " + " | ".join(header) + " |",
        "| :--- |" + " ---: |" * (len(header) - 1),
    ]
    for result in report.results:
        row = [
            f"`{result.name}`",
            _format_time(result.best),
            _format_time(result.median),
            f"{result.best / result.points * 1e6:.2f}" if result.points else "",
            f"{result.peak_bytes / 2**20:.1f} MiB" if result.peak_bytes else "",
        ]
        if baseline is not None:
            base = baseline.get(result.name)
            row += (
                [_format_time(base.best), f"{result.best / base.best:.2f}×"]
                if base is not None
                else ["", ""]
            )
        lines.append("| " + " | ".join(row) + " |")
    machine = ", ".join(f"{key} {value}" for key, value in report.machine.items())
    lines += ["", f"*{machine}*", ""]
    return "\n".join(lines)


def main(
    title: str,
    cases: Callable[[argparse.Namespace], Sequence[Case]],
    argv: Sequence[str] | None = None,
    configure: Callable[[argparse.ArgumentParser], None] | None = None,
) -> Report:
    """Run the benchmarks *cases* builds and print a Markdown table.

    Parameters
    ----------
    title :
        Heading of the printed table.
    cases :
        Builds the cases from the parsed arguments. It runs after argument
        parsing, so setup the cases share can depend on an option.
    argv :
        Command-line arguments, or None for :data:`sys.argv`.
    configure :
        Adds script-specific options to the argument parser.

    Returns
    -------
    Report
        The results, as printed.
    """
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument(
        "-k",
        "--filter",
        default="",
        help="Run only the benchmarks whose name matches this regular expression.",
    )
    parser.add_argument("--json", type=Path, help="Save the results to this file.")
    parser.add_argument(
        "--compare", type=Path, help="Compare against results saved with --json."
    )
    parser.add_argument(
        "--list", action="store_true", help="List the benchmark names and exit."
    )
    if configure is not None:
        configure(parser)
    args = parser.parse_args(argv)

    pattern = re.compile(args.filter)
    selected = [case for case in cases(args) if pattern.search(case.name)]
    if args.list:
        for case in selected:
            print(case.name)
        return Report([])

    results = []
    for case in selected:
        print(f"running {case.name}", file=sys.stderr, flush=True)
        result = measure(case)
        print(
            f"  min {_format_time(result.best)}, median {_format_time(result.median)}",
            file=sys.stderr,
            flush=True,
        )
        results.append(result)

    report = Report(results, _machine())
    if args.json is not None:
        args.json.write_text(
            json.dumps(
                {
                    "machine": report.machine,
                    "results": [asdict(result) for result in results],
                },
                indent=2,
            )
        )
    baseline = _load(args.compare) if args.compare is not None else None
    print(markdown(report, title, baseline))
    return report
