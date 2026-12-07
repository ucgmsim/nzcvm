"""The synthetic data root the benchmarks read, and configs over it.

:func:`synthetic_root` builds the root with the ``just synthetic`` recipe, so
the benchmarks read exactly what that recipe produces, basin meshes
included. :func:`write_config` writes ``examples/synthetic.toml`` with its
data paths pointed at the root and grid settings overridden.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = REPO / "examples" / "synthetic.toml"

#: Every input ``examples/synthetic.toml`` reads, relative to the root.
REQUIRED = (
    "dem.zarr",
    "vs30.zarr",
    "coastline.wkb.gz",
    "models/tomography.zarr",
    "models/gully.zarr",
    "models/terrace.zarr",
)


def synthetic_root() -> Path:
    """The synthetic data root, built with ``just synthetic`` if incomplete.

    The root is ``$NZCVM_SYNTHETIC_ROOT``, or ``synthetic/`` in the
    repository (where ``just synthetic`` writes by default) when that's
    unset.

    Returns
    -------
    Path
        Absolute path of a root that contains every file in :data:`REQUIRED`.
    """
    root = Path(os.environ.get("NZCVM_SYNTHETIC_ROOT", REPO / "synthetic")).resolve()
    if not all((root / path).exists() for path in REQUIRED):
        print(f"building the synthetic root in {root}", file=sys.stderr, flush=True)
        # The recipe's own output would otherwise go into the benchmark table.
        subprocess.run(
            ["just", f"synthetic_root={root}", "synthetic"],
            cwd=REPO,
            check=True,
            stdout=sys.stderr,
        )
    return root


def write_config(root: Path, path: Path, grid: dict[str, str] | None = None) -> Path:
    """Write ``examples/synthetic.toml`` over *root* to *path*.

    Parameters
    ----------
    root :
        The synthetic data root.
    path :
        Where to write the config.
    grid :
        Replacement values for ``key = value`` lines of the config, by key,
        written verbatim, such as ``{"resolution_x": "500.0"}``.

    Returns
    -------
    Path
        *path*.

    Raises
    ------
    ValueError
        If a key in *grid* isn't on a line of its own in the config.
    """
    text = EXAMPLE_CONFIG.read_text()
    text = text.replace('"./synthetic/', f'"{root}/').replace(
        '"synthetic/', f'"{root}/'
    )
    lines = text.splitlines()
    for key, value in (grid or {}).items():
        matches = [n for n, line in enumerate(lines) if line.startswith(f"{key} = ")]
        if len(matches) != 1:
            raise ValueError(f"{key} isn't set on exactly one line of the config.")
        lines[matches[0]] = f"{key} = {value}"
    path.write_text("\n".join(lines) + "\n")
    return path
