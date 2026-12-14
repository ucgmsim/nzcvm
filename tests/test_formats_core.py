"""Tests for the output-format registry in :mod:`nzcvm.formats.core`."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from nzcvm.formats import (
    FORMATS,
    OutputFormat,
    from_path,
    register_format,
    write_velocity_model,
)


@pytest.fixture(autouse=True)
def restore_formats() -> Iterator[None]:
    """Undo any registrations a test makes to the global registry."""
    saved = dict(FORMATS)
    yield
    FORMATS.clear()
    FORMATS.update(saved)


def _recording_writer(calls: list[tuple[Any, ...]]):
    def write(velocity_model: Any, path: Path, **kwargs: Any) -> None:
        calls.append((velocity_model, path, kwargs))

    return write


def test_register_format_records_every_field_and_returns_writer() -> None:
    def write(velocity_model: Any, path: Path) -> None: ...

    returned = register_format("test_plain", extensions=(".tp", ".tp2"))(write)

    assert returned is write
    assert FORMATS["test_plain"] == OutputFormat(
        name="test_plain",
        write=write,
        extensions=(".tp", ".tp2"),
        supports_quantisation=False,
    )
    assert FORMATS["test_plain"].supports_quantisation is False


def test_register_format_records_quantisation_support() -> None:
    def write(velocity_model: Any, path: Path, quantise_arrays: bool) -> None: ...

    register_format("test_quant", supports_quantisation=True)(write)

    registered = FORMATS["test_quant"]
    assert registered.name == "test_quant"
    assert registered.write is write
    assert registered.extensions == ()
    assert registered.supports_quantisation is True


def test_register_format_rejects_duplicate_name() -> None:
    register_format("test_dup")(lambda vm, path: None)
    original = FORMATS["test_dup"]

    with pytest.raises(
        ValueError, match=r"^Output format 'test_dup' is already registered\.$"
    ):
        register_format("test_dup")(lambda vm, path: None)
    assert FORMATS["test_dup"] is original


def test_register_format_rejects_clashing_extensions() -> None:
    register_format("test_owner", extensions=(".aa", ".bb", ".cc"))(
        lambda vm, path: None
    )

    with pytest.raises(
        ValueError,
        match=r"^Extensions \['\.aa', '\.cc'\] already infer format 'test_owner'\.$",
    ):
        register_format("test_clash", extensions=(".cc", ".zz", ".aa"))(
            lambda vm, path: None
        )
    assert "test_clash" not in FORMATS


def test_from_path_uses_registered_extension() -> None:
    register_format("test_ext", extensions=(".tex1",))(lambda vm, path: None)
    assert from_path(Path("out/model.tex1")) == "test_ext"


def test_from_path_defaults_to_emod3d_without_suffix() -> None:
    assert from_path(Path("does/not/exist/model")) == "emod3d"


def test_from_path_defaults_to_emod3d_for_directory_with_suffix(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "model.v1"
    directory.mkdir()
    assert from_path(directory) == "emod3d"


def test_from_path_rejects_unknown_suffix(tmp_path: Path) -> None:
    path = tmp_path / "model.unknownsuffix"
    with pytest.raises(ValueError, match="Could not infer a format for path="):
        from_path(path)


def test_write_velocity_model_rejects_unknown_format(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError, match=r"^Unknown output format 'nope', expected one of \["
    ) as excinfo:
        write_velocity_model(None, tmp_path / "x", format="nope")  # ty: ignore[invalid-argument-type] - writer never reached
    for name in FORMATS:
        assert repr(name) in str(excinfo.value)


def test_write_velocity_model_passes_quantisation_flag(tmp_path: Path) -> None:
    calls: list[tuple[Any, ...]] = []
    register_format("test_q", extensions=(".tq",), supports_quantisation=True)(
        _recording_writer(calls)
    )
    model = object()
    path = tmp_path / "m.tq"

    write_velocity_model(model, path)  # ty: ignore[invalid-argument-type] - stand-in model for a fake writer
    write_velocity_model(model, path, quantise_arrays=False)  # ty: ignore[invalid-argument-type] - stand-in model for a fake writer

    assert calls == [
        (model, path, {"quantise_arrays": True}),
        (model, path, {"quantise_arrays": False}),
    ]


def test_write_velocity_model_without_quantisation_support(tmp_path: Path) -> None:
    calls: list[tuple[Any, ...]] = []
    register_format("test_nq", extensions=(".tnq",))(_recording_writer(calls))
    model = object()
    path = tmp_path / "m.tnq"

    with pytest.raises(
        ValueError,
        match=r"^Lossy array quantisation isn't supported by the 'test_nq' format\.$",
    ):
        write_velocity_model(model, path)  # ty: ignore[invalid-argument-type] - stand-in model for a fake writer
    assert calls == []

    write_velocity_model(model, path, quantise_arrays=False)  # ty: ignore[invalid-argument-type] - stand-in model for a fake writer
    assert calls == [(model, path, {})]


def test_write_velocity_model_explicit_format_overrides_suffix(
    tmp_path: Path,
) -> None:
    calls: list[tuple[Any, ...]] = []
    register_format("test_explicit")(_recording_writer(calls))
    path = tmp_path / "model.unknownsuffix"

    write_velocity_model(None, path, format="test_explicit", quantise_arrays=False)  # ty: ignore[invalid-argument-type] - stand-in model for a fake writer

    assert calls == [(None, path, {})]
