from types import UnionType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from mashumaro.config import BaseConfig
from mashumaro.exceptions import InvalidFieldValue
from mashumaro.mixins.dict import DataClassDictMixin
from mashumaro.mixins.json import DataClassJSONMixin
from mashumaro.mixins.toml import DataClassTOMLMixin
from mashumaro.mixins.yaml import DataClassYAMLMixin


class ConfigObjectConfig(BaseConfig):
    serialize_by_alias = True
    omit_none = True
    forbid_extra_keys = True


class ConfigObject(
    DataClassJSONMixin, DataClassYAMLMixin, DataClassTOMLMixin, DataClassDictMixin
):
    """Base mixin that adds JSON, YAML, TOML, and dict serialisation.

    Subclasses inherit ``to_json``, ``to_yaml``, ``to_toml``, and
    ``to_dict`` methods from mashumaro. Serialisation drops ``None`` fields
    and uses field aliases where defined.
    """

    def __post_init__(self) -> None:

        # Extract validation hints from the class definition. Things like
        # Annotated[float, is_positive]: the hint parser pulls out is_positive
        # and then runs it over the values.

        hints = get_type_hints(self.__class__, include_extras=True)

        for field_name, hint in hints.items():
            # ``PositiveFloat | None`` is a union whose ``Annotated`` member
            # holds the validators. An optional field runs them on a value,
            # and skips them when it holds None.
            if get_origin(hint) in (Union, UnionType):
                if getattr(self, field_name) is None:
                    continue
                hint = next(
                    (a for a in get_args(hint) if get_origin(a) is Annotated), hint
                )
            if get_origin(hint) is not Annotated:
                continue

            args = get_args(hint)
            type = args[0]
            metadata_args = args[1:]

            for validator in metadata_args:
                if not callable(validator):
                    continue

                current_value = getattr(self, field_name)

                try:
                    res = validator(current_value)
                    if res is not None:
                        setattr(self, field_name, res)
                except (ValueError, TypeError) as e:
                    raise InvalidFieldValue(
                        field_name=field_name,
                        field_type=type,
                        field_value=current_value,
                        holder_class=self.__class__,
                        msg=str(e),
                    ) from e

    # Hidden from type checkers so that subclasses can define their own
    # nested ``class Config(...)`` without ty flagging an invalid override.
    # ty rejects every base declaration it can see (a nested class, a
    # ``type[BaseConfig]`` or ``ClassVar`` annotation, ``Final``). Only
    # mashumaro reads ``Config``, and it does so at runtime.
    if not TYPE_CHECKING:
        Config = ConfigObjectConfig
