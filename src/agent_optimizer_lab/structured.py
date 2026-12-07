"""Bounded declarative object contracts; no code, references or schema execution."""

import math
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from agent_optimizer_lab.contracts import JsonValue
from agent_optimizer_lab.research import PublicId, ResearchModel


class ObjectField(ResearchModel):
    name: PublicId
    kind: Literal["string", "integer", "number", "boolean"]
    choices: tuple[Annotated[str, Field(max_length=1024)], ...] = Field(
        default=(), max_length=64
    )

    @model_validator(mode="after")
    def _choices(self) -> Self:
        if self.choices and (
            self.kind != "string" or len(set(self.choices)) != len(self.choices)
        ):
            raise ValueError("distinct choices apply only to string fields")
        return self

    def accepts(self, value: JsonValue) -> bool:
        if self.kind == "string":
            return (
                isinstance(value, str)
                and len(value) <= 32768
                and (not self.choices or value in self.choices)
            )
        if self.kind == "boolean":
            return type(value) is bool
        if self.kind == "integer":
            return type(value) is int and abs(value) <= 2**53 - 1
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and -1e308 <= value <= 1e308
            and math.isfinite(value)
        )


class ObjectSchema(ResearchModel):
    """Required scalar fields only; additional properties are always forbidden."""

    fields: tuple[ObjectField, ...] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len({field.name for field in self.fields}) != len(self.fields):
            raise ValueError("schema field names must be distinct")
        return self

    def accepts(self, value: JsonValue) -> bool:
        return (
            isinstance(value, dict)
            and set(value) == {field.name for field in self.fields}
            and all(field.accepts(value[field.name]) for field in self.fields)
        )

    def narrows(self, parent: "ObjectSchema") -> bool:
        """True when every object this schema accepts is accepted by ``parent``.

        The fields, their order and kinds must match. A field may only add or
        shrink a non-empty set of string choices.
        """
        return len(self.fields) == len(parent.fields) and all(
            mine.name == theirs.name
            and mine.kind == theirs.kind
            and (
                not theirs.choices
                or (bool(mine.choices) and set(mine.choices) <= set(theirs.choices))
            )
            for mine, theirs in zip(self.fields, parent.fields, strict=True)
        )

    def json_schema(self) -> dict[str, object]:
        properties: dict[str, object] = {}
        for field in self.fields:
            rule: dict[str, object] = {"type": field.kind}
            if field.choices:
                rule["enum"] = list(field.choices)
            properties[field.name] = rule
        return {
            "type": "object",
            "properties": properties,
            "required": [field.name for field in self.fields],
            "additionalProperties": False,
        }
