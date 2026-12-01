"""Base model for engine data.

Like `atlas.schemas.StrictModel` it forbids unknown fields, but it keeps strings exactly
as given: file contents, tool output and model text must not lose their leading or
trailing whitespace (`StrictModel` strips it).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class EngineModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


__all__ = ["EngineModel"]
