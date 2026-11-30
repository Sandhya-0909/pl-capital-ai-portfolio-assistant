"""Tool abstractions shared by the SQL and exposure tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ToolResult:
    """Structured result returned by every tool.

    Attributes:
        tool: name of the tool that produced the result.
        ok: whether the tool completed successfully.
        columns: ordered column names (for tabular results).
        rows: list of rows, each a list of native values.
        row_count: number of rows returned (after any cap).
        sql: the executed SQL, when applicable.
        message: short human-readable summary.
        error: error message when ``ok`` is False.
        truncated: True if more rows existed than the enforced cap.
    """

    tool: str
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    sql: str | None = None
    message: str = ""
    error: str | None = None
    truncated: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def single_value(self) -> Any:
        """Return the first cell of a single-row/single-column result."""
        if self.rows and self.rows[0]:
            return self.rows[0][0]
        return None


class Tool(ABC):
    """Base class for agent-callable tools."""

    name: str = "tool"
    description: str = ""

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult:
        """Execute the tool and return a ``ToolResult``."""

    def parameters_schema(self) -> dict[str, Any]:
        """JSON-schema-like description of the tool parameters."""
        return {"type": "object", "properties": {}, "required": []}

    def spec(self) -> dict[str, Any]:
        """Return the tool name, description and parameter schema."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters_schema(),
        }
