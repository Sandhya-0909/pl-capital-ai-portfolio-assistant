"""Tool registry: the single source of truth for agent-callable tools."""

from __future__ import annotations

from typing import Any

from src.tools.base import Tool
from src.tools.exposure_tool import ExposureTool
from src.tools.sql_tool import SQLTool

# Tool name -> class. Names match the ground-truth tool identifiers.
TOOL_CLASSES: dict[str, type[Tool]] = {
    "sql_query": SQLTool,
    "sector_exposure": ExposureTool,
}


def default_tools() -> dict[str, Tool]:
    """Instantiate the default tool set."""
    return {name: cls() for name, cls in TOOL_CLASSES.items()}


def gemini_function_declarations(
    tools: dict[str, Tool] | None = None,
) -> list[dict[str, Any]]:
    """Build Gemini function-calling declarations from the tool specs."""
    tools = tools or default_tools()
    declarations: list[dict[str, Any]] = []
    for tool in tools.values():
        spec = tool.spec()
        declarations.append(
            {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["parameters"],
            }
        )
    return declarations
