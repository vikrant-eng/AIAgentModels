"""
agent/tool_selector.py
----------------------
Validates and resolves tool + action combinations against the live registry.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from tools.base_tool import BaseTool, ToolError


class ToolSelector:
    """
    Validates a plan step against the tool registry.

    Parameters
    ----------
    registry : dict[str, BaseTool]
        Mapping of tool name → tool instance.
    """

    def __init__(self, registry: Dict[str, BaseTool]):
        self.registry = registry

    # ------------------------------------------------------------------

    def validate_step(self, step: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Check that a plan step references a real, available tool + action.

        Returns
        -------
        (True, "")           on success
        (False, reason_str)  on failure
        """
        tool_name  = step.get("tool", "")
        action     = step.get("action", "")

        if not tool_name:
            return False, "Step has no 'tool' key."

        tool = self.registry.get(tool_name)
        if tool is None:
            available = list(self.registry.keys())
            return False, (
                f"Tool '{tool_name}' not found in registry. "
                f"Available: {available}"
            )

        if action not in tool.actions:
            return False, (
                f"Action '{action}' not supported by tool '{tool_name}'. "
                f"Supported: {tool.actions}"
            )

        return True, ""

    def get_tool(self, name: str) -> Optional[BaseTool]:
        """Return tool instance or None."""
        return self.registry.get(name)

    def list_tools(self) -> List[str]:
        return list(self.registry.keys())

    def describe(self) -> str:
        lines = ["Available tools:"]
        for name, tool in self.registry.items():
            lines.append(f"  {name:12s} — {tool.description[:70]}")
        return "\n".join(lines)
