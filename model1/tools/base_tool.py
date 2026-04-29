"""
tools/base_tool.py
------------------
Abstract base class that every tool must implement.
Enforces a consistent interface across the tool registry.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseTool(ABC):
    """
    Contract for all agent tools.

    Attributes
    ----------
    name        : unique machine-readable identifier  (e.g. "math")
    description : human-readable purpose used for tool selection
    actions     : list of action strings this tool supports
    """

    name:        str = ""
    description: str = ""
    actions:     List[str] = []

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    @abstractmethod
    def execute(self, action: str, args: List[Any], kwargs: Dict[str, Any]) -> str:
        """
        Execute an action and return a string result.

        Parameters
        ----------
        action : action name (must be in self.actions)
        args   : positional arguments for the action
        kwargs : keyword arguments for the action

        Returns
        -------
        Human-readable string result.
        Raises ToolError on invalid action or argument errors.
        """

    def validate_action(self, action: str) -> None:
        """Raise ToolError if action is not registered."""
        if action not in self.actions:
            raise ToolError(
                f"Tool '{self.name}' does not support action '{action}'. "
                f"Available: {self.actions}"
            )

    def __repr__(self) -> str:
        return f"<Tool name={self.name!r} actions={self.actions}>"


# ---------------------------------------------------------------------------
# Typed exception
# ---------------------------------------------------------------------------

class ToolError(Exception):
    """Raised when a tool receives an invalid action or arguments."""
