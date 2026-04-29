"""
agent/executor.py
-----------------
Safe, sandboxed plan execution layer.

Rules
-----
- NEVER calls eval() or exec()
- NEVER spawns OS processes
- NEVER touches the file system
- Routes every step through tool.execute() only
- Validates each step before execution
- Captures and returns all results
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from tools.base_tool import ToolError
from .tool_selector import ToolSelector


class ExecutionError(Exception):
    """Raised when a plan step fails to execute."""


class Executor:
    """
    Executes a validated plan step-by-step.

    Parameters
    ----------
    selector : ToolSelector
        Used to look up and validate each tool.
    """

    def __init__(self, selector: ToolSelector):
        self.selector = selector

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_plan(
        self,
        plan: List[Dict[str, Any]],
    ) -> List[Tuple[Dict[str, Any], str]]:
        """
        Execute all steps in the plan sequentially.

        Parameters
        ----------
        plan : list of step dicts produced by Planner

        Returns
        -------
        List of (step, result_string) tuples.
        Raises ExecutionError if a step cannot be validated or executed.
        """
        results: List[Tuple[Dict[str, Any], str]] = []

        for i, step in enumerate(plan, start=1):
            # --- Validate ---
            ok, reason = self.selector.validate_step(step)
            if not ok:
                raise ExecutionError(
                    f"Step {i} validation failed: {reason}"
                )

            # --- Execute ---
            result = self._execute_step(step, i)
            results.append((step, result))

        return results

    # ------------------------------------------------------------------

    def _execute_step(self, step: Dict[str, Any], step_num: int) -> str:
        """Execute a single validated step and return its string result."""
        tool_name = step["tool"]
        action    = step["action"]
        args      = step.get("args", [])
        kwargs    = step.get("kwargs", {})

        tool = self.selector.get_tool(tool_name)
        if tool is None:
            raise ExecutionError(f"Step {step_num}: tool '{tool_name}' missing from registry.")

        try:
            result = tool.execute(action=action, args=args, kwargs=kwargs)
            return str(result)
        except ToolError as exc:
            raise ExecutionError(
                f"Step {step_num} [{tool_name}.{action}] failed: {exc}"
            ) from exc
        except Exception as exc:
            # Catch-all — never let raw exceptions bubble out of the tool boundary
            raise ExecutionError(
                f"Step {step_num} [{tool_name}.{action}] unexpected error: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @staticmethod
    def format_results(
        results: List[Tuple[Dict[str, Any], str]],
    ) -> str:
        """
        Build a human-readable summary of all execution results.
        Used by the response generator.
        """
        if not results:
            return "No results."

        parts: List[str] = []
        for step, result in results:
            tool   = step["tool"]
            action = step["action"]
            args   = step.get("args", [])
            label  = f"{tool}.{action}"
            if args:
                label += f"({', '.join(str(a) for a in args)})"
            parts.append(f"{label} → {result}")

        return "\n".join(parts)
