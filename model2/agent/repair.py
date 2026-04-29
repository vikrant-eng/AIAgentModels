"""
agent/repair.py
---------------
Self-correction layer.

When a step fails, the Repair module:
1. Captures the structured error.
2. Applies rule-based corrections (type coercion, arg fixup).
3. If still failing after max_retries → marks step as skipped.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from tools.base_tool import ToolError

logger = logging.getLogger(__name__)


class RepairError(Exception):
    """Raised when a step cannot be repaired within the retry budget."""


class Repairer:
    """
    Automatic step self-correction with configurable retry budget.

    Parameters
    ----------
    max_retries : int
        How many correction attempts per step before giving up.
    """

    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries

    # ──────────────────────────────────────────────────────────────────────
    # Public
    # ──────────────────────────────────────────────────────────────────────

    def attempt(
        self,
        step:    Dict[str, Any],
        execute: Any,           # callable(step) → str
        error:   Optional[str] = None,
    ) -> str:
        """
        Try to execute *step*, repairing on failure.

        Parameters
        ----------
        step    : plan step dict
        execute : callable that executes one step; raises Exception on failure
        error   : initial error message (if already failed once)

        Returns
        -------
        Result string on success.
        Raises RepairError if all retries exhausted.
        """
        last_error = error
        current    = dict(step)

        for attempt in range(1, self.max_retries + 1):
            try:
                if attempt > 1:
                    current = self._repair_step(current, last_error)
                    logger.info(
                        "[repair] Attempt %d for step %s — %s",
                        attempt, current.get("id", "?"), current,
                    )
                result = execute(current)
                if attempt > 1:
                    logger.info("[repair] Step %s recovered on attempt %d.", current.get("id"), attempt)
                return result

            except Exception as exc:
                last_error = str(exc)
                logger.warning(
                    "[repair] Step %s attempt %d failed: %s",
                    current.get("id", "?"), attempt, exc,
                )

        raise RepairError(
            f"Step '{step.get('id','?')}' [{step.get('tool')}.{step.get('action')}] "
            f"failed after {self.max_retries} repair attempts. "
            f"Last error: {last_error}"
        )

    # ──────────────────────────────────────────────────────────────────────
    # Correction rules
    # ──────────────────────────────────────────────────────────────────────

    def _repair_step(
        self, step: Dict[str, Any], error: Optional[str]
    ) -> Dict[str, Any]:
        """Apply heuristic corrections based on the error message."""
        fixed = dict(step)
        args  = list(fixed.get("args", []))
        tool  = fixed.get("tool", "")
        action = fixed.get("action", "")
        err   = (error or "").lower()

        # ── Numeric coercion ──────────────────────────────────────────────
        if "invalid" in err or "type" in err or "argument" in err:
            args = self._coerce_numeric(args, tool)

        # ── Division by zero ──────────────────────────────────────────────
        if "zero" in err and action == "divide":
            if len(args) >= 2 and self._to_float(args[1]) == 0.0:
                args[1] = 1   # replace 0 divisor with 1
                logger.info("[repair] Replaced zero divisor with 1.")

        # ── Too few arguments ─────────────────────────────────────────────
        if ("require" in err or "at least" in err) and len(args) < 2:
            args = args + [0] * (2 - len(args))
            logger.info("[repair] Padded missing args with zeros: %s", args)

        # ── Negative sqrt ─────────────────────────────────────────────────
        if "negative" in err and action == "sqrt":
            args = [abs(self._to_float(a)) for a in args]
            logger.info("[repair] Converted sqrt arg to absolute value.")

        # ── Factorial overflow ────────────────────────────────────────────
        if "too large" in err and action == "factorial":
            args = [min(int(self._to_float(a)), 15) for a in args]
            logger.info("[repair] Capped factorial arg to 15.")

        # ── String args for math tools ────────────────────────────────────
        if tool == "math":
            args = self._coerce_numeric(args, tool)

        fixed["args"] = args
        return fixed

    @staticmethod
    def _coerce_numeric(args: List[Any], tool: str) -> List[Any]:
        """Try to parse every arg as float; extract first number from strings."""
        result = []
        for a in args:
            try:
                result.append(float(a))
            except (TypeError, ValueError):
                nums = re.findall(r"-?\d+(?:\.\d+)?", str(a))
                result.append(float(nums[0]) if nums else 0.0)
        return result

    @staticmethod
    def _to_float(val: Any) -> float:
        try:
            return float(val)
        except (TypeError, ValueError):
            return 0.0

    # ──────────────────────────────────────────────────────────────────────
    # Error report builder
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def build_error_report(step: Dict[str, Any], error: str) -> Dict[str, Any]:
        return {
            "intent":      "repair",
            "failed_step": step,
            "error":       error,
        }
