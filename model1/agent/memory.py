"""
agent/memory.py
---------------
Short-term memory module for the agent.

Stores the last N interaction turns and provides
a formatted context string for LLM prompting.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional


@dataclass
class Turn:
    """Represents one complete interaction turn."""
    user_input:  str
    intent:      str
    tools_used:  List[str]
    plan:        List[Dict[str, Any]]
    tool_results: List[str]
    response:    str


class Memory:
    """
    Rolling short-term memory backed by a fixed-size deque.

    Parameters
    ----------
    window : int
        Maximum number of turns to retain.
    """

    def __init__(self, window: int = 10):
        self.window: int = window
        self._turns: Deque[Turn] = deque(maxlen=window)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add(
        self,
        user_input:   str,
        intent:       str,
        plan:         List[Dict[str, Any]],
        tool_results: List[str],
        response:     str,
        tools_used:   Optional[List[str]] = None,
    ) -> None:
        """Record a completed interaction turn."""
        turn = Turn(
            user_input   = user_input,
            intent       = intent,
            tools_used   = tools_used or [],
            plan         = plan,
            tool_results = tool_results,
            response     = response,
        )
        self._turns.append(turn)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_recent(self, n: Optional[int] = None) -> List[Turn]:
        """Return the n most recent turns (all if n is None)."""
        turns = list(self._turns)
        if n is not None:
            turns = turns[-n:]
        return turns

    def context_string(self, n: int = 5) -> str:
        """
        Build a formatted context string of the last n turns,
        suitable for prepending to an LLM prompt.
        """
        recent = self.get_recent(n)
        if not recent:
            return ""
        lines: List[str] = ["[Conversation History]"]
        for i, turn in enumerate(recent, 1):
            lines.append(f"Turn {i}:")
            lines.append(f"  User   : {turn.user_input}")
            lines.append(f"  Agent  : {turn.response}")
        return "\n".join(lines)

    def last_result(self) -> Optional[str]:
        """Return the most recent tool result string, or None."""
        if not self._turns:
            return None
        last = self._turns[-1]
        if last.tool_results:
            return last.tool_results[-1]
        return None

    def last_response(self) -> Optional[str]:
        if not self._turns:
            return None
        return self._turns[-1].response

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def clear(self) -> None:
        self._turns.clear()

    def __len__(self) -> int:
        return len(self._turns)

    def summary(self) -> Dict[str, Any]:
        """Compact serialisable summary for debugging."""
        return {
            "window":     self.window,
            "turns_kept": len(self._turns),
            "last_input": self._turns[-1].user_input if self._turns else None,
        }
