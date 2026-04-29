"""
agent/planner.py
----------------
Multi-step task planner.

Given a user utterance and a list of candidate tools, the planner produces
an ordered list of plan steps, each of the form:

    {
        "tool":   "<tool_name>",
        "action": "<action_name>",
        "args":   [...],
        "kwargs": {}
    }

Strategy
--------
1. Sentence-split the input.
2. Score each sentence against per-tool action keywords.
3. Extract numeric / string arguments from the matched segment.
4. Enforce the safety cap from AgentConfig.max_plan_steps.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Action keyword map  {tool → {action → [trigger_patterns]}}
# ---------------------------------------------------------------------------

_ACTION_MAP: Dict[str, Dict[str, List[str]]] = {
    "math": {
        "add":        [r"add", r"plus", r"sum", r"\+"],
        "subtract":   [r"subtract", r"minus", r"less", r"\-"],
        "multiply":   [r"multipl", r"times", r"\*", r"product"],
        "divide":     [r"divid", r"split", r"\/", r"quotient"],
        "power":      [r"power", r"exponent", r"\^", r"squared", r"cubed"],
        "sqrt":       [r"square root", r"sqrt", r"√"],
        "factorial":  [r"factorial", r"!"],
        "modulo":     [r"modulo", r"remainder", r"\bmod\b"],
        "abs":        [r"\babs\b", r"absolute"],
        "round":      [r"\bround\b"],
        "calculate":  [r"calculat", r"comput", r"evaluat", r"expression"],
    },
    "datetime": {
        "date":        [r"\bdate\b", r"today"],
        "time":        [r"\btime\b", r"clock"],
        "datetime":    [r"date and time", r"datetime", r"right now"],
        "day_of_week": [r"day of week", r"what day", r"which day"],
        "timestamp":   [r"timestamp", r"unix", r"epoch"],
        "diff_days":   [r"days between", r"how many days", r"difference.*day"],
        "format":      [r"format.*date", r"date.*format"],
    },
    "text": {
        "summarize":   [r"summar", r"brief", r"tldr", r"shorten"],
        "echo":        [r"\becho\b", r"repeat back", r"say back"],
        "word_count":  [r"word count", r"count words", r"how many words"],
        "char_count":  [r"char(acter)? count", r"how many char", r"length"],
        "uppercase":   [r"upper\s?case", r"capitalize all", r"all caps"],
        "lowercase":   [r"lower\s?case"],
        "title_case":  [r"title\s?case"],
        "reverse":     [r"revers"],
        "contains":    [r"contain", r"\bfind\b", r"search.*text"],
        "replace":     [r"replac"],
        "split":       [r"\bsplit\b"],
    },
    "utility": {
        "repeat":      [r"\brepeat\b"],
        "pad_left":    [r"pad.*left", r"left.*pad"],
        "pad_right":   [r"pad.*right", r"right.*pad"],
        "strip":       [r"\bstrip\b", r"trim"],
        "truncate":    [r"truncat"],
        "is_numeric":  [r"is.*number", r"numeric"],
        "is_alpha":    [r"is.*alpha", r"alphabetic"],
        "join":        [r"\bjoin\b"],
        "sort_words":  [r"sort.*word", r"word.*sort"],
        "unique_words":[r"unique.*word", r"deduplic"],
    },
}

# Regex to extract numbers from text
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

# Phrases that join two sub-tasks
_CONJUNCTIONS = re.compile(
    r"\b(then|and then|after that|also|additionally|next|followed by)\b",
    re.IGNORECASE,
)


class Planner:
    """
    Parses a user utterance into a structured execution plan.

    Parameters
    ----------
    max_steps : int
        Hard cap on plan steps (safety limit).
    """

    def __init__(self, max_steps: int = 8):
        self.max_steps = max_steps
        # Precompile all action patterns
        self._compiled: Dict[str, Dict[str, List[re.Pattern]]] = {}
        for tool, actions in _ACTION_MAP.items():
            self._compiled[tool] = {}
            for action, patterns in actions.items():
                self._compiled[tool][action] = [
                    re.compile(p, re.IGNORECASE) for p in patterns
                ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(
        self,
        user_input: str,
        candidate_tools: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Build an execution plan from user input.

        Returns
        -------
        List of step dicts:
            [{"tool": str, "action": str, "args": list, "kwargs": dict}, ...]
        """
        # Split input into sub-clauses
        segments = self._segment(user_input)

        steps: List[Dict[str, Any]] = []
        for seg in segments:
            step = self._match_segment(seg, candidate_tools)
            if step:
                steps.append(step)
            if len(steps) >= self.max_steps:
                break

        return steps

    # ------------------------------------------------------------------
    # Segmentation
    # ------------------------------------------------------------------

    def _segment(self, text: str) -> List[str]:
        """Split text on conjunction boundaries."""
        parts = _CONJUNCTIONS.split(text)
        # _CONJUNCTIONS.split includes the match groups; filter them out
        segments: List[str] = []
        for part in parts:
            stripped = part.strip()
            if stripped and not _CONJUNCTIONS.fullmatch(stripped):
                segments.append(stripped)
        return segments if segments else [text.strip()]

    # ------------------------------------------------------------------
    # Step matching
    # ------------------------------------------------------------------

    def _match_segment(
        self,
        segment: str,
        candidate_tools: List[str],
    ) -> Optional[Dict[str, Any]]:
        """Return the best-matching step for a single segment, or None."""
        best_score  = 0
        best_step: Optional[Dict[str, Any]] = None

        # Prioritise candidate_tools order (already ranked by intent classifier)
        search_order = candidate_tools + [
            t for t in _ACTION_MAP if t not in candidate_tools
        ]

        for tool in search_order:
            if tool not in self._compiled:
                continue
            for action, patterns in self._compiled[tool].items():
                score = sum(
                    len(pat.findall(segment)) for pat in patterns
                )
                if score > best_score:
                    best_score = score
                    args = self._extract_args(segment, tool, action)
                    best_step = {
                        "tool":   tool,
                        "action": action,
                        "args":   args,
                        "kwargs": {},
                    }

        return best_step if best_score > 0 else None

    # ------------------------------------------------------------------
    # Argument extraction
    # ------------------------------------------------------------------

    def _extract_args(
        self,
        segment: str,
        tool:    str,
        action:  str,
    ) -> List[Any]:
        """Heuristically extract arguments from the segment text."""

        # Math tools: extract numbers
        if tool == "math":
            nums = [float(n) if "." in n else int(n)
                    for n in _NUM_RE.findall(segment)]
            # For calculate: wrap as string expression if looks like expression
            if action == "calculate":
                expr_match = re.search(r"[\d\s\+\-\*\/\^\(\)\.]+", segment)
                if expr_match:
                    return [expr_match.group().strip()]
            return nums

        # datetime diff_days: look for YYYY-MM-DD patterns
        if tool == "datetime" and action == "diff_days":
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", segment)
            return dates

        # Text / utility: extract quoted strings or rest of segment
        if tool in ("text", "utility"):
            quoted = re.findall(r'"([^"]*)"', segment)
            if quoted:
                return quoted
            # Fall back: pass the whole segment as the text argument
            cleaned = re.sub(
                r"\b(summarize|echo|reverse|uppercase|lowercase|"
                r"word count|count words|repeat|truncate|strip|"
                r"sort words|unique words|join)\b",
                "",
                segment,
                flags=re.IGNORECASE,
            ).strip(" ,.")
            return [cleaned] if cleaned else []

        return []
