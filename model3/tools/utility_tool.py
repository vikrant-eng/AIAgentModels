"""
tools/utility_tool.py
---------------------
General-purpose string and data utility tool.

Supported actions
-----------------
repeat, pad_left, pad_right, strip, truncate, is_numeric,
is_alpha, join, sort_words, unique_words
"""

from __future__ import annotations

from typing import Any, Dict, List

from .base_tool import BaseTool, ToolError


class UtilityTool(BaseTool):
    name        = "utility"
    description = (
        "Provides general utility operations: repeating strings, padding, "
        "stripping whitespace, truncating, type checking, joining lists, "
        "sorting/deduplicating word lists."
    )
    actions = [
        "repeat", "pad_left", "pad_right", "strip",
        "truncate", "is_numeric", "is_alpha",
        "join", "sort_words", "unique_words",
    ]

    # ------------------------------------------------------------------

    def execute(self, action: str, args: List[Any], kwargs: Dict[str, Any]) -> str:
        self.validate_action(action)
        try:
            return self._dispatch(action, args, kwargs)
        except (IndexError, TypeError, ValueError) as exc:
            raise ToolError(f"UtilityTool error during '{action}': {exc}") from exc

    # ------------------------------------------------------------------

    def _get(self, args: List[Any], idx: int, key: str, default: Any = None) -> Any:
        if idx < len(args):
            return args[idx]
        return kwargs.get(key, default) if hasattr(self, "_kw") else default

    def _dispatch(self, action: str, args: List[Any], kwargs: Dict[str, Any]) -> str:
        text = str(args[0]) if args else str(kwargs.get("text", ""))

        if action == "repeat":
            n = int(args[1]) if len(args) > 1 else int(kwargs.get("n", 2))
            if n > 100:
                raise ToolError("repeat count exceeds safety limit of 100")
            return text * n

        if action == "pad_left":
            width = int(args[1]) if len(args) > 1 else int(kwargs.get("width", 10))
            char  = str(args[2]) if len(args) > 2 else str(kwargs.get("char", " "))
            return text.rjust(width, char[0] if char else " ")

        if action == "pad_right":
            width = int(args[1]) if len(args) > 1 else int(kwargs.get("width", 10))
            char  = str(args[2]) if len(args) > 2 else str(kwargs.get("char", " "))
            return text.ljust(width, char[0] if char else " ")

        if action == "strip":
            return text.strip()

        if action == "truncate":
            max_len = int(args[1]) if len(args) > 1 else int(kwargs.get("max_len", 50))
            suffix  = str(args[2]) if len(args) > 2 else str(kwargs.get("suffix", "..."))
            if len(text) <= max_len:
                return text
            return text[: max_len - len(suffix)] + suffix

        if action == "is_numeric":
            result = text.replace(".", "", 1).replace("-", "", 1).isnumeric()
            try:
                float(text)
                result = True
            except ValueError:
                result = False
            return "Yes, it is numeric." if result else "No, it is not numeric."

        if action == "is_alpha":
            result = text.replace(" ", "").isalpha()
            return "Yes, it is alphabetic." if result else "No, it is not purely alphabetic."

        if action == "join":
            sep   = str(args[1]) if len(args) > 1 else str(kwargs.get("separator", ", "))
            items = [str(a) for a in args[2:]] if len(args) > 2 else text.split()
            return sep.join(items)

        if action == "sort_words":
            words = text.split()
            return " ".join(sorted(words, key=str.lower))

        if action == "unique_words":
            seen: set = set()
            unique: List[str] = []
            for w in text.split():
                lw = w.lower()
                if lw not in seen:
                    seen.add(lw)
                    unique.append(w)
            return " ".join(unique)

        raise ToolError(f"Unknown action: {action}")
