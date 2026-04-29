"""
tools/text_tool.py
------------------
Text manipulation tool.

Supported actions
-----------------
echo, summarize, word_count, char_count, uppercase, lowercase,
title_case, reverse, contains, replace, split
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from .base_tool import BaseTool, ToolError


class TextTool(BaseTool):
    name        = "text"
    description = (
        "Performs text processing tasks: echoing, summarizing (extractive), "
        "word/character counting, case conversion, reversal, substring search, "
        "find-and-replace, and splitting."
    )
    actions = [
        "echo", "summarize", "word_count", "char_count",
        "uppercase", "lowercase", "title_case",
        "reverse", "contains", "replace", "split",
    ]

    # ------------------------------------------------------------------

    def execute(self, action: str, args: List[Any], kwargs: Dict[str, Any]) -> str:
        self.validate_action(action)
        try:
            return self._dispatch(action, args, kwargs)
        except (IndexError, TypeError, ValueError) as exc:
            raise ToolError(f"TextTool error during '{action}': {exc}") from exc

    # ------------------------------------------------------------------

    def _get_text(self, args: List[Any], kwargs: Dict[str, Any]) -> str:
        if args:
            return str(args[0])
        if "text" in kwargs:
            return str(kwargs["text"])
        raise ToolError("No text argument provided")

    def _dispatch(self, action: str, args: List[Any], kwargs: Dict[str, Any]) -> str:

        if action == "echo":
            return self._get_text(args, kwargs)

        if action == "word_count":
            text  = self._get_text(args, kwargs)
            words = re.findall(r"\b\w+\b", text)
            return f"{len(words)} words"

        if action == "char_count":
            text = self._get_text(args, kwargs)
            return f"{len(text)} characters"

        if action == "uppercase":
            return self._get_text(args, kwargs).upper()

        if action == "lowercase":
            return self._get_text(args, kwargs).lower()

        if action == "title_case":
            return self._get_text(args, kwargs).title()

        if action == "reverse":
            return self._get_text(args, kwargs)[::-1]

        if action == "contains":
            text    = self._get_text(args, kwargs)
            sub     = str(args[1]) if len(args) > 1 else kwargs.get("substring", "")
            result  = sub.lower() in text.lower()
            return f"Yes, '{sub}' is in the text." if result else f"No, '{sub}' is not in the text."

        if action == "replace":
            text = self._get_text(args, kwargs)
            if len(args) < 3:
                raise ToolError("replace requires: text, find, replacement")
            find    = str(args[1])
            replace = str(args[2])
            return text.replace(find, replace)

        if action == "split":
            text = self._get_text(args, kwargs)
            sep  = str(args[1]) if len(args) > 1 else kwargs.get("separator", " ")
            parts = text.split(sep)
            return " | ".join(f"'{p}'" for p in parts)

        if action == "summarize":
            return self._extractive_summarize(self._get_text(args, kwargs))

        raise ToolError(f"Unknown action: {action}")

    # ------------------------------------------------------------------

    @staticmethod
    def _extractive_summarize(text: str, n_sentences: int = 2) -> str:
        """
        Extractive summarizer: scores sentences by word frequency and
        returns the top-n highest scoring sentences in original order.
        """
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        if len(sentences) <= n_sentences:
            return text.strip()

        # Word frequency map
        words = re.findall(r"\b\w+\b", text.lower())
        freq: Dict[str, int] = {}
        for w in words:
            freq[w] = freq.get(w, 0) + 1

        # Score each sentence
        scores: List[float] = []
        for sent in sentences:
            sent_words = re.findall(r"\b\w+\b", sent.lower())
            score = sum(freq.get(w, 0) for w in sent_words)
            scores.append(score / max(len(sent_words), 1))

        # Pick top-n indices and preserve order
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top_idx = sorted(ranked[:n_sentences])
        return " ".join(sentences[i] for i in top_idx)
