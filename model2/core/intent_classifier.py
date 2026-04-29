"""
core/intent_classifier.py
-------------------------
Rule-based + weighted-keyword intent classifier.

Intent categories
-----------------
TASK  : user wants to use one or more tools (math, datetime, text, etc.)
CHAT  : conversational exchange — answered by the LLM

The classifier returns an IntentResult with:
  - intent   : "task" | "chat"
  - tools    : ordered list of likely tool names
  - confidence : 0.0–1.0
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Intent data-class
# ---------------------------------------------------------------------------

@dataclass
class IntentResult:
    intent:     str              # "task" | "chat"
    tools:      List[str]        # ranked candidate tools
    confidence: float            # [0, 1]
    raw_scores: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Keyword taxonomy
# ---------------------------------------------------------------------------

_TOOL_KEYWORDS: Dict[str, List[str]] = {
    "math": [
        "add", "plus", "sum", "subtract", "minus", "multiply", "times",
        "divide", "division", "split", "product", "calculate", "compute",
        "math", "arithmetic", "power", "squared", "cubed", "sqrt",
        "square root", "factorial", "modulo", "remainder", "percent",
        r"\d+\s*[\+\-\*\/\^]\s*\d+",   # inline expressions
    ],
    "datetime": [
        "date", "time", "today", "now", "current time", "what day",
        "day of week", "monday", "tuesday", "wednesday", "thursday",
        "friday", "saturday", "sunday", "year", "month", "timestamp",
        "how many days", "days between", "schedule",
    ],
    "text": [
        "summarize", "summary", "echo", "count words", "word count",
        "character count", "char count", "uppercase", "lowercase",
        "capitalize", "title case", "reverse", "contains", "find",
        "replace", "split", "text",
    ],
    "utility": [
        "repeat", "pad", "strip", "truncate", "numeric", "is number",
        "alphabetic", "join", "sort words", "unique words", "deduplicate",
        "utility",
    ],
}

# Patterns that strongly signal "task" intent regardless of tool
_TASK_TRIGGERS = [
    r"\b(calculate|compute|find out|tell me|give me|show me|what is|whats|what's)\b",
    r"\b(add|subtract|multiply|divide|convert)\b",
    r"\b(date|time|today|now|current)\b",
    r"\d+",                    # any digit implies computation likely
]

_CHAT_SIGNALS = [
    r"\b(hi|hello|hey|howdy|greetings|thanks|thank you|bye|goodbye|how are you)\b",
    r"\b(who are you|what are you|can you|help me understand|explain|tell me about)\b",
    r"\?$",                    # questions that end with ?  — may be either
]


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class IntentClassifier:
    """
    Lightweight deterministic intent classifier.

    Algorithm
    ---------
    1. For each tool, count weighted keyword hits in the user input.
    2. Sum task trigger signals.
    3. If total task score > threshold → "task"; else → "chat".
    """

    def __init__(self, threshold: float = 0.3):
        self.threshold = threshold
        # Precompile tool patterns
        self._tool_patterns: Dict[str, List[re.Pattern]] = {}
        for tool, kws in _TOOL_KEYWORDS.items():
            self._tool_patterns[tool] = [
                re.compile(kw, re.IGNORECASE) for kw in kws
            ]
        self._task_patterns = [
            re.compile(p, re.IGNORECASE) for p in _TASK_TRIGGERS
        ]
        self._chat_patterns = [
            re.compile(p, re.IGNORECASE) for p in _CHAT_SIGNALS
        ]

    # ------------------------------------------------------------------

    def classify(self, text: str) -> IntentResult:
        """Classify a user utterance and return an IntentResult."""
        text_clean = text.strip()

        # --- Per-tool scores ---
        raw: Dict[str, float] = {}
        for tool, patterns in self._tool_patterns.items():
            score = 0.0
            for pat in patterns:
                matches = pat.findall(text_clean)
                score  += len(matches)
            raw[tool] = score

        total_tool_score = sum(raw.values())

        # --- Global task signal ---
        task_bonus = sum(
            len(p.findall(text_clean)) for p in self._task_patterns
        ) * 0.5

        # --- Chat penalty ---
        chat_signal = sum(
            len(p.findall(text_clean)) for p in self._chat_patterns
        )

        # Normalise to [0, 1]
        max_possible = max(total_tool_score + task_bonus, 1.0)
        confidence   = min((total_tool_score + task_bonus) / max_possible, 1.0)

        # Reduce confidence when strong chat signals present with no tools
        if chat_signal > 0 and total_tool_score == 0:
            confidence *= 0.2

        # Rank tools by score
        ranked_tools: List[str] = [
            tool for tool, _ in sorted(raw.items(), key=lambda kv: kv[1], reverse=True)
            if raw[tool] > 0
        ]

        intent = "task" if confidence >= self.threshold and ranked_tools else "chat"

        return IntentResult(
            intent     = intent,
            tools      = ranked_tools,
            confidence = round(confidence, 3),
            raw_scores = {k: round(v, 2) for k, v in raw.items()},
        )
