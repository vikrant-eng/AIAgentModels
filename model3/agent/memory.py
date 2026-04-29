"""
agent/memory.py  (v2)
---------------------
Two-tier memory:
  • Short-term  – rolling deque in RAM
  • Long-term   – JSON file on disk  (save / retrieve / search)
"""
from __future__ import annotations
import json, os, time
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Any, Deque, Dict, List, Optional


@dataclass
class Turn:
    user_input:   str
    intent:       str
    plan:         List[Dict[str, Any]]
    tool_results: List[str]
    response:     str
    tools_used:   List[str] = field(default_factory=list)
    timestamp:    float     = field(default_factory=time.time)


class Memory:
    def __init__(self, window: int = 20, db_path: str = "memory/agent_memory.json"):
        self.window    = window
        self.db_path   = db_path
        self._turns: Deque[Turn] = deque(maxlen=window)
        self._long_term: Dict[str, Any] = {}
        self._load_long_term()

    # ── short-term ────────────────────────────────────────────────────────
    def add(self, user_input, intent, plan, tool_results, response, tools_used=None):
        t = Turn(user_input=user_input, intent=intent, plan=plan,
                 tool_results=tool_results, response=response,
                 tools_used=tools_used or [])
        self._turns.append(t)
        # mirror to long-term
        self._long_term.setdefault("turns", []).append(asdict(t))
        self._save_long_term()

    def get_recent(self, n: Optional[int] = None) -> List[Turn]:
        turns = list(self._turns)
        return turns[-n:] if n else turns

    def last_result(self) -> Optional[str]:
        if not self._turns: return None
        tr = self._turns[-1].tool_results
        return tr[-1] if tr else None

    def last_response(self) -> Optional[str]:
        return self._turns[-1].response if self._turns else None

    def context_string(self, n: int = 5) -> str:
        recent = self.get_recent(n)
        if not recent: return ""
        lines = ["[History]"]
        for i, t in enumerate(recent, 1):
            lines += [f"  User : {t.user_input}", f"  Agent: {t.response}"]
        return "\n".join(lines)

    def clear(self):
        self._turns.clear()

    # ── long-term API ─────────────────────────────────────────────────────
    def save(self, key: str, value: Any) -> None:
        self._long_term[key] = {"value": value, "ts": time.time()}
        self._save_long_term()

    def retrieve(self, key: str) -> Optional[Any]:
        entry = self._long_term.get(key)
        return entry["value"] if entry else None

    def search(self, query: str) -> List[Dict[str, Any]]:
        """Return long-term turns whose user_input contains query (case-insensitive)."""
        q = query.lower()
        results = []
        for t in self._long_term.get("turns", []):
            if q in t.get("user_input", "").lower():
                results.append(t)
        return results[-5:]   # return last 5 matches

    # ── persistence ───────────────────────────────────────────────────────
    def _save_long_term(self):
        try:
            os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
            with open(self.db_path, "w") as f:
                json.dump(self._long_term, f, indent=2, default=str)
        except Exception:
            pass

    def _load_long_term(self):
        try:
            with open(self.db_path) as f:
                self._long_term = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self._long_term = {}

    def __len__(self): return len(self._turns)

    def summary(self):
        return {"window": self.window, "turns": len(self._turns),
                "long_term_keys": len(self._long_term)}
