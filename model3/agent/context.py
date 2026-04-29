"""
agent/context.py
----------------
Thread-safe shared execution context for the DAG scheduler.

Holds resolved step outputs so dependent steps can reference them by output-ID.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, Iterator, List, Optional


class ExecutionContext:
    """
    Thread-safe key-value store for step outputs.

    Usage
    -----
        ctx = ExecutionContext()
        ctx.set("r1", "15.0")          # after step s1 produces r1
        val = ctx.get("r1")            # "15.0"
        # Substitute references in args:
        args = ctx.resolve_args(["r1", 42])   # ["15.0", 42]
    """

    def __init__(self, initial: Optional[Dict[str, Any]] = None):
        self._data: Dict[str, Any] = dict(initial or {})
        self._lock = threading.Lock()

    # ── Write ─────────────────────────────────────────────────────────────

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value

    def update(self, mapping: Dict[str, Any]) -> None:
        with self._lock:
            self._data.update(mapping)

    # ── Read ──────────────────────────────────────────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def has(self, key: str) -> bool:
        with self._lock:
            return key in self._data

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._data)

    # ── Dependency resolution ─────────────────────────────────────────────

    def resolve_args(self, args: List[Any]) -> List[Any]:
        """
        Replace any arg that is a string matching a stored output-ID
        with its resolved value.  Non-matching args are passed through.
        """
        resolved = []
        for arg in args:
            key = str(arg)
            with self._lock:
                if key in self._data:
                    resolved.append(self._data[key])
                else:
                    resolved.append(arg)
        return resolved

    # ── Utility ───────────────────────────────────────────────────────────

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def keys(self) -> List[str]:
        with self._lock:
            return list(self._data.keys())

    def items(self) -> List[tuple]:
        with self._lock:
            return list(self._data.items())

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __repr__(self) -> str:
        with self._lock:
            return f"ExecutionContext({self._data!r})"
