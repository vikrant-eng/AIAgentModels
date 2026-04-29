"""
agent/loop.py
-------------
Autonomous goal-based agent loop.

Execution model
---------------
for iteration in range(max_iterations):
    plan   = planner(input, memory)
    result = executor(plan)
    memory.store(result)
    if goal_completed(result):
        break

Supports simple goal decomposition for open-ended requests like
"plan my day", "do multiple things", etc.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


GoalStatus = str   # "pending" | "in_progress" | "completed" | "failed"


class Goal:
    """Represents a high-level user goal."""

    def __init__(self, description: str, tasks: List[str]):
        self.description = description
        self.tasks       = list(tasks)
        self.results:    List[str] = []
        self.status:     GoalStatus = "pending"

    def is_complete(self) -> bool:
        return len(self.results) >= len(self.tasks)

    def next_task(self) -> Optional[str]:
        idx = len(self.results)
        return self.tasks[idx] if idx < len(self.tasks) else None

    def record(self, result: str):
        self.results.append(result)
        self.status = "completed" if self.is_complete() else "in_progress"

    def summary(self) -> str:
        lines = [f"Goal: {self.description}"]
        for i, (task, res) in enumerate(zip(self.tasks, self.results), 1):
            lines.append(f"  [{i}] {task} → {res}")
        if not self.is_complete():
            remaining = self.tasks[len(self.results):]
            lines.append(f"  Pending: {remaining}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Goal decomposer
# ─────────────────────────────────────────────────────────────────────────────

_GOAL_TEMPLATES: Dict[str, List[str]] = {
    "plan my day": [
        "what is today's date",
        "what time is it",
        "add 8 and 1",        # rough hour arithmetic
        "tell me the day of the week",
    ],
    "morning report": [
        "what is today's date",
        "what day is it",
        "what time is it",
    ],
    "calculate everything": [
        "add 10 and 20",
        "multiply 5 by 6",
        "square root of 144",
        "what is today's date",
    ],
    "default": [
        "what is today's date",
        "what time is it",
    ],
}

def decompose_goal(description: str) -> Goal:
    """Map a high-level description to a Goal with sub-tasks."""
    desc_lower = description.lower().strip()
    for key, tasks in _GOAL_TEMPLATES.items():
        if key in desc_lower:
            return Goal(description, tasks)
    return Goal(description, _GOAL_TEMPLATES["default"])


# ─────────────────────────────────────────────────────────────────────────────
# Agent loop
# ─────────────────────────────────────────────────────────────────────────────

HandleFn = Callable[[str], str]   # agent.handle(input) → response


class AgentLoop:
    """
    Autonomous iterative execution loop.

    Parameters
    ----------
    handle_fn      : the main agent handle(user_input) → response function
    max_iterations : safety cap to prevent infinite loops
    """

    def __init__(self, handle_fn: HandleFn, max_iterations: int = 6):
        self.handle_fn      = handle_fn
        self.max_iterations = max_iterations

    def run(self, user_input: str, debug: bool = False) -> str:
        """
        Decompose user_input into a Goal, execute iteratively.

        Returns a combined summary of all sub-task results.
        """
        goal = decompose_goal(user_input)
        goal.status = "in_progress"
        logger.info("[loop] Starting goal: %s (%d tasks)", goal.description, len(goal.tasks))

        if debug:
            print(f"\n  🎯 Goal: {goal.description}")
            print(f"  📋 Tasks: {goal.tasks}\n")

        for iteration in range(1, self.max_iterations + 1):
            task = goal.next_task()
            if task is None:
                break

            logger.info("[loop] Iteration %d — task: %s", iteration, task)
            if debug:
                print(f"  ↻ Iter {iteration}: {task}")

            try:
                result = self.handle_fn(task)
                goal.record(result)
                if debug:
                    print(f"    ✓ {result}")
            except Exception as exc:
                logger.warning("[loop] Task failed: %s — %s", task, exc)
                goal.record(f"Error: {exc}")

            if goal.is_complete():
                break

        goal.status = "completed" if goal.is_complete() else "failed"
        logger.info("[loop] Goal %s — status: %s", goal.description, goal.status)
        return goal.summary()


# ─────────────────────────────────────────────────────────────────────────────
# Goal detection
# ─────────────────────────────────────────────────────────────────────────────

_GOAL_TRIGGERS = [
    "plan my day", "plan the day", "morning report",
    "do everything", "calculate everything", "run everything",
    "autonomous", "goal:", "multi-task everything",
]

def is_goal_request(text: str) -> bool:
    """Return True if the input looks like a high-level goal request."""
    t = text.lower().strip()
    return any(trigger in t for trigger in _GOAL_TRIGGERS)
