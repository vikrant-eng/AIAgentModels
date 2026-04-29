"""
tools/datetime_tool.py
----------------------
Date and time tool — no network calls, pure standard-library.

Supported actions
-----------------
date, time, datetime, day_of_week, timestamp, diff_days, format
"""

from __future__ import annotations

import time
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List

from .base_tool import BaseTool, ToolError


class DateTimeTool(BaseTool):
    name        = "datetime"
    description = (
        "Provides current date, time, and datetime information. "
        "Can compute day-of-week, Unix timestamp, difference between dates, "
        "and format dates in various styles."
    )
    actions = [
        "date", "time", "datetime", "day_of_week",
        "timestamp", "diff_days", "format",
    ]

    # ------------------------------------------------------------------

    def execute(self, action: str, args: List[Any], kwargs: Dict[str, Any]) -> str:
        self.validate_action(action)
        try:
            return self._dispatch(action, args, kwargs)
        except (ValueError, TypeError) as exc:
            raise ToolError(f"DateTimeTool error during '{action}': {exc}") from exc

    # ------------------------------------------------------------------

    def _dispatch(self, action: str, args: List[Any], kwargs: Dict[str, Any]) -> str:
        now = datetime.now()

        if action == "date":
            return now.strftime("%Y-%m-%d")

        if action == "time":
            return now.strftime("%H:%M:%S")

        if action == "datetime":
            return now.strftime("%Y-%m-%d %H:%M:%S")

        if action == "day_of_week":
            return now.strftime("%A")

        if action == "timestamp":
            return str(int(time.time()))

        if action == "diff_days":
            # args: [date_str1, date_str2] format YYYY-MM-DD
            if len(args) < 2:
                raise ToolError("diff_days requires 2 date strings: YYYY-MM-DD")
            d1 = datetime.strptime(str(args[0]), "%Y-%m-%d")
            d2 = datetime.strptime(str(args[1]), "%Y-%m-%d")
            delta = abs((d2 - d1).days)
            return f"{delta} days"

        if action == "format":
            # args: [date_str, fmt_string]  or just [fmt_string] for now
            if len(args) == 0:
                raise ToolError("format requires at least a format string")
            if len(args) == 1:
                fmt = str(args[0])
                return now.strftime(fmt)
            date_str = str(args[0])
            fmt      = str(args[1])
            dt = datetime.strptime(date_str, "%Y-%m-%d")
            return dt.strftime(fmt)

        raise ToolError(f"Unknown action: {action}")
