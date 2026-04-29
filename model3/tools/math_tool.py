"""
tools/math_tool.py
------------------
Mathematical operations tool.

Supported actions
-----------------
add, subtract, multiply, divide, power, sqrt, modulo, abs, round, factorial
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

from .base_tool import BaseTool, ToolError


class MathTool(BaseTool):
    name        = "math"
    description = (
        "Performs mathematical computations: addition, subtraction, "
        "multiplication, division, power, square root, modulo, absolute "
        "value, rounding, and factorial."
    )
    actions = [
        "add", "subtract", "multiply", "divide",
        "power", "sqrt", "modulo", "abs", "round", "factorial",
        "calculate",   # alias → evaluate simple expression safely
    ]

    # ------------------------------------------------------------------

    def execute(self, action: str, args: List[Any], kwargs: Dict[str, Any]) -> str:
        self.validate_action(action)
        try:
            return self._dispatch(action, args, kwargs)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
            raise ToolError(f"MathTool error during '{action}': {exc}") from exc

    # ------------------------------------------------------------------

    def _dispatch(self, action: str, args: List[Any], kwargs: Dict[str, Any]) -> str:
        nums = [float(a) for a in args]

        if action == "add":
            return str(sum(nums))

        if action == "subtract":
            if len(nums) < 2:
                raise ToolError("subtract requires at least 2 arguments")
            result = nums[0]
            for n in nums[1:]:
                result -= n
            return str(result)

        if action == "multiply":
            result = 1.0
            for n in nums:
                result *= n
            return str(result)

        if action == "divide":
            if len(nums) < 2:
                raise ToolError("divide requires at least 2 arguments")
            if nums[1] == 0:
                raise ZeroDivisionError("Division by zero")
            return str(nums[0] / nums[1])

        if action == "power":
            if len(nums) < 2:
                raise ToolError("power requires 2 arguments: base, exponent")
            return str(math.pow(nums[0], nums[1]))

        if action == "sqrt":
            if len(nums) < 1:
                raise ToolError("sqrt requires 1 argument")
            if nums[0] < 0:
                raise ValueError("sqrt of negative number")
            return str(math.sqrt(nums[0]))

        if action == "modulo":
            if len(nums) < 2:
                raise ToolError("modulo requires 2 arguments: a, b")
            if nums[1] == 0:
                raise ZeroDivisionError("Modulo by zero")
            return str(nums[0] % nums[1])

        if action == "abs":
            if len(nums) < 1:
                raise ToolError("abs requires 1 argument")
            return str(abs(nums[0]))

        if action == "round":
            if len(nums) < 1:
                raise ToolError("round requires at least 1 argument")
            decimals = int(nums[1]) if len(nums) > 1 else 0
            return str(round(nums[0], decimals))

        if action == "factorial":
            if len(nums) < 1:
                raise ToolError("factorial requires 1 argument")
            n = int(nums[0])
            if n < 0:
                raise ValueError("factorial of negative number")
            if n > 20:
                raise ValueError("factorial argument too large (max 20)")
            return str(math.factorial(n))

        if action == "calculate":
            # Safe evaluation of simple arithmetic expression passed as string
            expr = str(args[0]) if args else kwargs.get("expression", "")
            return self._safe_eval(expr)

        raise ToolError(f"Unknown action: {action}")

    # ------------------------------------------------------------------

    @staticmethod
    def _safe_eval(expression: str) -> str:
        """
        Evaluate a simple arithmetic expression WITHOUT using eval() / exec().
        Supports: +  -  *  /  **  ()  integers  floats.
        """
        import ast
        allowed_nodes = (
            ast.Expression, ast.BinOp, ast.UnaryOp,
            ast.Constant, ast.Num,     # Num kept for older Python
            ast.Add, ast.Sub, ast.Mult, ast.Div,
            ast.Pow, ast.USub, ast.UAdd, ast.Mod,
            ast.FloorDiv,
        )
        try:
            tree = ast.parse(expression.strip(), mode="eval")
        except SyntaxError as exc:
            raise ToolError(f"Invalid expression syntax: {exc}") from exc

        for node in ast.walk(tree):
            if not isinstance(node, allowed_nodes):
                raise ToolError(
                    f"Disallowed operation in expression: {type(node).__name__}"
                )
        # Safe to evaluate now — only numeric AST nodes allowed
        result = _eval_ast(tree.body)
        return str(result)


# ---------------------------------------------------------------------------
# Recursive AST evaluator (no eval/exec)
# ---------------------------------------------------------------------------

import ast as _ast
import operator as _op

_BIN_OPS = {
    _ast.Add:      _op.add,
    _ast.Sub:      _op.sub,
    _ast.Mult:     _op.mul,
    _ast.Div:      _op.truediv,
    _ast.FloorDiv: _op.floordiv,
    _ast.Mod:      _op.mod,
    _ast.Pow:      _op.pow,
}
_UN_OPS = {
    _ast.USub: _op.neg,
    _ast.UAdd: _op.pos,
}


def _eval_ast(node: _ast.AST) -> float:
    if isinstance(node, _ast.Constant):
        return float(node.value)
    if isinstance(node, _ast.Num):        # Python < 3.8 compatibility
        return float(node.n)
    if isinstance(node, _ast.BinOp):
        fn = _BIN_OPS.get(type(node.op))
        if fn is None:
            raise ToolError(f"Unsupported binary op: {type(node.op).__name__}")
        return fn(_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, _ast.UnaryOp):
        fn = _UN_OPS.get(type(node.op))
        if fn is None:
            raise ToolError(f"Unsupported unary op: {type(node.op).__name__}")
        return fn(_eval_ast(node.operand))
    raise ToolError(f"Unexpected AST node: {type(node).__name__}")
