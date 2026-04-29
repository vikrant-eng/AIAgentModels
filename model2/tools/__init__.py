from .base_tool import BaseTool
from .math_tool import MathTool
from .datetime_tool import DateTimeTool
from .text_tool import TextTool
from .utility_tool import UtilityTool


def build_tool_registry() -> dict:
    """Instantiate and return the canonical tool registry."""
    return {
        "math":     MathTool(),
        "datetime": DateTimeTool(),
        "text":     TextTool(),
        "utility":  UtilityTool(),
    }
