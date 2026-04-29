"""
chat.py
-------
CLI entry-point for the Multi-Tool AI Agent.

Usage
-----
    python chat.py
    python chat.py --debug          # show intent / plan / tool results
    python chat.py --no-model       # rule-based only (no LM needed)

Flow
----
User Input
    → IntentClassifier
        "chat"  → TransformerLM generates response
        "task"  → Planner → ToolSelector → Executor → format response
    → Memory.add(turn)
    → Print response
"""

from __future__ import annotations

import argparse
import os
import sys
import textwrap
from typing import List, Optional

import torch

# Colorama for pretty terminal output
try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False
    class Fore:       # type: ignore
        CYAN = GREEN = YELLOW = RED = MAGENTA = BLUE = WHITE = ""
    class Style:      # type: ignore
        BRIGHT = RESET_ALL = DIM = ""

from config import cfg
from core.intent_classifier import IntentClassifier
from agent.planner          import Planner
from agent.tool_selector    import ToolSelector
from agent.executor         import Executor, ExecutionError
from agent.memory           import Memory
from tools                  import build_tool_registry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BANNER = f"""
{Fore.CYAN}{Style.BRIGHT}╔══════════════════════════════════════════════╗
║       🤖  Multi-Tool AI Agent  v1.0          ║
║   Transformer LM + Planning + Tool System    ║
╚══════════════════════════════════════════════╝{Style.RESET_ALL}
Type {Fore.GREEN}quit{Style.RESET_ALL} or {Fore.GREEN}exit{Style.RESET_ALL} to stop.
Type {Fore.GREEN}help{Style.RESET_ALL} to see available tools.
Type {Fore.GREEN}memory{Style.RESET_ALL} to see conversation history.
Type {Fore.GREEN}clear{Style.RESET_ALL} to reset memory.
"""

_WRAP = 72   # response word-wrap width


def cprint(color: str, text: str) -> None:
    print(f"{color}{text}{Style.RESET_ALL}")


def _section(title: str, body: str, color: str = Fore.YELLOW) -> None:
    bar = "─" * 46
    print(f"{color}{bar}")
    print(f" {title}")
    print(f"{bar}{Style.RESET_ALL}")
    for line in body.splitlines():
        print(f"  {line}")


# ---------------------------------------------------------------------------
# Model loading (optional — degrades gracefully if checkpoint absent)
# ---------------------------------------------------------------------------

def _load_model(ckpt_dir: str, device: torch.device):
    """Load TransformerLM + BPETokenizer from checkpoint dir."""
    from model.tokenizer   import BPETokenizer
    from model.transformer import TransformerLM
    from config            import ModelConfig

    ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
    tok_path  = os.path.join(ckpt_dir, "tokenizer")

    if not os.path.exists(ckpt_path) or not os.path.exists(tok_path):
        return None, None

    # Load tokenizer
    tokenizer = BPETokenizer.load(tok_path)

    # Reconstruct model config from checkpoint
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg  = ModelConfig(**state["model_cfg"])
    model = TransformerLM(mcfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Response generator
# ---------------------------------------------------------------------------

def _generate_chat_response(
    user_input: str,
    memory: Memory,
    model,
    tokenizer,
    device: torch.device,
    agent_cfg,
) -> str:
    """
    Generate a conversational response using the LM.
    Falls back to a canned reply if no model is loaded.
    """
    if model is None or tokenizer is None:
        # Rule-based fallback
        lower = user_input.lower().strip()
        if any(w in lower for w in ("hello", "hi", "hey")):
            return "Hello! I'm your AI assistant. How can I help you today?"
        if any(w in lower for w in ("who are you", "what are you")):
            return (
                "I'm a multi-tool AI agent built with a custom Transformer. "
                "I can chat, do math, tell you the date/time, and manipulate text."
            )
        if any(w in lower for w in ("bye", "goodbye", "see you")):
            return "Goodbye! Have a great day! 👋"
        if any(w in lower for w in ("thanks", "thank you")):
            return "You're welcome! Let me know if there's anything else I can help with."
        return (
            "I'm here to help! You can ask me to calculate things, "
            "tell you the date, summarize text, and more."
        )

    # Use LM to generate
    from model.generate import generate as lm_generate
    ctx = memory.context_string(n=3)
    prompt = f"{ctx}\nUser: {user_input}\nAgent:"
    response = lm_generate(
        model          = model,
        tokenizer      = tokenizer,
        prompt         = prompt,
        max_new_tokens = 60,
        temperature    = agent_cfg.temperature,
        top_k          = agent_cfg.top_k,
        device         = device,
    )
    # Clean up — remove trailing incomplete sentences
    response = response.strip()
    if response and response[-1] not in ".!?":
        # trim to last complete sentence
        for end in (".", "!", "?"):
            idx = response.rfind(end)
            if idx > len(response) // 2:
                response = response[: idx + 1]
                break
    return response if response else "I'm not sure how to respond to that."


def _format_task_response(
    plan: list,
    results: list,
) -> str:
    """Compose a human-readable response from tool execution results."""
    if not results:
        return "I couldn't find an appropriate tool for that request."

    parts: List[str] = []
    for step, result in results:
        tool   = step["tool"]
        action = step["action"]
        args   = step.get("args", [])

        # Pretty sentences per tool
        if tool == "math":
            if action == "add":
                parts.append(f"The sum of {' and '.join(str(a) for a in args)} is {result}.")
            elif action == "subtract":
                parts.append(f"The result of subtracting is {result}.")
            elif action == "multiply":
                parts.append(f"The product of {' × '.join(str(a) for a in args)} is {result}.")
            elif action == "divide":
                parts.append(f"Dividing {args[0]} by {args[1]} gives {result}.")
            elif action == "power":
                parts.append(f"{args[0]} raised to the power of {args[1]} is {result}.")
            elif action == "sqrt":
                parts.append(f"The square root of {args[0]} is {result}.")
            elif action == "factorial":
                parts.append(f"The factorial of {args[0]} is {result}.")
            elif action == "calculate":
                parts.append(f"The result of the calculation is {result}.")
            else:
                parts.append(f"Math result ({action}): {result}.")

        elif tool == "datetime":
            if action == "date":
                parts.append(f"Today's date is {result}.")
            elif action == "time":
                parts.append(f"The current time is {result}.")
            elif action == "datetime":
                parts.append(f"The current date and time is {result}.")
            elif action == "day_of_week":
                parts.append(f"Today is {result}.")
            elif action == "diff_days":
                parts.append(f"The difference between the dates is {result}.")
            else:
                parts.append(f"Date/time result: {result}.")

        elif tool == "text":
            parts.append(f"Text result ({action}): {result}.")

        elif tool == "utility":
            parts.append(f"Utility result ({action}): {result}.")

        else:
            parts.append(f"[{tool}.{action}]: {result}.")

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Main agent loop
# ---------------------------------------------------------------------------

class Agent:
    def __init__(self, debug: bool, ckpt_dir: str, no_model: bool):
        self.debug     = debug
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.agent_cfg = cfg.agent

        # Components
        self.classifier = IntentClassifier(
            threshold=self.agent_cfg.tool_confidence_threshold
        )
        self.planner    = Planner(max_steps=self.agent_cfg.max_plan_steps)
        self.registry   = build_tool_registry()
        self.selector   = ToolSelector(self.registry)
        self.executor   = Executor(self.selector)
        self.memory     = Memory(window=self.agent_cfg.memory_window)

        # LM
        if no_model:
            self.model, self.tokenizer = None, None
            cprint(Fore.YELLOW, "  [LM disabled — rule-based chat mode]")
        else:
            self.model, self.tokenizer = _load_model(ckpt_dir, self.device)
            if self.model is None:
                cprint(
                    Fore.YELLOW,
                    "  [No checkpoint found — run `python train.py` first]\n"
                    "  [Falling back to rule-based chat mode]",
                )

    # ------------------------------------------------------------------

    def handle(self, user_input: str) -> str:
        """Full agent pipeline for one turn."""
        # 1. Intent classification
        intent_result = self.classifier.classify(user_input)

        if self.debug:
            _section(
                "Intent",
                f"intent     : {intent_result.intent}\n"
                f"tools      : {intent_result.tools}\n"
                f"confidence : {intent_result.confidence}\n"
                f"scores     : {intent_result.raw_scores}",
                Fore.MAGENTA,
            )

        plan: list       = []
        tool_results: list = []
        result_strings: List[str] = []
        response: str    = ""

        if intent_result.intent == "task" and intent_result.tools:
            # 2. Plan
            plan = self.planner.plan(user_input, intent_result.tools)

            if self.debug and plan:
                plan_body = "\n".join(
                    f"  Step {i+1} | tool={s['tool']:10s} | "
                    f"action={s['action']:12s} | args={s['args']}"
                    for i, s in enumerate(plan)
                )
                _section("Plan", plan_body, Fore.CYAN)

            if plan:
                # 3. Execute
                try:
                    tool_results = self.executor.run_plan(plan)
                    result_strings = [r for _, r in tool_results]

                    if self.debug:
                        res_body = "\n".join(
                            f"  [{i+1}] {r}" for i, r in enumerate(result_strings)
                        )
                        _section("Results", res_body, Fore.GREEN)

                    response = _format_task_response(plan, tool_results)

                except ExecutionError as exc:
                    cprint(Fore.RED, f"  ⚠ Execution error: {exc}")
                    response = f"Sorry, I encountered an error executing that task: {exc}"
            else:
                # Plan was empty — treat as chat
                response = _generate_chat_response(
                    user_input, self.memory, self.model,
                    self.tokenizer, self.device, self.agent_cfg,
                )
        else:
            # Pure chat
            response = _generate_chat_response(
                user_input, self.memory, self.model,
                self.tokenizer, self.device, self.agent_cfg,
            )

        # 4. Memory
        tools_used = list({s["tool"] for s in plan}) if plan else []
        self.memory.add(
            user_input   = user_input,
            intent       = intent_result.intent,
            plan         = plan,
            tool_results = result_strings,
            response     = response,
            tools_used   = tools_used,
        )

        return response


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Tool AI Agent CLI")
    parser.add_argument("--debug",    action="store_true", help="Show intent / plan / tool info")
    parser.add_argument("--no-model", action="store_true", help="Skip LM loading (rule-based chat)")
    parser.add_argument("--ckpt-dir", default=cfg.train.save_dir, help="Checkpoint directory")
    args = parser.parse_args()

    if args.debug:
        cfg.agent.debug = True

    print(BANNER)
    agent = Agent(debug=args.debug, ckpt_dir=args.ckpt_dir, no_model=args.no_model)
    print()

    while True:
        try:
            user_input = input(f"{Fore.GREEN}You:{Style.RESET_ALL} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{Fore.CYAN}Goodbye! 👋{Style.RESET_ALL}")
            sys.exit(0)

        if not user_input:
            continue

        # Built-in commands
        lower = user_input.lower()

        if lower in ("quit", "exit", "q"):
            cprint(Fore.CYAN, "Goodbye! 👋")
            sys.exit(0)

        if lower == "help":
            print(agent.selector.describe())
            continue

        if lower == "memory":
            ctx = agent.memory.context_string(n=agent.agent_cfg.memory_window)
            print(ctx if ctx else "  (no memory yet)")
            continue

        if lower == "clear":
            agent.memory.clear()
            cprint(Fore.YELLOW, "  Memory cleared.")
            continue

        if lower == "debug":
            args.debug = not args.debug
            agent.debug = args.debug
            cprint(Fore.YELLOW, f"  Debug mode {'ON' if args.debug else 'OFF'}.")
            continue

        # Agent turn
        response = agent.handle(user_input)
        wrapped  = textwrap.fill(response, width=_WRAP)
        print(f"{Fore.BLUE}Agent:{Style.RESET_ALL} {wrapped}\n")


if __name__ == "__main__":
    main()
