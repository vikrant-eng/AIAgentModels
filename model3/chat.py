"""
chat.py  (v2 — Advanced Autonomous Agent)
------------------------------------------
Pipeline: user → model → JSON plan → DAG scheduler → executor → response

New features
------------
• Model generates structured JSON plan (not raw text)
• Parallel step execution via DAG scheduler
• Self-correction / retry via Repairer
• Persistent two-tier memory (RAM + JSON file)
• Autonomous goal loop for open-ended requests
• Built-in commands: help, memory, clear, debug, history

Run
---
    python chat.py
    python chat.py --debug
    python chat.py --no-model
"""

from __future__ import annotations

import argparse, json, logging, os, sys, textwrap
from typing import Any, Dict, List, Optional, Tuple

import torch

try:
    from colorama import Fore, Style, init as _ci
    _ci(autoreset=True)
    C = True
except ImportError:
    class Fore:    # type: ignore
        CYAN=GREEN=YELLOW=RED=MAGENTA=BLUE=WHITE=RESET=""
    class Style:   # type: ignore
        BRIGHT=RESET_ALL=DIM=""
    C = False

from config               import cfg
from core.intent_classifier import IntentClassifier
from agent.planner        import Planner
from agent.tool_selector  import ToolSelector
from agent.executor       import Executor, ExecutionError
from agent.scheduler      import DAGScheduler
from agent.repair         import Repairer, RepairError
from agent.memory         import Memory
from agent.loop           import AgentLoop, is_goal_request
from tools                import build_tool_registry

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s [%(name)s] %(message)s",
)

BANNER = f"""
{Fore.CYAN}{Style.BRIGHT}╔══════════════════════════════════════════════════════╗
║   🤖  Multi-Tool AI Agent  v2  — Advanced Edition    ║
║   Parallel · Self-Correcting · Persistent Memory     ║
╚══════════════════════════════════════════════════════╝{Style.RESET_ALL}
{Fore.GREEN}Commands:{Style.RESET_ALL} quit · help · memory · history · clear · debug
"""

WRAP = 76


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _sec(title: str, body: str, color=Fore.YELLOW):
    bar = "─" * 54
    print(f"{color}{bar}\n {title}\n{bar}{Style.RESET_ALL}")
    for ln in body.splitlines():
        print(f"  {ln}")

def _cprint(color, text):
    print(f"{color}{text}{Style.RESET_ALL}")


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_model(ckpt_dir: str, device: torch.device):
    from model.tokenizer   import BPETokenizer
    from model.transformer import TransformerLM
    from config            import ModelConfig

    bp = os.path.join(ckpt_dir, "best_model.pt")
    tp = os.path.join(ckpt_dir, "tokenizer")
    if not (os.path.exists(bp) and os.path.exists(tp)):
        return None, None

    tokenizer = BPETokenizer.load(tp)
    state     = torch.load(bp, map_location=device, weights_only=False)
    mcfg      = ModelConfig(**state["model_cfg"])
    model     = TransformerLM(mcfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# JSON plan extraction from model output
# ─────────────────────────────────────────────────────────────────────────────

def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Find and parse the first {...} JSON object in text."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start: i + 1])
                except json.JSONDecodeError:
                    return None
    return None


@torch.inference_mode()
def _model_plan(
    model, tokenizer, user_input: str,
    temperature: float, top_k: int, device: torch.device,
) -> Optional[Dict[str, Any]]:
    """Run model in JSON-plan mode: prompt ends at <SEP>, decode output."""
    import torch.nn.functional as F

    # Encode: <BOS> input <SEP>  (model continues after SEP)
    inp_ids = tokenizer.encode(user_input, add_bos=True, add_eos=False)
    sep_id  = tokenizer.sep_id
    ids     = torch.tensor([inp_ids + [sep_id]], dtype=torch.long, device=device)

    max_new = 80
    generated: List[int] = []
    max_seq = model.cfg.max_seq_len

    for _ in range(max_new):
        ctx    = ids[:, -max_seq:]
        logits = model(ctx)[:, -1, :]

        if temperature <= 0.05:
            nxt = logits.argmax(-1)
        else:
            logits = logits / temperature
            if top_k > 0:
                topk, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < topk[:, -1:], float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, -1), 1).squeeze(-1)

        tid = nxt.item()
        if tid == tokenizer.eos_id:
            break
        generated.append(tid)
        ids = torch.cat([ids, nxt.unsqueeze(0)], dim=1)

    decoded = tokenizer.decode(generated, skip_special=True)
    return _extract_json(decoded)


# ─────────────────────────────────────────────────────────────────────────────
# Response formatting
# ─────────────────────────────────────────────────────────────────────────────

def _format_response(
    plan: Dict[str, Any],
    results: Dict[str, str],
    steps:   List[Dict[str, Any]],
) -> str:
    parts: List[str] = []
    for step in steps:
        result = results.get(step.get("output", ""), "")
        tool   = step.get("tool", "")
        action = step.get("action", "")
        args   = step.get("args", [])

        if tool == "math":
            if action == "add":
                parts.append(f"The sum of {' and '.join(str(a) for a in args)} is {result}.")
            elif action == "subtract":
                parts.append(f"The subtraction result is {result}.")
            elif action == "multiply":
                parts.append(f"The product of {' × '.join(str(a) for a in args)} is {result}.")
            elif action == "divide":
                parts.append(f"Dividing gives {result}.")
            elif action == "sqrt":
                parts.append(f"√{args[0] if args else '?'} = {result}.")
            elif action == "power":
                parts.append(f"{args[0]}^{args[1]} = {result}." if len(args)>1 else f"Power result: {result}.")
            elif action == "factorial":
                parts.append(f"{args[0]}! = {result}." if args else f"Factorial: {result}.")
            else:
                parts.append(f"Math ({action}): {result}.")
        elif tool == "datetime":
            labels = {"date":"Today's date","time":"Current time",
                      "datetime":"Date & time","day_of_week":"Today",
                      "timestamp":"Unix timestamp"}
            lbl = labels.get(action, action)
            parts.append(f"{lbl}: {result}.")
        elif tool == "text":
            parts.append(f"Text ({action}): {result}.")
        elif tool == "utility":
            parts.append(f"Utility ({action}): {result}.")
        else:
            parts.append(f"[{tool}.{action}]: {result}.")

    return " ".join(parts) if parts else "Done."


_CHAT_REPLIES = {
    "hello":     "Hello! I'm your AI agent — ready to plan and execute tasks.",
    "hi":        "Hi there! Ask me to calculate, get the date, or manipulate text.",
    "hey":       "Hey! How can I help you today?",
    "who are you":  "I'm a multi-tool AI agent with parallel execution and memory.",
    "what can you do": (
        "I can: ➊ do math  ➋ get date/time  ➌ process text  "
        "➍ run tasks in parallel  ➎ remember results."
    ),
    "thanks":    "You're welcome! Let me know if there's anything else.",
    "thank you": "Happy to help!",
    "bye":       "Goodbye! 👋",
    "goodbye":   "Take care! 👋",
}

def _chat_reply(text: str) -> str:
    t = text.lower().strip().rstrip("?!.,")
    for key, reply in _CHAT_REPLIES.items():
        if key in t:
            return reply
    return (
        "I'm a task-planning agent. Try asking me to calculate something, "
        "get the current date, or process some text."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main Agent
# ─────────────────────────────────────────────────────────────────────────────

class Agent:
    def __init__(self, debug: bool, ckpt_dir: str, no_model: bool):
        self.debug  = debug
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        acfg        = cfg.agent

        # Core components
        self.classifier = IntentClassifier(threshold=acfg.tool_confidence_threshold)
        self.planner    = Planner(max_steps=acfg.max_plan_steps)
        self.registry   = build_tool_registry()
        self.selector   = ToolSelector(self.registry)
        self.executor   = Executor(self.selector)
        self.scheduler  = DAGScheduler(max_workers=acfg.max_parallel_workers,
                                       timeout=acfg.step_timeout_secs)
        self.repairer   = Repairer(max_retries=acfg.max_retries)
        self.memory     = Memory(window=acfg.memory_window,
                                 db_path=acfg.memory_db_path)
        self.loop       = AgentLoop(handle_fn=self.handle,
                                    max_iterations=acfg.max_loop_iterations)

        # LM
        if no_model:
            self.model = self.tokenizer = None
            _cprint(Fore.YELLOW, "  [LM disabled — keyword-based planning only]")
        else:
            self.model, self.tokenizer = _load_model(ckpt_dir, self.device)
            if self.model:
                _cprint(Fore.GREEN, f"  ✓ Model loaded from {ckpt_dir}/best_model.pt")
            else:
                _cprint(Fore.YELLOW, "  [No checkpoint — run `python train.py` first]")

    # ── main pipeline ────────────────────────────────────────────────────
    def handle(self, user_input: str) -> str:
        # ── Autonomous goal loop ──────────────────────────────────────────
        if is_goal_request(user_input):
            _cprint(Fore.MAGENTA, "\n  🎯 Autonomous goal mode activated…")
            return self.loop.run(user_input, debug=self.debug)

        # ── Memory recall ─────────────────────────────────────────────────
        lower = user_input.lower()
        if any(p in lower for p in ("last result","previous result","last answer",
                                     "what did you","recall","remind me")):
            last = self.memory.last_result()
            resp = f"Your last result was: {last}" if last else "No previous results in memory."
            self._store(user_input, "memory", [], [], resp)
            return resp

        # ── Intent classification ─────────────────────────────────────────
        intent_result = self.classifier.classify(user_input)

        if self.debug:
            _sec("Intent", (
                f"intent     : {intent_result.intent}\n"
                f"tools      : {intent_result.tools}\n"
                f"confidence : {intent_result.confidence}"
            ), Fore.MAGENTA)

        # ── Try model-generated JSON plan ─────────────────────────────────
        plan_dict: Optional[Dict[str, Any]] = None
        if self.model and intent_result.intent == "task":
            plan_dict = _model_plan(
                self.model, self.tokenizer, user_input,
                cfg.agent.temperature, cfg.agent.top_k, self.device,
            )
            if self.debug and plan_dict:
                _sec("Model Plan (JSON)", json.dumps(plan_dict, indent=2), Fore.CYAN)

        # ── Resolve steps from plan ───────────────────────────────────────
        steps = self._resolve_steps(plan_dict, intent_result, user_input)

        if not steps:
            # Pure chat
            resp = _chat_reply(user_input)
            self._store(user_input, "chat", [], [], resp)
            return resp

        if self.debug:
            body = "\n".join(
                f"Step {i+1} | {s.get('tool','?'):10s} | "
                f"{s.get('action','?'):12s} | args={s.get('args',[])}"
                for i, s in enumerate(steps)
            )
            _sec("Execution Plan", body, Fore.CYAN)

        # ── Execute via scheduler (parallel-aware) ────────────────────────
        resolved: Dict[str, str] = {}
        try:
            resolved = self.scheduler.run(steps, self._safe_step_fn)
            tool_results = list(resolved.values())

            if self.debug:
                _sec("Results", "\n".join(
                    f"[{k}] {v}" for k, v in resolved.items()
                ), Fore.GREEN)

        except Exception as exc:
            _cprint(Fore.RED, f"  ⚠ Scheduler error: {exc}")
            tool_results = [f"Error: {exc}"]

        # ── Format ────────────────────────────────────────────────────────
        response = _format_response(plan_dict or {}, resolved, steps)

        # Store in memory
        tools_used = list({s.get("tool","?") for s in steps})
        self._store(user_input, intent_result.intent,
                    steps, tool_results, response, tools_used)
        self.memory.save("last_result", tool_results[-1] if tool_results else "")
        return response

    # ── Step execution (called by scheduler) ─────────────────────────────
    def _safe_step_fn(
        self, step: Dict[str, Any], resolved: Dict[str, str]
    ) -> str:
        """Execute one step with self-correction."""
        # Substitute any dependency references in args
        step = self._substitute_deps(step, resolved)

        def _exec(s):
            ok, reason = self.selector.validate_step(s)
            if not ok:
                raise ExecutionError(reason)
            tool = self.selector.get_tool(s["tool"])
            return tool.execute(
                action=s["action"],
                args=s.get("args", []),
                kwargs=s.get("kwargs", {}),
            )

        try:
            return _exec(step)
        except Exception as exc:
            if self.debug:
                _cprint(Fore.RED, f"  ↺ Step {step.get('id','?')} failed ({exc}), attempting repair…")
            return self.repairer.attempt(step, _exec, error=str(exc))

    @staticmethod
    def _substitute_deps(step: Dict[str, Any], resolved: Dict[str, str]) -> Dict[str, Any]:
        """Replace output-ID references in args with their resolved values."""
        new_args = []
        for arg in step.get("args", []):
            val = resolved.get(str(arg), arg)
            new_args.append(val)
        step = dict(step)
        step["args"] = new_args
        return step

    # ── Plan resolution (model plan → step list) ──────────────────────────
    def _resolve_steps(
        self,
        plan_dict: Optional[Dict[str, Any]],
        intent_result,
        user_input: str = "",
    ) -> List[Dict[str, Any]]:
        """Convert a JSON plan dict (or None) into a flat list of step dicts."""
        if plan_dict:
            intent = plan_dict.get("intent", "")
            if intent == "chat":
                return []
            if intent == "memory":
                return []   # handled above

            # Parallel multi-step
            if "steps" in plan_dict:
                return plan_dict["steps"]

            # Single-step
            if "tool" in plan_dict and "action" in plan_dict:
                return [{
                    "id":     "s1",
                    "tool":   plan_dict["tool"],
                    "action": plan_dict["action"],
                    "args":   plan_dict.get("args", []),
                    "kwargs": {},
                    "output": "r1",
                }]

        # Fallback: keyword planner
        if intent_result.intent != "task" or not intent_result.tools:
            return []
        raw_steps = self.planner.plan(user_input, intent_result.tools)
        return [
            dict(s, id=f"s{i+1}", output=f"r{i+1}")
            for i, s in enumerate(raw_steps)
        ]

    # ── Memory helper ─────────────────────────────────────────────────────
    def _store(self, inp, intent, plan, results, response, tools=None):
        self._last_input = inp
        self.memory.add(inp, intent, plan, results, response, tools or [])


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Multi-Tool AI Agent CLI v2")
    parser.add_argument("--debug",    action="store_true")
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--ckpt-dir", default=cfg.train.save_dir)
    args = parser.parse_args()
    if args.debug:
        cfg.agent.debug = True
        logging.getLogger().setLevel(logging.DEBUG)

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

        cmd = user_input.lower().strip()

        if cmd in ("quit","exit","q"):
            _cprint(Fore.CYAN, "Goodbye! 👋"); sys.exit(0)

        if cmd == "help":
            print(agent.selector.describe()); continue

        if cmd == "memory":
            s = agent.memory.summary()
            print(f"  Short-term: {s['turns']} turns | "
                  f"Long-term keys: {s['long_term_keys']} | "
                  f"DB: {agent.memory.db_path}"); continue

        if cmd == "history":
            print(agent.memory.context_string(n=5) or "  (empty)"); continue

        if cmd == "clear":
            agent.memory.clear(); _cprint(Fore.YELLOW, "  Memory cleared."); continue

        if cmd == "debug":
            args.debug = not args.debug
            agent.debug = args.debug
            _cprint(Fore.YELLOW, f"  Debug {'ON' if args.debug else 'OFF'}."); continue

        # ── Agent turn ────────────────────────────────────────────────────
        try:
            response = agent.handle(user_input)
        except Exception as exc:
            _cprint(Fore.RED, f"  ⚠ Unhandled error: {exc}")
            response = f"Sorry, something went wrong: {exc}"

        print(f"{Fore.BLUE}Agent:{Style.RESET_ALL} "
              f"{textwrap.fill(response, WRAP)}\n")


if __name__ == "__main__":
    main()
