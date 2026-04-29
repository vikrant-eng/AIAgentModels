# 🤖 Multi-Tool AI Agent

A **production-grade, multi-tool AI agent** built entirely from scratch using **PyTorch**.  
It trains a custom **Transformer language model**, understands user intent, decomposes complex tasks into multi-step plans, and safely executes those plans through a sandboxed tool system — all from a clean terminal interface.

---

## ✨ Features

| Capability | Details |
|---|---|
| 🧠 **Custom Transformer LM** | Multi-head attention, positional encoding, residual connections — no pretrained weights |
| 🔠 **BPE Tokenizer** | Byte-Pair Encoding tokenizer trained from scratch alongside the model |
| 🗺️ **Task Planner** | Breaks complex requests into sequential JSON steps |
| 🛠️ **Multi-Tool System** | Math, DateTime, Text, Utility — plug-in architecture |
| 🔒 **Safe Executor** | No `eval()`, no OS commands, no file system access |
| 🧩 **Intent Classifier** | Automatically distinguishes `chat` from `task` intent |
| 🧠 **Short-Term Memory** | Rolling conversation history for context-aware responses |
| 💬 **CLI Chat Interface** | Continuous terminal chat with optional debug mode |

---

## 📁 Project Structure

```
project/
│
├── config.py                  # Central config (model, training, agent, tools)
├── train.py                   # Training entry-point
├── chat.py                    # CLI agent entry-point
├── requirements.txt           # Python dependencies
│
├── model/
│   ├── __init__.py
│   ├── tokenizer.py           # BPE tokenizer (train / encode / decode)
│   ├── transformer.py         # Transformer LM from scratch
│   └── generate.py            # Autoregressive generation (top-k, temperature)
│
├── agent/
│   ├── __init__.py
│   ├── planner.py             # Multi-step task planner
│   ├── tool_selector.py       # Tool matching & validation
│   ├── executor.py            # Safe sandboxed execution layer
│   └── memory.py              # Short-term rolling memory
│
├── tools/
│   ├── __init__.py
│   ├── base_tool.py           # Abstract BaseTool interface
│   ├── math_tool.py           # Add, subtract, multiply, calculate …
│   ├── datetime_tool.py       # Date, time, day-of-week, diff …
│   ├── text_tool.py           # Summarize, word count, case, reverse …
│   └── utility_tool.py        # Repeat, pad, truncate, sort words …
│
└── core/
    ├── __init__.py
    └── intent_classifier.py   # Keyword + regex intent classification
```

---

## ⚙️ System Architecture

```
User Input
    │
    ▼
Intent Classifier ──► "chat"  ──► Transformer LM ──► Response
    │
    ▼ "task"
Task Planner
    │  (produces JSON plan)
    ▼
Tool Selector  ──► validates each step against registry
    │
    ▼
Safe Executor  ──► tool.execute(action, args) per step
    │
    ▼
Memory Update  ──► stores turn (input, plan, results, response)
    │
    ▼
Response Generator ──► human-readable combined output
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
python3.10 -m venv .venv


source .venv/bin/activate


pip install -r requirements.txt
```

### 2. Train the model

```bash
python train.py
```

The script:
- Generates a synthetic training corpus
- Trains the BPE tokenizer
- Trains the Transformer LM
- Saves checkpoints to `checkpoints/`

### 3. Run the agent

```bash
python chat.py
```

**Debug mode** (shows intent, plan, tools used):

```bash
python chat.py --debug
```

---

## 💬 Example Interactions

### Math task
```
You: add 5 and 10 then tell me today's date
Agent: The sum of 5 and 10 is 15.0. Today's date is 2026-04-29.
```

### Multi-step plan (debug mode)
```
You: multiply 7 by 8 then give me the day of the week
─── Intent ──────────────
  intent : task
  tools  : ['math', 'datetime']

─── Plan ────────────────
  Step 1 | tool=math      | action=multiply | args=[7, 8]
  Step 2 | tool=datetime  | action=day_of_week | args=[]

─── Results ─────────────
  [1] 56.0
  [2] Tuesday

Agent: 7 × 8 = 56.0. Today is Tuesday.
```

### Pure chat
```
You: hello, how are you?
Agent: Hello! I'm your AI assistant. How can I help you today?
```

---

## 🔧 Configuration (`config.py`)

| Section | Key | Default | Description |
|---|---|---|---|
| **Model** | `vocab_size` | `8000` | BPE vocabulary size |
| **Model** | `d_model` | `256` | Embedding dimension |
| **Model** | `n_heads` | `8` | Attention heads |
| **Model** | `n_layers` | `4` | Transformer blocks |
| **Training** | `epochs` | `10` | Training epochs |
| **Training** | `lr` | `1e-3` | Learning rate |
| **Agent** | `memory_window` | `10` | Turns kept in memory |
| **Agent** | `debug` | `False` | Show plan/intent in CLI |
| **Agent** | `temperature` | `0.8` | Generation temperature |

---

## 🛠️ Tool Reference

### `math` — MathTool
| Action | Args | Example |
|---|---|---|
| `add` | `[a, b, ...]` | add 5 and 3 → `8.0` |
| `subtract` | `[a, b]` | subtract 10 from 20 → `10.0` |
| `multiply` | `[a, b, ...]` | multiply 4 and 7 → `28.0` |
| `divide` | `[a, b]` | divide 15 by 3 → `5.0` |
| `power` | `[base, exp]` | power 2 3 → `8.0` |
| `sqrt` | `[n]` | sqrt 144 → `12.0` |
| `factorial` | `[n]` | factorial 5 → `120` |
| `calculate` | `["expr"]` | calculate "3 * (4 + 2)" → `18.0` |

### `datetime` — DateTimeTool
| Action | Args | Example |
|---|---|---|
| `date` | `[]` | → `2026-04-29` |
| `time` | `[]` | → `13:22:47` |
| `datetime` | `[]` | → `2026-04-29 13:22:47` |
| `day_of_week` | `[]` | → `Tuesday` |
| `timestamp` | `[]` | → Unix epoch |
| `diff_days` | `[d1, d2]` | → `N days` |

### `text` — TextTool
| Action | Args |
|---|---|
| `summarize` | `[text]` |
| `word_count` | `[text]` |
| `uppercase` / `lowercase` / `title_case` | `[text]` |
| `reverse` | `[text]` |
| `replace` | `[text, find, replacement]` |

### `utility` — UtilityTool
| Action | Args |
|---|---|
| `repeat` | `[text, n]` |
| `truncate` | `[text, max_len]` |
| `sort_words` | `[text]` |
| `unique_words` | `[text]` |

---

## 🔌 Adding a New Tool

1. **Create** `tools/my_tool.py` inheriting from `BaseTool`:

```python
from tools.base_tool import BaseTool, ToolError

class MyTool(BaseTool):
    name        = "mytool"
    description = "Does something awesome."
    actions     = ["action_a", "action_b"]

    def execute(self, action, args, kwargs):
        self.validate_action(action)
        if action == "action_a":
            return f"Result: {args[0]}"
        if action == "action_b":
            return "Action B done."
```

2. **Register** in `tools/__init__.py`:

```python
from .my_tool import MyTool

def build_tool_registry():
    return {
        ...,
        "mytool": MyTool(),
    }
```

3. **Add keywords** in `core/intent_classifier.py` under `_TOOL_KEYWORDS`:

```python
"mytool": ["awesome", "my action", "do something"],
```

No other changes required — the planner and executor pick it up automatically.

---

## 🔒 Security Model

The executor enforces a strict no-escape policy:

- ❌ No `eval()` or `exec()` — math uses an AST-based evaluator
- ❌ No OS shell commands
- ❌ No file system reads/writes
- ❌ No network calls
- ✅ All execution goes through `tool.execute()` only
- ✅ Every plan step is validated against the registry before execution
- ✅ Arguments are type-checked per-tool

---

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=.
```

---

## 📋 Requirements

- Python **3.10+**
- PyTorch **2.1+**
- See `requirements.txt` for full list

---

## 📄 License

MIT — free to use, modify, and distribute.
