"""
config.py
---------
Central configuration for the multi-tool AI agent system.
All hyperparameters, paths, and feature flags live here.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any


# ---------------------------------------------------------------------------
# Transformer / Model
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    vocab_size: int = 8000          # BPE vocabulary size
    d_model: int = 256              # Embedding / hidden dimension
    n_heads: int = 8                # Number of attention heads
    n_layers: int = 4               # Number of transformer blocks
    d_ff: int = 1024                # Feed-forward inner dimension
    dropout: float = 0.1
    max_seq_len: int = 512
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 16
    lr: float = 1e-3
    warmup_steps: int = 400
    grad_clip: float = 1.0
    weight_decay: float = 1e-2
    save_dir: str = "checkpoints"
    log_every: int = 50             # steps
    eval_every: int = 200           # steps
    max_new_tokens: int = 64        # generation cap during eval


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    memory_window: int = 10         # last N turns kept in short-term memory
    debug: bool = False             # show intent / plan / tools in CLI
    max_plan_steps: int = 8         # safety cap on planner steps
    temperature: float = 0.8        # generation temperature
    top_k: int = 40
    tool_confidence_threshold: float = 0.3   # keyword match threshold


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

TOOL_REGISTRY: Dict[str, str] = {
    "math":     "tools.math_tool.MathTool",
    "datetime": "tools.datetime_tool.DateTimeTool",
    "text":     "tools.text_tool.TextTool",
    "utility":  "tools.utility_tool.UtilityTool",
}

# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------

@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)


# Singleton
cfg = Config()
