"""
config.py — Central configuration for the Multi-Tool AI Agent System.
"""
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class ModelConfig:
    vocab_size:    int   = 4000
    d_model:       int   = 256
    n_heads:       int   = 8
    n_layers:      int   = 4
    d_ff:          int   = 1024
    dropout:       float = 0.1
    max_seq_len:   int   = 256
    pad_token_id:  int   = 0
    bos_token_id:  int   = 1
    eos_token_id:  int   = 2
    unk_token_id:  int   = 3
    sep_token_id:  int   = 4      # separates input from JSON output


@dataclass
class TrainConfig:
    epochs:        int   = 15
    batch_size:    int   = 32
    lr:            float = 3e-4
    warmup_steps:  int   = 500
    grad_clip:     float = 1.0
    weight_decay:  float = 1e-2
    save_dir:      str   = "checkpoints"
    log_every:     int   = 100
    val_split:     float = 0.1        # 10 % held-out validation
    early_stop_patience: int = 4      # stop after N epochs with no val improvement
    dataset_size:  int   = 60_000     # synthetic samples to generate


@dataclass
class AgentConfig:
    memory_window:            int   = 20
    debug:                    bool  = False
    max_plan_steps:           int   = 8
    temperature:              float = 0.3   # low = more deterministic JSON
    top_k:                    int   = 10
    tool_confidence_threshold:float = 0.25
    max_retries:              int   = 3     # self-correction retries per step
    max_parallel_workers:     int   = 4     # thread-pool size for parallel steps
    step_timeout_secs:        float = 10.0  # per-step execution timeout
    max_loop_iterations:      int   = 6     # autonomous goal-loop cap
    memory_db_path:           str   = "memory/agent_memory.json"


TOOL_REGISTRY: Dict[str, str] = {
    "math":     "tools.math_tool.MathTool",
    "datetime": "tools.datetime_tool.DateTimeTool",
    "text":     "tools.text_tool.TextTool",
    "utility":  "tools.utility_tool.UtilityTool",
}


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)


cfg = Config()
