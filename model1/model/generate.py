"""
model/generate.py
-----------------
Autoregressive text generation utilities.

Strategies
----------
- Temperature scaling
- Top-k sampling
- Greedy decoding (temperature=0)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import List, Optional

from .transformer import TransformerLM
from .tokenizer   import BPETokenizer


@torch.inference_mode()
def generate(
    model: TransformerLM,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    device: Optional[torch.device] = None,
) -> str:
    """
    Generate text continuation from a prompt.

    Parameters
    ----------
    model          : trained TransformerLM
    tokenizer      : matching BPETokenizer
    prompt         : string seed
    max_new_tokens : hard cap on generated tokens
    temperature    : 0 = greedy; >0 = stochastic
    top_k          : restrict sampling to top-k logits (0 = disabled)
    device         : computation device

    Returns
    -------
    Generated string (prompt stripped, new text only)
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    # Encode prompt — add BOS, do NOT add EOS (we are continuing)
    input_ids: List[int] = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)  # (1, T)

    generated: List[int] = []
    max_seq   = model.cfg.max_seq_len

    for _ in range(max_new_tokens):
        # Truncate context to model's max sequence length
        ctx = ids[:, -max_seq:]                          # (1, T')

        logits = model(ctx)                              # (1, T', V)
        next_logits = logits[:, -1, :]                   # (1, V)

        if temperature == 0.0:
            # Greedy
            next_id = next_logits.argmax(dim=-1)
        else:
            next_logits = next_logits / temperature

            if top_k > 0:
                # Zero out everything below the top-k values
                topk_vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                threshold     = topk_vals[:, -1].unsqueeze(-1)
                next_logits   = next_logits.masked_fill(next_logits < threshold, float("-inf"))

            probs   = F.softmax(next_logits, dim=-1)    # (1, V)
            next_id = torch.multinomial(probs, num_samples=1).squeeze(-1)   # (1,)

        token_id = next_id.item()

        # Stop at EOS
        if token_id == tokenizer.eos_id:
            break

        generated.append(token_id)
        ids = torch.cat([ids, next_id.unsqueeze(0)], dim=1)  # (1, T+1)

    return tokenizer.decode(generated, skip_special=True)


@torch.inference_mode()
def generate_tokens(
    model: TransformerLM,
    input_ids: List[int],
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    eos_id: int = 2,
    device: Optional[torch.device] = None,
) -> List[int]:
    """
    Low-level token-ID generation — used internally by the agent.
    Returns a list of generated token IDs (not including the prompt).
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    ids      = torch.tensor([input_ids], dtype=torch.long, device=device)
    generated: List[int] = []
    max_seq  = model.cfg.max_seq_len

    for _ in range(max_new_tokens):
        ctx        = ids[:, -max_seq:]
        logits     = model(ctx)
        next_log   = logits[:, -1, :]

        if temperature == 0.0:
            next_id = next_log.argmax(dim=-1)
        else:
            next_log = next_log / temperature
            if top_k > 0:
                topk_v, _ = torch.topk(next_log, min(top_k, next_log.size(-1)))
                next_log   = next_log.masked_fill(next_log < topk_v[:, -1:], float("-inf"))
            probs   = F.softmax(next_log, dim=-1)
            next_id = torch.multinomial(probs, 1).squeeze(-1)

        tid = next_id.item()
        if tid == eos_id:
            break
        generated.append(tid)
        ids = torch.cat([ids, next_id.unsqueeze(0)], dim=1)

    return generated
