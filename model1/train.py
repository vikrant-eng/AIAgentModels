"""
train.py
--------
Training entry-point for the Multi-Tool AI Agent.

Pipeline
--------
1. Build a synthetic conversational training corpus.
2. Train the BPE tokenizer on the corpus.
3. Train the Transformer LM with a linear-warmup cosine LR schedule.
4. Save checkpoints + tokenizer to disk.

Run
---
    python train.py
    python train.py --epochs 20 --batch-size 32 --lr 5e-4
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from config import cfg, TrainConfig, ModelConfig
from model.tokenizer   import BPETokenizer
from model.transformer import TransformerLM


# ---------------------------------------------------------------------------
# 1.  Synthetic corpus
# ---------------------------------------------------------------------------

_CORPUS_TEMPLATES: List[str] = [
    # General conversation
    "hello how are you today",
    "hi there I am doing well thank you",
    "what is your name",
    "I am an AI assistant here to help you",
    "how can I help you today",
    "thank you for your help",
    "goodbye see you later",
    "have a great day",
    "nice to meet you",
    "I need some assistance",
    "of course I am happy to help",
    "let me think about that",
    "that is a great question",
    "I understand what you mean",
    "could you explain that further",
    "sure I will do my best",
    "you are welcome",
    "please go ahead",
    "I am not sure about that",
    "let me check that for you",
    # Math
    "add five and ten for me",
    "what is three times seven",
    "calculate the square root of sixteen",
    "divide twenty by four",
    "multiply six by eight",
    "what is two to the power of ten",
    "subtract fifteen from thirty",
    "compute the factorial of five",
    "what is the modulo of seventeen and five",
    "round three point fourteen to one decimal place",
    "calculate the sum of one hundred and two hundred",
    "what is the product of nine and nine",
    # DateTime
    "what is today's date",
    "tell me the current time",
    "what day of the week is it",
    "give me the current date and time",
    "what is the unix timestamp right now",
    "how many days are between two dates",
    # Text operations
    "summarize this paragraph for me",
    "count the words in this sentence",
    "convert this text to uppercase",
    "reverse the string hello world",
    "what is the character count of this word",
    "find if the word python is in the text",
    "replace hello with goodbye in the sentence",
    # Multi-step
    "add five and ten then tell me today's date",
    "multiply seven by eight and give me the day of the week",
    "calculate thirty divided by six then convert result to text",
    "what is the square root of sixty four and what time is it",
    "subtract twenty from one hundred then tell me the current date",
    # Utility
    "repeat the word hello three times",
    "sort the words in this sentence alphabetically",
    "truncate this long string to twenty characters",
    "strip the whitespace from this text",
    "find the unique words in this sentence",
]


def build_corpus(size: int = 2000) -> List[str]:
    """Generate a synthetic corpus by repeating and shuffling templates."""
    corpus: List[str] = []
    while len(corpus) < size:
        batch = _CORPUS_TEMPLATES.copy()
        random.shuffle(batch)
        corpus.extend(batch)
    return corpus[:size]


# ---------------------------------------------------------------------------
# 2.  Dataset
# ---------------------------------------------------------------------------

class TextDataset(Dataset):
    """
    Language-modelling dataset.
    Each example is a fixed-length token sequence.
    Input  = tokens[:-1]
    Target = tokens[1:]   (next-token prediction)
    """

    def __init__(
        self,
        encoded: List[List[int]],
        seq_len: int,
        pad_id:  int,
    ):
        self.examples: List[Tuple[List[int], List[int]]] = []
        for ids in encoded:
            if len(ids) < 2:
                continue
            # Pad / truncate to seq_len + 1
            ids = ids[: seq_len + 1]
            ids += [pad_id] * (seq_len + 1 - len(ids))
            self.examples.append((ids[:-1], ids[1:]))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x, y = self.examples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


# ---------------------------------------------------------------------------
# 3.  LR schedule: linear warmup + cosine decay
# ---------------------------------------------------------------------------

def get_lr(step: int, warmup: int, total: int, max_lr: float) -> float:
    if step < warmup:
        return max_lr * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return max_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# 4.  Training loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    # ---- Apply CLI overrides to config ----
    mcfg: ModelConfig = cfg.model
    tcfg: TrainConfig = cfg.train

    tcfg.epochs     = args.epochs
    tcfg.batch_size = args.batch_size
    tcfg.lr         = args.lr

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"\n{'='*60}")
    print(f"  Multi-Tool AI Agent — Training")
    print(f"{'='*60}")
    print(f"  Device     : {device}")
    print(f"  Epochs     : {tcfg.epochs}")
    print(f"  Batch size : {tcfg.batch_size}")
    print(f"  LR         : {tcfg.lr}")
    print(f"  Vocab size : {mcfg.vocab_size}")
    print(f"  d_model    : {mcfg.d_model}")
    print(f"  n_layers   : {mcfg.n_layers}")
    print(f"  n_heads    : {mcfg.n_heads}")
    print(f"{'='*60}\n")

    # ---- Corpus ----
    print("Building corpus …")
    corpus = build_corpus(size=3000)
    random.shuffle(corpus)

    # ---- Tokenizer ----
    print(f"Training BPE tokenizer (vocab_size={mcfg.vocab_size}) …")
    tokenizer = BPETokenizer(vocab_size=mcfg.vocab_size)
    tokenizer.train(corpus)
    print(f"  Tokenizer vocabulary: {len(tokenizer)} tokens")

    # ---- Encode ----
    encoded = [
        tokenizer.encode(text, add_bos=True, add_eos=True)
        for text in corpus
    ]
    print(f"  Encoded {len(encoded)} sequences")

    # ---- Dataset / DataLoader ----
    seq_len = min(mcfg.max_seq_len, 64)          # short sequences for fast training
    dataset = TextDataset(encoded, seq_len=seq_len, pad_id=tokenizer.pad_id)
    loader  = DataLoader(
        dataset,
        batch_size  = tcfg.batch_size,
        shuffle     = True,
        drop_last   = True,
        num_workers = 0,
    )
    print(f"  Dataset: {len(dataset)} examples | {len(loader)} batches/epoch\n")

    # ---- Model ----
    # Update vocab_size to match actual tokenizer
    mcfg.vocab_size = len(tokenizer)
    model = TransformerLM(mcfg).to(device)
    print(f"Model parameters : {model.num_params():,}\n")

    # ---- Optimizer + Loss ----
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = tcfg.lr,
        weight_decay = tcfg.weight_decay,
        betas        = (0.9, 0.95),
    )
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    total_steps = len(loader) * tcfg.epochs
    step        = 0
    best_loss   = float("inf")

    os.makedirs(tcfg.save_dir, exist_ok=True)

    # ---- Training ----
    for epoch in range(1, tcfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        pbar = tqdm(loader, desc=f"Epoch {epoch:02d}/{tcfg.epochs}", leave=True)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)

            # LR warmup
            lr = get_lr(step, tcfg.warmup_steps, total_steps, tcfg.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Forward
            logits = model(x)                      # (B, T, V)
            B, T, V = logits.shape
            loss = criterion(logits.view(B * T, V), y.view(B * T))

            # Backward
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            optimizer.step()

            step       += 1
            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{lr:.2e}"})

        avg_loss = epoch_loss / len(loader)
        elapsed  = time.time() - t0
        print(
            f"  Epoch {epoch:02d} | avg_loss={avg_loss:.4f} "
            f"| time={elapsed:.1f}s | lr={lr:.2e}"
        )

        # Save best checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            ckpt_path = os.path.join(tcfg.save_dir, "best_model.pt")
            torch.save(
                {
                    "epoch":      epoch,
                    "step":       step,
                    "model":      model.state_dict(),
                    "optimizer":  optimizer.state_dict(),
                    "loss":       best_loss,
                    "model_cfg":  mcfg.__dict__,
                },
                ckpt_path,
            )

        # Always save latest
        torch.save(
            {
                "epoch":     epoch,
                "step":      step,
                "model":     model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "loss":      avg_loss,
                "model_cfg": mcfg.__dict__,
            },
            os.path.join(tcfg.save_dir, "latest_model.pt"),
        )

    # ---- Save tokenizer ----
    tok_path = os.path.join(tcfg.save_dir, "tokenizer")
    tokenizer.save(tok_path)
    print(f"\nTokenizer saved  → {tok_path}/")
    print(f"Best checkpoint  → {tcfg.save_dir}/best_model.pt")
    print(f"Best train loss  : {best_loss:.4f}")
    print("\n✅ Training complete. Run  python chat.py  to start the agent.\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Transformer LM")
    parser.add_argument("--epochs",     type=int,   default=cfg.train.epochs,     help="Training epochs")
    parser.add_argument("--batch-size", type=int,   default=cfg.train.batch_size, help="Batch size")
    parser.add_argument("--lr",         type=float, default=cfg.train.lr,         help="Peak learning rate")
    args = parser.parse_args()
    train(args)
