"""
train.py  (v2 — Task Planner Model)
------------------------------------
Trains the Transformer to output structured JSON plans from natural-language.

Training format
---------------
  <BOS> [input_text] <SEP> [json_output] <EOS>

Loss is computed ONLY on output tokens (after <SEP>).
Input tokens are masked out (loss_weight = 0).

New features
------------
- Structured (input, json) dataset (60k samples)
- Train / validation split
- Validation loss loop
- Early stopping (patience-based)
- Best model saved on lowest val_loss

Run
---
    python train.py
    python train.py --epochs 20 --batch-size 64
"""

from __future__ import annotations

import argparse, math, os, random, time
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm

from config            import cfg, TrainConfig, ModelConfig
from dataset           import generate_dataset
from model.tokenizer   import BPETokenizer
from model.transformer import TransformerLM


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class AgentDataset(Dataset):
    """
    Encodes (input, json_output) pairs as:
        <BOS> input <SEP> json_output <EOS>

    Returns (input_ids, target_ids, loss_mask) where:
        loss_mask = 0  for input+SEP tokens  (no gradient)
        loss_mask = 1  for output+EOS tokens (supervised)
    """

    def __init__(
        self,
        samples: List[Tuple[str, str]],
        tokenizer: BPETokenizer,
        max_len: int,
    ):
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.examples  = []

        pad = tokenizer.pad_id
        sep = tokenizer.sep_id
        eos = tokenizer.eos_id
        bos = tokenizer.bos_id

        for inp_text, out_json in samples:
            inp_ids = tokenizer.encode(inp_text, add_bos=True,  add_eos=False)
            out_ids = tokenizer.encode(out_json, add_bos=False, add_eos=True)

            # Concatenate: [BOS inp SEP out EOS]
            sep_pos = len(inp_ids)
            ids     = inp_ids + [sep] + out_ids

            if len(ids) < 2:
                continue

            # Truncate to max_len + 1 (for x / y shift)
            ids = ids[: max_len + 1]
            ids += [pad] * (max_len + 1 - len(ids))

            x    = ids[:-1]   # input to model
            y    = ids[1:]    # next-token targets
            mask = [0] * min(sep_pos, len(x)) + \
                   [1] * max(0, len(x) - sep_pos)  # 1 after SEP

            self.examples.append((
                torch.tensor(x,    dtype=torch.long),
                torch.tensor(y,    dtype=torch.long),
                torch.tensor(mask, dtype=torch.float),
            ))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


# ─────────────────────────────────────────────────────────────────────────────
# LR schedule
# ─────────────────────────────────────────────────────────────────────────────

def get_lr(step: int, warmup: int, total: int, max_lr: float) -> float:
    if step < warmup:
        return max_lr * step / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return max_lr * 0.5 * (1.0 + math.cos(math.pi * prog))


# ─────────────────────────────────────────────────────────────────────────────
# Masked loss
# ─────────────────────────────────────────────────────────────────────────────

def masked_loss(
    logits:    torch.Tensor,   # (B, T, V)
    targets:   torch.Tensor,   # (B, T)
    mask:      torch.Tensor,   # (B, T)  float 0/1
    pad_id:    int,
) -> torch.Tensor:
    B, T, V = logits.shape
    logits_flat  = logits.view(B * T, V)
    targets_flat = targets.view(B * T)
    mask_flat    = mask.view(B * T)

    loss_per_tok = nn.functional.cross_entropy(
        logits_flat, targets_flat,
        ignore_index=pad_id,
        reduction="none",
    )
    # Apply output-only mask
    masked = loss_per_tok * mask_flat
    denom  = mask_flat.sum().clamp(min=1.0)
    return masked.sum() / denom


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model:      TransformerLM,
    loader:     DataLoader,
    device:     torch.device,
    pad_id:     int,
) -> float:
    model.eval()
    total, count = 0.0, 0
    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        logits = model(x)
        loss   = masked_loss(logits, y, mask, pad_id)
        total += loss.item()
        count += 1
    model.train()
    return total / max(count, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    mcfg: ModelConfig = cfg.model
    tcfg: TrainConfig = cfg.train

    tcfg.epochs     = args.epochs
    tcfg.batch_size = args.batch_size
    tcfg.lr         = args.lr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*62}")
    print(f"  Multi-Tool AI Agent — Task-Planner Training  (v2)")
    print(f"{'='*62}")
    print(f"  Device     : {device}")
    print(f"  Dataset    : {tcfg.dataset_size:,} synthetic samples")
    print(f"  Epochs     : {tcfg.epochs}  |  patience: {tcfg.early_stop_patience}")
    print(f"  Batch size : {tcfg.batch_size}")
    print(f"  LR (peak)  : {tcfg.lr}")
    print(f"{'='*62}\n")

    # ── Dataset ──────────────────────────────────────────────────────────
    print("Generating structured (input → JSON) dataset …")
    samples = generate_dataset(total=tcfg.dataset_size)
    print(f"  {len(samples):,} samples generated.")

    # ── Tokenizer ─────────────────────────────────────────────────────────
    print(f"Training BPE tokenizer (vocab_size={mcfg.vocab_size}) …")
    all_texts = [f"{inp} {out}" for inp, out in samples]
    tokenizer = BPETokenizer(vocab_size=mcfg.vocab_size)
    tokenizer.train(all_texts)
    print(f"  Vocabulary: {len(tokenizer)} tokens  "
          f"(SEP id={tokenizer.sep_id})")

    # ── Encode & split ────────────────────────────────────────────────────
    seq_len = min(mcfg.max_seq_len, 128)
    full_ds = AgentDataset(samples, tokenizer, max_len=seq_len)
    val_n   = int(len(full_ds) * tcfg.val_split)
    trn_n   = len(full_ds) - val_n
    trn_ds, val_ds = random_split(full_ds, [trn_n, val_n])

    trn_loader = DataLoader(trn_ds, batch_size=tcfg.batch_size,
                            shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=tcfg.batch_size * 2,
                            shuffle=False, drop_last=False, num_workers=0)

    print(f"  Train: {trn_n:,} | Val: {val_n:,} | "
          f"Batches/epoch: {len(trn_loader)}\n")

    # ── Model ─────────────────────────────────────────────────────────────
    mcfg.vocab_size = len(tokenizer)
    model = TransformerLM(mcfg).to(device)
    print(f"  Parameters: {model.num_params():,}\n")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg.lr, weight_decay=tcfg.weight_decay, betas=(0.9, 0.95),
    )

    total_steps  = len(trn_loader) * tcfg.epochs
    step         = 0
    best_val     = float("inf")
    patience_ctr = 0
    os.makedirs(tcfg.save_dir, exist_ok=True)

    # ── Loop ──────────────────────────────────────────────────────────────
    for epoch in range(1, tcfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        pbar = tqdm(trn_loader, desc=f"Epoch {epoch:02d}/{tcfg.epochs}", leave=True)
        for x, y, mask in pbar:
            x, y, mask = x.to(device), y.to(device), mask.to(device)

            lr = get_lr(step, tcfg.warmup_steps, total_steps, tcfg.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            logits = model(x)
            loss   = masked_loss(logits, y, mask, tokenizer.pad_id)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            optimizer.step()

            step       += 1
            epoch_loss += loss.item()
            pbar.set_postfix({"trn": f"{loss.item():.4f}", "lr": f"{lr:.1e}"})

        avg_trn = epoch_loss / len(trn_loader)
        avg_val = evaluate(model, val_loader, device, tokenizer.pad_id)
        elapsed = time.time() - t0

        improved = "✓" if avg_val < best_val else " "
        print(
            f"  {improved} Epoch {epoch:02d} | "
            f"trn={avg_trn:.4f}  val={avg_val:.4f} | "
            f"time={elapsed:.1f}s | lr={lr:.1e}"
        )

        # ── Checkpoint ────────────────────────────────────────────────────
        ckpt = {
            "epoch": epoch, "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_loss": avg_val, "trn_loss": avg_trn,
            "model_cfg": mcfg.__dict__,
        }
        torch.save(ckpt, os.path.join(tcfg.save_dir, "latest_model.pt"))

        if avg_val < best_val:
            best_val     = avg_val
            patience_ctr = 0
            torch.save(ckpt, os.path.join(tcfg.save_dir, "best_model.pt"))
        else:
            patience_ctr += 1
            if patience_ctr >= tcfg.early_stop_patience:
                print(f"\n  ⚡ Early stopping at epoch {epoch} "
                      f"(no val improvement for {tcfg.early_stop_patience} epochs).")
                break

    # ── Save tokenizer ────────────────────────────────────────────────────
    tok_path = os.path.join(tcfg.save_dir, "tokenizer")
    tokenizer.save(tok_path)

    print(f"\n  Tokenizer → {tok_path}/")
    print(f"  Best model → {tcfg.save_dir}/best_model.pt")
    print(f"  Best val loss : {best_val:.4f}")
    print("\n✅ Training complete. Run  python chat.py  to start the agent.\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Task-Planner Model")
    parser.add_argument("--epochs",     type=int,   default=cfg.train.epochs)
    parser.add_argument("--batch-size", type=int,   default=cfg.train.batch_size)
    parser.add_argument("--lr",         type=float, default=cfg.train.lr)
    train(parser.parse_args())
