"""
model/tokenizer.py
------------------
Character-level + word-level BPE tokenizer built from scratch.

Implements:
  - BPE merge learning (train)
  - Encode / decode
  - Save / load vocabulary to disk
  - Special tokens: <PAD>, <BOS>, <EOS>, <UNK>
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple


class BPETokenizer:
    """
    Minimal Byte-Pair Encoding tokenizer.

    Steps
    -----
    1. Pre-tokenise on whitespace into word tokens.
    2. Represent every word as a sequence of characters separated by spaces,
       with a special end-of-word marker '▁'.
    3. Iteratively merge the most frequent adjacent symbol pair.
    4. Encode / decode using the learned vocabulary + merge list.
    """

    PAD   = "<PAD>"
    BOS   = "<BOS>"
    EOS   = "<EOS>"
    UNK   = "<UNK>"
    SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]

    def __init__(self, vocab_size: int = 8000):
        self.vocab_size   = vocab_size
        self.token2id: Dict[str, int]  = {}
        self.id2token: Dict[int, str]  = {}
        self.merges: List[Tuple[str, str]] = []   # ordered merge list
        self._merge_set: Dict[Tuple[str, str], int] = {}  # pair -> priority

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, texts: List[str]) -> None:
        """Learn BPE merges from a list of text strings."""
        # Pre-tokenise: split on whitespace, convert to char sequences
        word_freq: Counter = Counter()
        for text in texts:
            for word in re.findall(r"\S+", text.lower()):
                word_freq[word] += 1

        # Represent each word as a tuple of characters + end-of-word marker
        vocab: Dict[Tuple[str, ...], int] = {}
        for word, freq in word_freq.items():
            chars = tuple(list(word) + ["▁"])
            vocab[chars] = freq

        # Seed token → id with all unique characters
        all_chars: set = set()
        for word_chars in vocab:
            all_chars.update(word_chars)

        self.token2id = {}
        for sp in self.SPECIAL_TOKENS:
            self.token2id[sp] = len(self.token2id)
        for ch in sorted(all_chars):
            if ch not in self.token2id:
                self.token2id[ch] = len(self.token2id)

        # BPE merge loop
        self.merges = []
        while len(self.token2id) < self.vocab_size:
            pair_freq = self._get_pair_freqs(vocab)
            if not pair_freq:
                break
            best_pair = max(pair_freq, key=pair_freq.get)
            if pair_freq[best_pair] < 2:
                break
            new_token = "".join(best_pair)
            self.token2id[new_token] = len(self.token2id)
            self.merges.append(best_pair)
            vocab = self._merge_vocab(vocab, best_pair, new_token)

        self.id2token   = {v: k for k, v in self.token2id.items()}
        self._merge_set = {pair: i for i, pair in enumerate(self.merges)}

    @staticmethod
    def _get_pair_freqs(
        vocab: Dict[Tuple[str, ...], int]
    ) -> Counter:
        pairs: Counter = Counter()
        for word_chars, freq in vocab.items():
            for a, b in zip(word_chars, word_chars[1:]):
                pairs[(a, b)] += freq
        return pairs

    @staticmethod
    def _merge_vocab(
        vocab: Dict[Tuple[str, ...], int],
        pair: Tuple[str, str],
        replacement: str,
    ) -> Dict[Tuple[str, ...], int]:
        new_vocab: Dict[Tuple[str, ...], int] = {}
        a, b = pair
        for word_chars, freq in vocab.items():
            new_chars: List[str] = []
            i = 0
            while i < len(word_chars):
                if (
                    i < len(word_chars) - 1
                    and word_chars[i] == a
                    and word_chars[i + 1] == b
                ):
                    new_chars.append(replacement)
                    i += 2
                else:
                    new_chars.append(word_chars[i])
                    i += 1
            new_vocab[tuple(new_chars)] = freq
        return new_vocab

    # ------------------------------------------------------------------
    # Encode / Decode
    # ------------------------------------------------------------------

    def _tokenise_word(self, word: str) -> List[str]:
        """Apply learned merges to a single word."""
        symbols = list(word) + ["▁"]
        if not self.merges:
            return symbols
        # Apply merges in priority order
        changed = True
        while changed:
            changed = False
            new_symbols: List[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1:
                    pair = (symbols[i], symbols[i + 1])
                    if pair in self._merge_set:
                        new_symbols.append(symbols[i] + symbols[i + 1])
                        i += 2
                        changed = True
                        continue
                new_symbols.append(symbols[i])
                i += 1
            symbols = new_symbols
        return symbols

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.token2id[self.BOS])
        unk_id = self.token2id[self.UNK]
        for word in re.findall(r"\S+", text.lower()):
            for tok in self._tokenise_word(word):
                ids.append(self.token2id.get(tok, unk_id))
            ids.append(self.token2id.get(" ", unk_id))   # space between words
        if add_eos:
            ids.append(self.token2id[self.EOS])
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        special = set(self.SPECIAL_TOKENS) if skip_special else set()
        tokens: List[str] = []
        for i in ids:
            tok = self.id2token.get(i, self.UNK)
            if tok in special:
                continue
            tokens.append(tok)
        text = "".join(tokens)
        # Remove end-of-word markers and restore spaces
        text = text.replace("▁", " ").strip()
        return text

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(self.token2id, f, ensure_ascii=False, indent=2)
        with open(os.path.join(path, "merges.json"), "w", encoding="utf-8") as f:
            json.dump(self.merges, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str, vocab_size: int = 8000) -> "BPETokenizer":
        tok = cls(vocab_size=vocab_size)
        with open(os.path.join(path, "vocab.json"), "r", encoding="utf-8") as f:
            tok.token2id = json.load(f)
        with open(os.path.join(path, "merges.json"), "r", encoding="utf-8") as f:
            raw = json.load(f)
            tok.merges = [tuple(p) for p in raw]
        tok.id2token   = {v: k for k, v in tok.token2id.items()}
        tok._merge_set = {pair: i for i, pair in enumerate(tok.merges)}
        return tok

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def pad_id(self) -> int:
        return self.token2id[self.PAD]

    @property
    def bos_id(self) -> int:
        return self.token2id[self.BOS]

    @property
    def eos_id(self) -> int:
        return self.token2id[self.EOS]

    @property
    def unk_id(self) -> int:
        return self.token2id[self.UNK]

    def __len__(self) -> int:
        return len(self.token2id)
