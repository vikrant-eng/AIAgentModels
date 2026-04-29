"""
model/tokenizer.py  (v2)
------------------------
BPE tokenizer — now with SEP special token and JSON-aware vocabulary seeding.
Special tokens: <PAD>=0  <BOS>=1  <EOS>=2  <UNK>=3  <SEP>=4
"""
from __future__ import annotations
import json, os, re
from collections import Counter
from typing import Dict, List, Tuple


class BPETokenizer:
    PAD = "<PAD>"; BOS = "<BOS>"; EOS = "<EOS>"
    UNK = "<UNK>"; SEP = "<SEP>"
    SPECIAL_TOKENS = [PAD, BOS, EOS, UNK, SEP]

    def __init__(self, vocab_size: int = 4000):
        self.vocab_size  = vocab_size
        self.token2id: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self._merge_set: Dict[Tuple[str, str], int] = {}

    # ── training ──────────────────────────────────────────────────────────
    def train(self, texts: List[str]) -> None:
        word_freq: Counter = Counter()
        for text in texts:
            for word in re.findall(r"\S+", text.lower()):
                word_freq[word] += 1

        vocab: Dict[Tuple[str, ...], int] = {
            tuple(list(w) + ["▁"]): f for w, f in word_freq.items()
        }

        all_chars: set = set()
        for wc in vocab:
            all_chars.update(wc)

        self.token2id = {}
        for sp in self.SPECIAL_TOKENS:
            self.token2id[sp] = len(self.token2id)
        # Seed JSON structure chars first so they always get an ID
        for ch in ['{','}','[',']',':','"',',',' ','\\']:
            if ch not in self.token2id:
                self.token2id[ch] = len(self.token2id)
        for ch in sorted(all_chars):
            if ch not in self.token2id:
                self.token2id[ch] = len(self.token2id)

        self.merges = []
        while len(self.token2id) < self.vocab_size:
            pair_freq = self._pair_freqs(vocab)
            if not pair_freq:
                break
            best = max(pair_freq, key=pair_freq.get)
            if pair_freq[best] < 2:
                break
            merged = "".join(best)
            self.token2id[merged] = len(self.token2id)
            self.merges.append(best)
            vocab = self._merge_vocab(vocab, best, merged)

        self.id2token   = {v: k for k, v in self.token2id.items()}
        self._merge_set = {p: i for i, p in enumerate(self.merges)}

    @staticmethod
    def _pair_freqs(vocab):
        pairs: Counter = Counter()
        for wc, f in vocab.items():
            for a, b in zip(wc, wc[1:]):
                pairs[(a, b)] += f
        return pairs

    @staticmethod
    def _merge_vocab(vocab, pair, repl):
        a, b = pair
        out = {}
        for wc, f in vocab.items():
            new, i = [], 0
            while i < len(wc):
                if i < len(wc)-1 and wc[i]==a and wc[i+1]==b:
                    new.append(repl); i += 2
                else:
                    new.append(wc[i]); i += 1
            out[tuple(new)] = f
        return out

    # ── encode / decode ───────────────────────────────────────────────────
    def _tokenise_word(self, word: str) -> List[str]:
        syms = list(word) + ["▁"]
        changed = True
        while changed:
            changed = False; new = []; i = 0
            while i < len(syms):
                if i < len(syms)-1 and (syms[i], syms[i+1]) in self._merge_set:
                    new.append(syms[i]+syms[i+1]); i += 2; changed = True
                else:
                    new.append(syms[i]); i += 1
            syms = new
        return syms

    def encode(self, text: str, add_bos=True, add_eos=True) -> List[int]:
        ids = [self.bos_id] if add_bos else []
        unk = self.unk_id
        for word in re.findall(r"\S+", text.lower()):
            for tok in self._tokenise_word(word):
                ids.append(self.token2id.get(tok, unk))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int], skip_special=True) -> str:
        skip = set(self.SPECIAL_TOKENS) if skip_special else set()
        toks = [self.id2token.get(i, self.UNK) for i in ids
                if self.id2token.get(i, self.UNK) not in skip]
        return "".join(toks).replace("▁", " ").strip()

    # ── persistence ───────────────────────────────────────────────────────
    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path,"vocab.json"),"w") as f:
            json.dump(self.token2id, f, ensure_ascii=False)
        with open(os.path.join(path,"merges.json"),"w") as f:
            json.dump(self.merges, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str, vocab_size: int = 4000) -> "BPETokenizer":
        tok = cls(vocab_size)
        with open(os.path.join(path,"vocab.json")) as f:
            tok.token2id = json.load(f)
        with open(os.path.join(path,"merges.json")) as f:
            tok.merges = [tuple(p) for p in json.load(f)]
        tok.id2token   = {v: k for k, v in tok.token2id.items()}
        tok._merge_set = {p: i for i, p in enumerate(tok.merges)}
        return tok

    @property
    def pad_id(self): return self.token2id[self.PAD]
    @property
    def bos_id(self): return self.token2id[self.BOS]
    @property
    def eos_id(self): return self.token2id[self.EOS]
    @property
    def unk_id(self): return self.token2id[self.UNK]
    @property
    def sep_id(self): return self.token2id[self.SEP]
    def __len__(self): return len(self.token2id)
