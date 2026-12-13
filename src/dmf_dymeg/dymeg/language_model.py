"""Controlled LM seed, text dataset and causal-LM collation.

Torch is imported only when a seed or collator is used; no model is loaded on import.
"""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class TextDataset:

    def __init__(self, texts: list[str], tokenizer, *, max_length: int):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        return self.tokenizer(
            self.texts[idx], truncation=True, max_length=self.max_length, padding=False
        )


def make_collate(tokenizer):

    def collate(batch: list[dict]) -> dict:
        import torch  # noqa: F401 -- tokenizer.pad(..., return_tensors="pt") requires this backend.

        tokenizer.padding_side = "right"
        padded = tokenizer.pad(batch, return_tensors="pt")
        labels = padded["input_ids"].clone()
        labels[padded["attention_mask"] == 0] = -100
        padded["labels"] = labels
        return padded

    return collate
