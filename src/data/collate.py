"""Batch collation and attention masks for prepared Transformer sequences."""

from typing import TypedDict

import torch
from torch.nn.utils.rnn import pad_sequence

from .sequence import PreparedSequence

LABEL_IGNORE_INDEX = -100


class TransformerBatch(TypedDict):
    src_ids: torch.Tensor
    tgt_input_ids: torch.Tensor
    tgt_labels: torch.Tensor
    src_padding_mask: torch.Tensor
    tgt_padding_mask: torch.Tensor
    tgt_causal_mask: torch.Tensor


def _padding_mask(sequence_batch: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Return True at padded positions, matching PyTorch Transformer semantics."""
    return sequence_batch.eq(pad_id)


def _causal_mask(length: int) -> torch.Tensor:
    """Block each target position from attending to future positions."""
    return torch.triu(torch.ones((length, length), dtype=torch.bool), diagonal=1)


def collate_sequences(
    examples: list[PreparedSequence],
    *,
    src_pad_id: int,
    tgt_pad_id: int,
) -> TransformerBatch:
    """Pad prepared examples and construct source/target attention masks."""
    if not examples:
        raise ValueError("Cannot collate an empty batch")

    src_ids = pad_sequence(
        [torch.tensor(example["src_ids"], dtype=torch.long) for example in examples],
        batch_first=True,
        padding_value=src_pad_id,
    )
    tgt_input_ids = pad_sequence(
        [
            torch.tensor(example["tgt_input_ids"], dtype=torch.long)
            for example in examples
        ],
        batch_first=True,
        padding_value=tgt_pad_id,
    )
    tgt_labels = pad_sequence(
        [torch.tensor(example["tgt_labels"], dtype=torch.long) for example in examples],
        batch_first=True,
        padding_value=LABEL_IGNORE_INDEX,
    )

    return {
        "src_ids": src_ids,
        "tgt_input_ids": tgt_input_ids,
        "tgt_labels": tgt_labels,
        "src_padding_mask": _padding_mask(src_ids, src_pad_id),
        "tgt_padding_mask": _padding_mask(tgt_input_ids, tgt_pad_id),
        "tgt_causal_mask": _causal_mask(tgt_input_ids.size(1)),
    }
