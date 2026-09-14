"""Dataset and DataLoader integration for the Transformer data pipeline."""

from collections.abc import Sequence
from functools import partial

import torch
from torch.utils.data import DataLoader, Dataset

from .collate import TransformerBatch, collate_sequences
from .preprocess import preprocess_data
from .sequence import PreparedSequence, prepare_pair
from .tokenizer import VocabularyTokenizer


class PreparedSequenceDataset(Dataset[PreparedSequence]):
    """Indexable collection of prepared Transformer sequences."""

    def __init__(self, examples: Sequence[PreparedSequence]):
        self._examples = list(examples)

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> PreparedSequence:
        return self._examples[index]


def build_sequence_dataset(
    data: dict[str, list[dict[str, str]]],
    split: str,
    source_tokenizer: VocabularyTokenizer,
    target_tokenizer: VocabularyTokenizer,
    *,
    max_source_length: int | None = None,
    max_target_length: int | None = None,
    limit: int | None = None,
    preprocessed: bool = False,
) -> PreparedSequenceDataset:
    """Prepare one split and expose it as a PyTorch Dataset.

    By default ``data`` is raw loader output. Set ``preprocessed=True`` only
    when normalization has already been applied by the caller.
    """
    if split not in data:
        raise KeyError(f"Unknown split: {split}")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")

    examples = data[split]
    if not preprocessed:
        examples = preprocess_data({split: examples})[split]
    if limit is not None:
        examples = examples[:limit]

    prepared = [
        prepare_pair(
            item["src"],
            item["tgt"],
            source_tokenizer,
            target_tokenizer,
            max_source_length=max_source_length,
            max_target_length=max_target_length,
        )
        for item in examples
    ]
    return PreparedSequenceDataset(prepared)


def build_dataloader(
    dataset: PreparedSequenceDataset,
    *,
    batch_size: int,
    src_pad_id: int,
    tgt_pad_id: int,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader[TransformerBatch]:
    """Create a CPU-compatible DataLoader with dynamic batch collation."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=partial(
            collate_sequences, src_pad_id=src_pad_id, tgt_pad_id=tgt_pad_id
        ),
    )


def first_batch(loader: DataLoader[TransformerBatch]) -> TransformerBatch:
    """Return one batch for a cheap CPU smoke test."""
    try:
        return next(iter(loader))
    except StopIteration as error:
        raise ValueError("Cannot get a batch from an empty DataLoader") from error
