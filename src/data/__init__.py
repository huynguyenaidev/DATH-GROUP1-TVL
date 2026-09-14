"""EN-VI dataset pipeline for Transformer training."""

from .download import load_iwslt_data, load_iwslt_data_with_stats, print_stats
from .normalize import normalize_pair, normalize_text
from .tokenizer import VocabularyTokenizer
from .preprocess import (
    preprocess_data,
    remove_cross_split_duplicates,
    validate_split_disjointness,
    iter_preprocessed,
)
from .sequence import prepare_pair, PreparedSequence
from .collate import collate_sequences, TransformerBatch, LABEL_IGNORE_INDEX
from .dataloader import build_dataloader, build_sequence_dataset

__all__ = [
    # download
    "load_iwslt_data",
    "load_iwslt_data_with_stats",
    "print_stats",
    # normalize
    "normalize_pair",
    "normalize_text",
    # tokenizer
    "VocabularyTokenizer",
    # preprocess
    "preprocess_data",
    "remove_cross_split_duplicates",
    "validate_split_disjointness",
    "iter_preprocessed",
    # sequence
    "prepare_pair",
    "PreparedSequence",
    # collate
    "collate_sequences",
    "TransformerBatch",
    "LABEL_IGNORE_INDEX",
    # dataloader
    "build_dataloader",
    "build_sequence_dataset",
]