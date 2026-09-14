"""Convert normalized EN-VI text pairs into Transformer token sequences."""

from typing import TypedDict

from .tokenizer import VocabularyTokenizer


class PreparedSequence(TypedDict):
    src_ids: list[int]
    tgt_input_ids: list[int]
    tgt_labels: list[int]
    src_length: int
    tgt_length: int
    src_truncated: bool
    tgt_truncated: bool


def _encode_with_limit(
    tokenizer: VocabularyTokenizer,
    text: str,
    max_length: int | None,
) -> tuple[list[int], bool]:
    if max_length is not None and max_length < 2:
        raise ValueError("max_length must allow BOS and EOS")

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    truncated = False
    if max_length is not None:
        truncated = len(token_ids) > max_length - 2
        token_ids = token_ids[: max_length - 2]
    return [tokenizer.bos_id, *token_ids, tokenizer.eos_id], truncated


def prepare_pair(
    source: str,
    target: str,
    source_tokenizer: VocabularyTokenizer,
    target_tokenizer: VocabularyTokenizer,
    *,
    max_source_length: int | None = None,
    max_target_length: int | None = None,
) -> PreparedSequence:
    """Prepare one pair for teacher-forced Transformer training.

    ``max_target_length`` includes BOS and EOS. The decoder input excludes the
    final EOS, while labels exclude the initial BOS, so both have equal length.
    """
    source_ids, source_truncated = _encode_with_limit(
        source_tokenizer, source, max_source_length
    )
    target_ids, target_truncated = _encode_with_limit(
        target_tokenizer, target, max_target_length
    )
    target_input_ids = target_ids[:-1]
    target_labels = target_ids[1:]

    return {
        "src_ids": source_ids,
        "tgt_input_ids": target_input_ids,
        "tgt_labels": target_labels,
        "src_length": len(source_ids),
        "tgt_length": len(target_input_ids),
        "src_truncated": source_truncated,
        "tgt_truncated": target_truncated,
    }
