"""Deterministic text normalization for the EN-VI dataset."""

import html
import re
import unicodedata


_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize markup, Unicode composition, and whitespace.

    Vietnamese diacritics are preserved. The function does not lowercase text
    or alter punctuation because those decisions belong to the tokenizer/model
    experiment configuration.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    normalized = html.unescape(text)
    normalized = unicodedata.normalize("NFC", normalized)
    return _WHITESPACE.sub(" ", normalized).strip()


def normalize_pair(source: str, target: str) -> tuple[str, str]:
    """Normalize one aligned source-target pair without changing alignment."""
    normalized_source = normalize_text(source)
    normalized_target = normalize_text(target)
    if not normalized_source or not normalized_target:
        raise ValueError("A normalized pair must contain two non-empty strings")
    return normalized_source, normalized_target
