"""Deterministic whitespace tokenizer for the EN-VI baseline."""

from collections import Counter
import json
from dataclasses import dataclass, field
from pathlib import Path


PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SPECIAL_TOKENS = (PAD, BOS, EOS, UNK)


@dataclass
class VocabularyTokenizer:
    """A small vocabulary tokenizer built from training text only."""

    token_to_id: dict[str, int]
    id_to_token: dict[int, str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.id_to_token = {
            token_id: token for token, token_id in self.token_to_id.items()
        }
        if len(self.id_to_token) != len(self.token_to_id):
            raise ValueError("Vocabulary IDs must be unique")
        missing = [token for token in SPECIAL_TOKENS if token not in self.token_to_id]
        if missing:
            raise ValueError(f"Missing special tokens: {missing}")

    @classmethod
    def train(
        cls,
        texts: list[str],
        *,
        min_frequency: int = 1,
        max_vocabulary_size: int | None = None,
    ) -> "VocabularyTokenizer":
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")
        if max_vocabulary_size is not None:
            if max_vocabulary_size < len(SPECIAL_TOKENS):
                raise ValueError("max_vocabulary_size cannot remove special tokens")

        frequencies = Counter(token for text in texts for token in text.split())
        candidates = sorted(
            (
                (token, frequency)
                for token, frequency in frequencies.items()
                if frequency >= min_frequency and token not in SPECIAL_TOKENS
            ),
            key=lambda item: (-item[1], item[0]),
        )
        if max_vocabulary_size is not None:
            candidates = candidates[: max_vocabulary_size - len(SPECIAL_TOKENS)]

        tokens = list(SPECIAL_TOKENS) + [token for token, _ in candidates]
        return cls({token: index for index, token in enumerate(tokens)})

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK]

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        tokens = [self.token_to_id.get(token, self.unk_id) for token in text.split()]
        if add_special_tokens:
            return [self.bos_id, *tokens, self.eos_id]
        return tokens

    def decode(self, token_ids: list[int], *, remove_special_tokens: bool = True) -> str:
        tokens = [self.id_to_token.get(token_id, UNK) for token_id in token_ids]
        if remove_special_tokens:
            tokens = [token for token in tokens if token not in SPECIAL_TOKENS]
        return " ".join(tokens)

    def save(self, path: str | Path) -> None:
        """Save the exact token-to-ID mapping as UTF-8 JSON."""
        output_path = Path(path)
        output_path.write_text(
            json.dumps(
                {"token_to_id": self.token_to_id},
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "VocabularyTokenizer":
        """Load a tokenizer saved by :meth:`save`."""
        input_path = Path(path)
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        return cls(
            {token: int(token_id) for token, token_id in payload["token_to_id"].items()}
        )

    def __len__(self) -> int:
        return len(self.token_to_id)
