"""Load the prepared IWSLT'15 English-Vietnamese text dataset."""

from pathlib import Path
from typing import Dict, List
import unicodedata
import os


# Lazy loader for DEFAULT_DATA_DIR to avoid crashing on import
class _LazyDataDir:
    """Lazily resolve DEFAULT_DATA_DIR only when actually accessed."""

    def __init__(self) -> None:
        self._resolved: Path | None = None

    def _get_path(self) -> Path:
        if self._resolved is not None:
            return self._resolved

        env_dir = os.environ.get("DATH_DATA_DIR")
        if env_dir:
            self._resolved = Path(env_dir).expanduser().resolve()
            return self._resolved

        # Try common project layouts
        this_file = Path(__file__).resolve()
        candidates = [
            this_file.parents[4] / "iwslt15_en_vi",
            this_file.parents[3] / "iwslt15_en_vi",
            this_file.parents[2] / "iwslt15_en_vi",
            Path(__file__).parent.parent / "iwslt15_en_vi",
            Path.cwd() / "iwslt15_en_vi",
        ]
        for candidate in candidates:
            if candidate.is_dir():
                self._resolved = candidate
                return self._resolved

        raise FileNotFoundError(
            f"Cannot find data directory 'iwslt15_en_vi'. "
            f"Set DATH_DATA_DIR environment variable to point to the directory containing "
            f"train.en, train.vi, tst2012.en, tst2012.vi, tst2013.en, tst2013.vi. "
            f"Searched: {[str(c) for c in candidates]}"
        )

    def __fspath__(self) -> str:
        return str(self._get_path())

    def __str__(self) -> str:
        return str(self._get_path())

    def __repr__(self) -> str:
        return repr(self._get_path())


# DATH_DATA_DIR makes the loader portable after the repository is cloned.
# If not set, try to infer from common project layouts.
# Use lazy loader to avoid crashing on module import
DEFAULT_DATA_DIR = "data/iwslt15_en_vi"

SplitData = Dict[str, List[dict[str, str]]]
DropStats = Dict[str, Dict[str, int]]


def _is_empty_text(text: str) -> bool:
    """Check if text is empty or contains only Unicode combining marks.

    Whitespace is NOT treated as empty - callers must strip() beforehand.
    This matches the behavior used in load_iwslt_data_with_stats() where
    all lines are already stripped before calling this function.

    Args:
        text: The text to check (should already be stripped).

    Returns:
        True if text is empty or contains only combining marks.
    """
    return not text or not any(
        not unicodedata.category(character).startswith("M")
        for character in text
    )


def load_iwslt_data(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    strict: bool = False,
) -> SplitData:
    """Load aligned data while preserving the original public API."""
    data, _ = load_iwslt_data_with_stats(data_dir, strict=strict)
    return data


def load_iwslt_data_with_stats(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    strict: bool = False,
) -> tuple[SplitData, DropStats]:
    """Load aligned English-Vietnamese pairs for each official split.

    Args:
        data_dir: Directory containing train.en/train.vi, tst2012.en/tst2012.vi,
            and tst2013.en/tst2013.vi.
        strict: If true, raise on a pair where only one language is empty;
            otherwise drop that malformed pair.

    Returns:
        A tuple containing the split mapping and per-split drop statistics.

    Raises:
        FileNotFoundError: If the data directory or a required file is missing.
        ValueError: If a split has mismatched line counts or empty sentences.
    """
    data_path = Path(data_dir).expanduser().resolve()
    if not data_path.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_path}")

    split_files = {
        "train": ("train.en", "train.vi"),
        "validation": ("tst2012.en", "tst2012.vi"),
        "test": ("tst2013.en", "tst2013.vi"),
    }
    data: SplitData = {}
    drop_stats: DropStats = {
        split: {"paired_empty": 0, "one_sided_empty": 0}
        for split in split_files
    }

    for split, (src_name, tgt_name) in split_files.items():
        src_path = data_path / src_name
        tgt_path = data_path / tgt_name
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing source file: {src_path}")
        if not tgt_path.is_file():
            raise FileNotFoundError(f"Missing target file: {tgt_path}")

        with src_path.open(encoding="utf-8") as src_file:
            src_lines = [line.strip() for line in src_file]
        with tgt_path.open(encoding="utf-8") as tgt_file:
            tgt_lines = [line.strip() for line in tgt_file]

        if len(src_lines) != len(tgt_lines):
            raise ValueError(
                f"Mismatched line counts for {split}: "
                f"{len(src_lines)} source vs {len(tgt_lines)} target"
            )
        pairs = []
        for line_number, (source, target) in enumerate(
            zip(src_lines, tgt_lines), start=1
        ):
            source_empty = _is_empty_text(source)
            target_empty = _is_empty_text(target)
            if source_empty and target_empty:
                drop_stats[split]["paired_empty"] += 1
                continue
            if source_empty or target_empty:
                drop_stats[split]["one_sided_empty"] += 1
                if not strict:
                    continue
                raise ValueError(
                    f"Only one side is empty in {split} at line {line_number}"
                )
            pairs.append({"src": source, "tgt": target})

        data[split] = pairs

    return data, drop_stats


def print_stats(data: SplitData) -> None:
    """Print basic split statistics for a smoke check."""
    total = 0
    for split, examples in data.items():
        count = len(examples)
        total += count
        avg_src = sum(len(item["src"].split()) for item in examples) / count
        avg_tgt = sum(len(item["tgt"].split()) for item in examples) / count
        print(
            f"{split:12s}: {count:6d} samples | "
            f"avg_src: {avg_src:.1f} | avg_tgt: {avg_tgt:.1f}"
        )
    print(f"{'total':12s}: {total:6d} samples")

import urllib.request

def download_iwslt15_files(target_dir: Path):
    """If dont have iwslt, automate download."""
    base_url = "https://nlp.stanford.edu/projects/nmt/data/iwslt15.en-vi/{}"
    files = [
        "train.en", "train.vi",
        "tst2012.en", "tst2012.vi",
        "tst2013.en", "tst2013.vi"
    ]
    target_dir.mkdir(parents=True, exist_ok=True)
    for filename in files:
        file_path = target_dir / filename
        if not file_path.exists():
            url = base_url.format(filename)
            print(f"Downloading {filename} from {url}...")
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as resp, open(file_path, 'wb') as out_f:
                out_f.write(resp.read())
            print(f"Đã lưu: {file_path}")

if __name__ == "__main__":
    data_dir = "data/iwslt15_en_vi"
    #download_iwslt15_files(data_dir)
    loaded_data = load_iwslt_data(data_dir=data_dir)
    print_stats(loaded_data)
    print(loaded_data["train"][0])
