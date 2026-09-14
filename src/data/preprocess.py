"""Preprocessing orchestration for aligned EN-VI text pairs."""

from .download import SplitData
from .normalize import normalize_pair


def remove_cross_split_duplicates(
    data: SplitData,
    *,
    priority: tuple[str, ...] = ("test", "validation", "train"),
) -> tuple[SplitData, dict[str, int]]:
    """Remove duplicate pairs across splits and within each split.

    First removes duplicates within each split (keeping first occurrence),
    then removes duplicates across splits with priority:
    test > validation > train (higher priority splits keep their examples).

    Returns cleaned data and dict of removed counts per split.
    """
    # First, remove internal duplicates within each split
    cleaned: SplitData = {}
    removed = {split: 0 for split in data}
    for split, examples in data.items():
        seen = set()
        unique_examples = []
        for example in examples:
            pair = (example.get("src", ""), example.get("tgt", ""))
            if pair in seen:
                removed[split] += 1
                continue
            seen.add(pair)
            unique_examples.append(example)
        cleaned[split] = unique_examples

    # Then, remove cross-split duplicates with priority
    global_seen: set[tuple[str, str]] = set()
    for split in priority:
        if split not in cleaned:
            continue
        # First remove duplicates from lower priority splits
        unique_examples = []
        for example in cleaned[split]:
            pair = (example.get("src", ""), example.get("tgt", ""))
            if pair in global_seen:
                removed[split] += 1
                continue
            unique_examples.append(example)
        # Add to global seen only after dedup
        global_seen.update(
            (example.get("src", ""), example.get("tgt", ""))
            for example in unique_examples
        )
        cleaned[split] = unique_examples

    return cleaned, removed


def preprocess_data(data: SplitData) -> SplitData:
    """Normalize every aligned pair while preserving split boundaries.

    This function does not tokenize, pad, or create tensors. Those operations
    belong to later pipeline stages.
    """
    processed: SplitData = {}
    for split, examples in data.items():
        processed[split] = []
        for example in examples:
            if "src" not in example or "tgt" not in example:
                raise ValueError(f"Missing src/tgt fields in {split} example")
            source, target = normalize_pair(example["src"], example["tgt"])
            processed[split].append({"src": source, "tgt": target})
    return processed


def validate_split_disjointness(data: SplitData) -> None:
    """Raise when an aligned source-target pair occurs in multiple splits.

    Also warns if the same source (or same target) appears across splits
    with different translations (subtle data leakage).
    """
    seen: dict[tuple[str, str], str] = {}
    src_seen: dict[str, str] = {}  # src -> split
    tgt_seen: dict[str, str] = {}  # tgt -> split

    for split, examples in data.items():
        for example in examples:
            src = example.get("src", "")
            tgt = example.get("tgt", "")
            pair = (src, tgt)

            # Check exact pair overlap
            previous_split = seen.get(pair)
            if previous_split is not None and previous_split != split:
                raise ValueError(
                    f"Data leakage: pair appears in {previous_split} and {split}"
                )
            seen[pair] = split

            # Check src-only overlap (same source, different translation)
            prev_src_split = src_seen.get(src)
            if prev_src_split is not None and prev_src_split != split:
                import warnings
                warnings.warn(
                    f"Potential data leakage: source '{src[:50]}...' appears in "
                    f"{prev_src_split} and {split} with different translations"
                )

            # Check tgt-only overlap (same target, different source)
            prev_tgt_split = tgt_seen.get(tgt)
            if prev_tgt_split is not None and prev_tgt_split != split:
                import warnings
                warnings.warn(
                    f"Potential data leakage: target '{tgt[:50]}...' appears in "
                    f"{prev_tgt_split} and {split} with different sources"
                )

            src_seen[src] = split
            tgt_seen[tgt] = split


def iter_preprocessed(data: SplitData) -> list[dict[str, str]]:
    """Return normalized examples in split order for streaming use.

    This function is primarily for testing and debugging. For production,
    use preprocess_data() to get a SplitData structure.
    """
    result: list[dict[str, str]] = []
    for examples in data.values():
        result.extend(preprocess_data({"split": examples})["split"])
    return result
