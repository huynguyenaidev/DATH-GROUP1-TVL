# EN-VI Dataset Pipeline - Training Team Guide

## Overview

This document describes the complete dataset pipeline ready for the training team to take over. All preprocessing is deterministic, reproducible, and tested.

## Design Philosophy

### Why this design?

The goal: Build a reproducible, data-leakage-free dataset pipeline that hands clean batches to a custom Transformer implementation.

**Key principles:**
1. Separation of concerns: Each module does one job (download -> normalize -> preprocess -> tokenize -> prepare -> collate -> dataloader)
2. Deterministic: Same input always produces same output (no random ordering, sorted vocab)
3. No implicit dependencies: Every step is explicit, no hidden transformations
4. Test first: All edge cases are tested before production use

### Why these specific design choices?

| Decision | Reason |
|----------|--------|
| Vocabulary built only from train split | Prevent test leakage - model should never see test words during training |
| Token IDs fixed: PAD=0, BOS=1, EOS=2, UNK=3 | Consistent interface - model knows exactly what each ID means |
| Deduplication priority: test > validation > train | Higher priority splits keep their examples, train loses duplicates |
| NFC Unicode normalization | Vietnamese diacritics use combining marks; NFC ensures consistent representation |
| Teacher-forcing shift by one | Standard Transformer training |
| -100 for padded labels | PyTorch default ignore_index for CrossEntropyLoss |

## Source Data

**Dataset**: IWSLT'15 English-Vietnamese (Stanford)
**Mirror**: https://github.com/stefan-it/nmt-en-vi
**Archives**: train-en-vi.tgz, dev-2012-en-vi.tgz, test-2013-en-vi.tgz

## Required Directory Structure

iwslt15_en_vi/
├── train.en      # Training source (English)
├── train.vi      # Training target (Vietnamese)
├── tst2012.en    # Validation source
├── tst2012.vi    # Validation target
├── tst2013.en    # Test source
└── tst2013.vi    # Test target

Set DATH_DATA_DIR environment variable to point to this directory.

## Pipeline Flow

Raw text files (train.en, train.vi, etc.)
    ↓
load_iwslt_data()           # Read + validate raw records
    ↓
preprocess_data()           # Normalize Unicode, HTML entities, whitespace
    ↓
remove_cross_split_duplicates()   # Deduplicate across splits (test > validation > train)
    ↓
validate_split_disjointness()     # Verify no data leakage between splits
    ↓
VocabularyTokenizer.train()       # Build vocab from train split ONLY
    ↓
build_sequence_dataset()          # Tokenize, add BOS/EOS, teacher-forcing shift
    ↓
collate_sequences()               # Dynamic padding, create masks
    ↓
build_dataloader()                # PyTorch DataLoader for training

## Data Leakage Prevention

1. Vocabulary - Built only from training split
2. Token IDs - Fixed: PAD=0, BOS=1, EOS=2, UNK=3
3. Deduplication - Priority: test > validation > train
4. Validation - validate_split_disjointness() confirms no overlap


## Bug History (Lessons Learned)

### Bug #1: Cross-split dedup not working correctly
**Symptom**: Same (src, tgt) pairs appeared in multiple splits after preprocessing.

**Root cause**: The deduplication logic didn't first remove duplicates within each split before checking cross-split.

**Fix**: Add intra-split deduplication as step 1, then apply cross-split priority.

### Bug #2: Data leakage only detected for exact (src, tgt) matches
**Symptom**: Same source appearing in train and test with different translations wasn't caught.

**Root cause**: validate_split_disjointness() only checked for identical (src, tgt) pairs.

**Fix**: Added warnings when same source (or same target) appears across splits with different translations.

### Bug #3: Module import crashes when data directory missing
**Symptom**: import src.data.download crashes immediately with FileNotFoundError, even before anyone calls any function.

**Root cause**: DEFAULT_DATA_DIR = _infer_data_dir() ran at module load time.

**Fix**: Implemented _LazyDataDir class - only resolves path when actually accessed (lazy evaluation).

## Expected Statistics

| Split | After dedup | Purpose |
|-------|-------------|---------|
| train | ~132,545 | Training |
| validation | ~1,548 | Early stopping |
| test | ~1,268 | Final evaluation |


## Architecture Decisions

### Why VocabularyTokenizer instead of HuggingFace?
- Simplicity: Custom tokenizer is smaller, easier to understand, no external dependencies beyond torch
- Control: Full control over token IDs (PAD/BOS/EOS/UNK are fixed)
- Determinism: No random behavior, reproducible across runs

### Why separate prepare_pair() from build_sequence_dataset()?
- prepare_pair() is pure Python - easy to test, no tensors
- build_sequence_dataset() handles batching and tensor conversion
- Separation makes debugging easier (can test individual pairs before batching)

### Why -100 for padded labels?
- PyTorch's CrossEntropyLoss uses -100 as default ignore_index
- No need for custom loss function or masking logic




## Batch Structure

| Key | Shape | Description |
|-----|-------|-------------|
| src_ids | [batch_size, src_seq_len] | Source token IDs |
| tgt_input_ids | [batch_size, tgt_seq_len] | Decoder input: [BOS, x1, x2, ...] |
| tgt_labels | [batch_size, tgt_seq_len] | Targets: [x1, x2, ..., EOS], padded with -100 |
| src_padding_mask | [batch_size, src_seq_len] | True where padded |
| tgt_padding_mask | [batch_size, tgt_seq_len] | True where padded |
| tgt_causal_mask | [tgt_seq_len, tgt_seq_len] | Upper triangular blocks future attention |

## Teacher Forcing (Critical!)

Full target:         [BOS, x1, x2, x3, x4, EOS]
tgt_input_ids:       [BOS, x1, x2, x3, x4]    # Exclude final EOS
tgt_labels:          [x1, x2, x3, x4, EOS]    # Exclude initial BOS

Loss function: nn.CrossEntropyLoss(ignore_index=tgt_tokenizer.pad_id)

## Training Loop

**Template:**
```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(ignore_index=tgt_tokenizer.pad_id)

for epoch in range(num_epochs):
    for batch in train_loader:
        src_ids = batch['src_ids']        # [batch, src_seq_len]
        tgt_input_ids = batch['tgt_input_ids']  # [batch, tgt_seq_len]
        tgt_labels = batch['tgt_labels']        # [batch, tgt_seq_len] (-100 for padding)
        
        optimizer.zero_grad()
        output = model(src_ids, tgt_input_ids)
        loss = criterion(output.view(-1, output.size(-1)), tgt_labels.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
```

**Points to Note:**
- `tgt_labels` chứa **-100** tại vị trí padding - CrossEntropyLoss tự động bỏ qua
- Vocab chỉ build từ train split - tránh test leakage
- Token IDs: PAD=0, BOS=1, EOS=2, UNK=3
- Causal mask cho decoder self-attention (upper triangular)

## Training Configuration

| Parameter | Recommended Value |
|-----------|-------------------|
| batch_size | 32-64 |
| max_source_length | 64-128 |
| max_target_length | 64-128 |
| d_model | 256-512 |
| num_layers | 4-6 |
| lr | 1e-4 |
| grad_clip | 1.0 |

## Saving Artifacts

src_tokenizer.save('artifacts/src-vocab.json')
tgt_tokenizer.save('artifacts/tgt-vocab.json')

src_tokenizer = VocabularyTokenizer.load('artifacts/src-vocab.json')
tgt_tokenizer = VocabularyTokenizer.load('artifacts/tgt-vocab.json')

## Running Tests

```powershell
$env:DATH_DATA_DIR = 'S:\BTL_261\DATH\iwslt15_en_vi'
& .venv\Scripts\python.exe -m pytest tests/test_pipeline.py -v
```

## Git Rules

Do not commit: raw dataset, .venv/, __pycache__/, generated vocab files


## Limitations

- **No subword tokenization**: Uses simple whitespace tokenization; may have large vocab for complex text
- **No BPE/WordPiece**: If you need subword tokenization, consider adding HuggingFace tokenizers later
- **CPU-only**: Current implementation is CPU-compatible; GPU support requires PyTorch with CUDA

## Common Issues

### Cannot find data directory
- Set DATH_DATA_DIR environment variable to the directory containing your dataset
- Or ensure the dataset is at iwslt15_en_vi/ relative to project root

### Mismatched line counts
- Check that train.en and train.vi have the same number of lines
- Same for tst2012.en/tst2012.vi and tst2013.en/tst2013.vi

### Only one side is empty
- This indicates malformed pairs in the dataset
- The loader drops them by default (set strict=True to raise errors)

### Data leakage detected
- Check for duplicate sentence pairs across splits
- The deduplication step should handle most cases
- Manual inspection may be needed for subtle leaks (same source, different translation)

## Project Structure

```
src/data/
├── download.py       # Load raw data from text files
├── normalize.py      # Text normalization (Unicode, HTML, whitespace)
├── tokenizer.py      # Vocabulary-based tokenizer
├── preprocess.py     # Orchestration: normalize, dedup, validate
├── sequence.py       # Prepare pairs: encode, BOS/EOS, teacher-forcing
├── collate.py        # Dynamic padding, create masks
├── dataloader.py     # Build dataset and dataloader
├── README.md         # This file
└── __init__.py       # Exports
```
