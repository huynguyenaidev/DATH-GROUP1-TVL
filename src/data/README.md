# EN-VI Dataset Pipeline - Training Team Guide

## Overview

This document describes the complete dataset pipeline ready for the training team to take over. All preprocessing is deterministic, reproducible, and tested.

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

## Expected Statistics

| Split | After dedup | Purpose |
|-------|-------------|---------|
| train | ~132,545 | Training |
| validation | ~1,548 | Early stopping |
| test | ~1,268 | Final evaluation |

## Usage in Training Code

from src.data.download import load_iwslt_data
from src.data.preprocess import preprocess_data, remove_cross_split_duplicates, validate_split_disjointness
from src.data.tokenizer import VocabularyTokenizer
from src.data.dataloader import build_dataloader, build_sequence_dataset

# 1. Load raw data
raw_data = load_iwslt_data()
print_stats(raw_data)

# 2. Preprocess (normalize text)
data = preprocess_data(raw_data)

# 3. Remove cross-split duplicates
data, removed = remove_cross_split_duplicates(data)
print(f'Removed per split: {removed}')

# 4. Validate no data leakage
validate_split_disjointness(data)

# 5. Build tokenizers from train split only
src_tokenizer = VocabularyTokenizer.train([item['src'] for item in data['train']])
tgt_tokenizer = VocabularyTokenizer.train([item['tgt'] for item in data['train']])

# 6. Create dataset
dataset = build_sequence_dataset(data, 'train', src_tokenizer, tgt_tokenizer, max_source_length=64, max_target_length=64, preprocessed=True)

# 7. Create dataloader
loader = build_dataloader(dataset, batch_size=32, src_pad_id=src_tokenizer.pad_id, tgt_pad_id=tgt_tokenizer.pad_id, shuffle=True)

# 8. Training loop
import torch, torch.nn as nn
criterion = nn.CrossEntropyLoss(ignore_index=tgt_tokenizer.pad_id)
for batch in loader:
    src_ids = batch['src_ids']
    tgt_input_ids = batch['tgt_input_ids']
    tgt_labels = batch['tgt_labels']  # -100 for padding
    # ... feed to Transformer model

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

## Project Structure

src/data/
├── download.py       # Load raw data from text files
├── normalize.py      # Text normalization
├── tokenizer.py      # Vocabulary-based tokenizer
├── preprocess.py     # Orchestration: normalize, dedup, validate
├── dataloader.py     # Build dataset and dataloader
└── README.md         # This file
