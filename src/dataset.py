import os
import sys

curr_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(curr_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import torch
from src.config import *
from pathlib import Path
from torch.utils.data import Dataset

def load_dataset(data_path: Path) -> dict[str, dict[str, str]]:
    split_files = {
        "train": ("train.en", "train.vi"),
        "validation": ("tst2012.en", "tst2012.vi"),
        "test": ("tst2013.en", "tst2013.vi")
    }
    dataset = {}
    for split, (src_name, tgt_name) in split_files.items():
        src_path = data_path / src_name
        tgt_path = data_path / tgt_name

        with src_path.open(encoding="utf-8") as f:
            src_lines = [line.strip() for line in f]

        with tgt_path.open(encoding="utf-8") as f:
            tgt_lines = [line.strip() for line in f]
        
        pairs = []
        for src, tgt in zip(src_lines, tgt_lines):
            if not src.strip() or not tgt.strip():
                continue

            pairs.append({"src": src, "tgt": tgt})

        dataset[split] = pairs

    return dataset

class TranslationDataset(Dataset):
    def __init__(self, pairs, src_tokenizer, tgt_tokenizer, cfg):
        super().__init__()
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer

        self.pairs = []
        for pair in pairs:
            enc_len = len(self.src_tokenizer.encode(pair['src']).ids)
            dec_len = len(self.tgt_tokenizer.encode(pair['tgt']).ids)
            if enc_len <= cfg.max_seq_len - 2 and dec_len <= cfg.max_seq_len - 1:
                self.pairs.append(pair)

        self.src_sos_token = torch.tensor([src_tokenizer.token_to_id('[SOS]')], dtype=torch.int64)
        self.src_eos_token = torch.tensor([src_tokenizer.token_to_id('[EOS]')], dtype=torch.int64)
        self.src_pad_token = torch.tensor([src_tokenizer.token_to_id('[PAD]')], dtype=torch.int64)

        self.tgt_sos_token = torch.tensor([tgt_tokenizer.token_to_id('[SOS]')], dtype=torch.int64)
        self.tgt_eos_token = torch.tensor([tgt_tokenizer.token_to_id('[EOS]')], dtype=torch.int64)
        self.tgt_pad_token = torch.tensor([tgt_tokenizer.token_to_id('[PAD]')], dtype=torch.int64)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        src_text = pair['src']
        targ_text = pair['tgt']

        enc_input_tokens = self.src_tokenizer.encode(src_text).ids
        dec_input_tokens = self.tgt_tokenizer.encode(targ_text).ids

        encoder_input = torch.cat([self.src_sos_token, torch.tensor(enc_input_tokens, dtype=torch.int64), self.src_eos_token])
        decoder_input = torch.cat([self.tgt_sos_token, torch.tensor(dec_input_tokens, dtype=torch.int64)])
        label = torch.cat([torch.tensor(dec_input_tokens, dtype=torch.int64), self.tgt_eos_token])

        return encoder_input, decoder_input, label, src_text, targ_text

    def _add_padding(self, l: tuple[torch.Tensor], pad_token: torch.Tensor) -> list[torch.Tensor]:
        max_len = max([len(a) for a in l])
        padded_list = []
        for i in range(len(l)):
            n = max_len - len(l[i])
            padded_list.append(torch.cat([l[i], pad_token.repeat(n)]))
        return torch.stack(padded_list)

    def collate_fn(self, batch):
        enc_list, dec_list, label_list, src_text, targ_text = zip(*batch)

        enc_input = self._add_padding(enc_list, self.src_pad_token)
        dec_input = self._add_padding(dec_list, self.tgt_pad_token)
        label_input = self._add_padding(label_list, self.tgt_pad_token)

        encoder_mask = (enc_input != self.src_pad_token).unsqueeze(1).unsqueeze(2)
        decoder_mask = (dec_input != self.tgt_pad_token).unsqueeze(1).unsqueeze(2) \
                       & torch.tril(torch.ones(1, 1, dec_input.size(1), dec_input.size(1), dtype=torch.bool))

        return {
            "encoder_input": enc_input,
            "decoder_input": dec_input,
            "label": label_input,
            'encoder_mask': encoder_mask,
            'decoder_mask': decoder_mask,
            'src_text': src_text,
            'targ_text': targ_text
        }