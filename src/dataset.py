import torch
import torch.nn as nn
from torch.utils.data import Dataset

class BilingualDataset(Dataset):

    def __init__(self, ds, tokenizer_src, tokenizer_targ, src_lang, targ_lang, seq_len):
        super().__init__()
        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_targ = tokenizer_targ
        self.src_lang = src_lang
        self.targ_lang = targ_lang
        self.seq_len = seq_len

        self.sos_token = torch.tensor([tokenizer_src.token_to_id(['[SOS]'])], dtype=torch.int64)
        self.eos_token = torch.tensor([tokenizer_src.token_to_id(['[EOS]'])], dtype=torch.int64)
        self.pad_token = torch.tensor([tokenizer_src.token_to_id(['[PAD]'])], dtype=torch.int64)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        src_targ_pair = self.ds[index]
        src_text = src_targ_pair['translation'][self.src_lang]
        targ_text = src_targ_pair['translation'][self.targ_lang]

        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_input_tokens = self.tokenizer_targ.encode(targ_text).ids

        enc_num_padding_tokens = self.seq_len - len(enc_input_tokens) - 2
        dec_num_padding_tokens = self.seq_len - len(dec_input_tokens) - 1

        if enc_num_padding_tokens < 0 or dec_num_padding_tokens < 0:
            raise ValueError("Sentences is too long")
        
        encoder_input = torch.cat([
            self.sos_token,
            torch.tensor(enc_input_tokens, dtype=torch.int64),
            self.eos_token,
            torch.tensor([self.pad_token]*enc_num_padding_tokens, dtype=torch.int64)
        ])

        decoder_input = torch.cat([
            self.sos_token,
            torch.tensor(dec_input_tokens, dtype=torch.int64),
            torch.tensor([self.pad_token]*dec_num_padding_tokens, dtype=torch.int64)
        ])

        label = torch.cat([
            torch.tensor(dec_input_tokens, dtype=torch.int64),
            self.eos_token,
            torch.tensor([self.pad_token]*dec_num_padding_tokens, dtype=torch.int64)
        ])

        encoder_mask = (encoder_input != self.self.pad_token).unsqueeze(0).unsqueeze(0).int() # 1, 1, seq_len
        decoder_mask = (decoder_input != self.self.pad_token).unsqueeze(0).unsqueeze(0) & causual_mask(decoder_input.size(0)) # (1 x seq_len) & (1 x seq_len x seq_len)
        assert encoder_input.size(0) == self.seq_len
        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        return {
            'encoder_input': encoder_input, # seq_len
            'decoder_input': decoder_input, # seq_len
            'label': label, # seq_len
            'encoder_mask': encoder_mask,
            'decoder_mask': decoder_mask,
            'src_text': src_text,
            'targ_text': targ_text
        }

def causual_mask(size):
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0


if __name__ == '__main__':
    a = torch.randn(4,4)

    b = causual_mask(a.size(0))
    c = torch.randn(1,1,4).int()
    d = c & b

    print(c)
    print(type(c))