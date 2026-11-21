import os
import sys

curr_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(curr_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import torch 
import torch.nn as nn
import math
from src.config import *

class Embedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, padding_idx: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)

class PositionalEncoding(nn.Module):
    Positional_Encoding: torch.Tensor

    def __init__(self, max_seq_len: int, d_model: int, dropout: float, use_pe: bool = True):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.use_pe = use_pe
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].shape[1]])  # Tránh lỗi nếu d_model lẻ
        pe = pe.unsqueeze(0)
        self.register_buffer('Positional_Encoding', pe)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if self.use_pe:
            x = x + self.Positional_Encoding[:, :x.shape[1], :]
        x = self.dropout(x)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.h = h
        self.d_k = d_model // h
        self.W_Q = nn.Linear(d_model, d_model, bias=False)  # Ghép h lớp thành 1
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        d_k = query.shape[-1]
        attention_scores = (query @ key.transpose(-2,-1))/ math.sqrt(d_k) # batch x head x seq_len x d_k - > batch x head x seq_len x seq_len
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e4)
        attention_scores = attention_scores.softmax(dim=-1)
        attention_scores = dropout(attention_scores)
        return (attention_scores @ value), attention_scores
    
    def forward(self, Q, K, V, mask):
        query = self.W_Q(Q)
        key = self.W_K(K)
        value = self.W_V(V)

        # Batch x seq_len x d_model -> batch x h x seq_len x d_k
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)

        x, self.attention_scores = MultiHeadAttention.attention(query, key, value, mask, self.dropout)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h*self.d_k)
        
        return self.W_O(x)

class FeedForward(nn.Module):
    def __init__(self, d_model: int, dff: int, dropout: float):
        super().__init__()
        self.L1 = nn.Linear(d_model, dff)
        self.dropout = nn.Dropout(dropout)
        self.L2 = nn.Linear(dff, d_model)

    def forward(self, x):
        x = torch.relu(self.L1(x))
        x = self.dropout(x)
        return self.L2(x)

class Residual(nn.Module):
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, y):
        return self.norm(x + self.dropout(y))

class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, dff: int, h: int, dropout: float, pre_norm: bool = False):
        super().__init__()
        self.pre_norm = pre_norm
        self.selfAttention = MultiHeadAttention(d_model, h, dropout)
        self.residual1 = Residual(d_model, dropout)

        self.feedForward = FeedForward(d_model, dff, dropout)
        self.residual2 = Residual(d_model, dropout)

    def forward(self, x, mask):
        if self.pre_norm:
            norm_x = self.residual1.norm(x)
            y = self.selfAttention(norm_x, norm_x, norm_x, mask)
            x = x + self.residual1.dropout(y)
            y = self.feedForward(self.residual2.norm(x))
            x = x + self.residual2.dropout(y)
            return x
        y = self.selfAttention(x, x, x, mask)
        x = self.residual1(x, y)
        y = self.feedForward(x)
        x = self.residual2(x, y)
        return x

class Encoder(nn.Module):
    def __init__(self, N: int, d_model: int, dff: int, h: int, dropout: float, pre_norm: bool = False):
        super().__init__()
        self.stackEncoder = nn.ModuleList([EncoderLayer(d_model, dff, h, dropout, pre_norm=pre_norm) for _ in range(N)])
        self.final_norm = nn.LayerNorm(d_model) if pre_norm else None

    def forward(self, x, mask):
        for layer in self.stackEncoder:
            x = layer(x, mask)
        if self.final_norm is not None:
            x = self.final_norm(x)
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, dff: int, h: int, dropout: float, pre_norm: bool = False):
        super().__init__()
        self.pre_norm = pre_norm
        self.selfAttention = MultiHeadAttention(d_model, h, dropout)
        self.residual1 = Residual(d_model, dropout)

        self.crossAttention = MultiHeadAttention(d_model, h, dropout)
        self.residual2 = Residual(d_model, dropout)

        self.feedForward = FeedForward(d_model, dff, dropout)
        self.residual3 = Residual(d_model, dropout)

    def forward(self, encoder_output, output, src_mask, tgt_mask):
        if self.pre_norm:
            norm_out = self.residual1.norm(output)
            x = self.selfAttention(norm_out, norm_out, norm_out, tgt_mask)
            y = output + self.residual1.dropout(x)

            x = self.crossAttention(self.residual2.norm(y), encoder_output, encoder_output, src_mask)
            y = y + self.residual2.dropout(x)

            x = self.feedForward(self.residual3.norm(y))
            return y + self.residual3.dropout(x)

        x = self.selfAttention(output, output, output, tgt_mask)
        y = self.residual1(output, x)

        x = self.crossAttention(y, encoder_output, encoder_output, src_mask)
        y = self.residual2(y, x)

        x = self.feedForward(y)
        x = self.residual3(y, x)

        return x
        
class Decoder(nn.Module):
    def __init__(self, N: int, d_model: int, dff: int, h: int, dropout: float, pre_norm: bool = False):
        super().__init__()
        self.stackDecoder = nn.ModuleList([DecoderLayer(d_model, dff, h, dropout, pre_norm=pre_norm) for _ in range(N)])
        self.final_norm = nn.LayerNorm(d_model) if pre_norm else None

    def forward(self, encoder_output, output, src_mask, tgt_mask):
        for layer in self.stackDecoder:
            output = layer(encoder_output, output, src_mask, tgt_mask)
        if self.final_norm is not None:
            output = self.final_norm(output)
        return output

class Projection(nn.Module):
    def __init__(self, d_model: int, tgt_vocab_size: int):
        super().__init__()
        self.projection = nn.Linear(d_model, tgt_vocab_size)

    def forward(self, x):
        return self.projection(x)

class Transformer(nn.Module):
    def __init__(self, src_tokenizer, tgt_tokenizer, cfg, use_pe: bool | None = None, pre_norm: bool | None = None):
        super().__init__()
        if use_pe is None:
            use_pe = getattr(cfg, "use_pe", True)
        if pre_norm is None:
            pre_norm = getattr(cfg, "pre_norm", False)

        self.inputEmbedding = Embedding(src_tokenizer.get_vocab_size(), cfg.d_model, src_tokenizer.token_to_id('[PAD]'))
        self.outputEmbedding = Embedding(tgt_tokenizer.get_vocab_size(), cfg.d_model, tgt_tokenizer.token_to_id('[PAD]'))
        self.positionalEncoding = PositionalEncoding(cfg.max_seq_len, cfg.d_model, cfg.dropout, use_pe=use_pe)

        self.encoder = Encoder(cfg.N, cfg.d_model, cfg.dff, cfg.h, cfg.dropout, pre_norm=pre_norm)
        self.decoder = Decoder(cfg.N, cfg.d_model, cfg.dff, cfg.h, cfg.dropout, pre_norm=pre_norm)
        self.projection = Projection(cfg.d_model, tgt_tokenizer.get_vocab_size())

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

        nn.init.normal_(self.inputEmbedding.embedding.weight, mean=0.0, std=cfg.d_model ** -0.5)
        nn.init.normal_(self.outputEmbedding.embedding.weight, mean=0.0, std=cfg.d_model ** -0.5)

        with torch.no_grad():
            self.inputEmbedding.embedding.weight[src_tokenizer.token_to_id('[PAD]')].fill_(0)
            self.outputEmbedding.embedding.weight[tgt_tokenizer.token_to_id('[PAD]')].fill_(0)

    def encode(self, inputs, src_mask):
        src = self.inputEmbedding(inputs)
        src = self.positionalEncoding(src)
        return self.encoder(src, src_mask)

    def decode(self, encoder_outputs, outputs, src_mask, tgt_mask):
        tgt = self.outputEmbedding(outputs)
        tgt = self.positionalEncoding(tgt)
        return self.decoder(encoder_outputs, tgt, src_mask, tgt_mask)

    def project(self, x):
        return self.projection(x)

    def forward(self, inputs, outputs, src_mask, tgt_mask):
        encoder_outputs = self.encode(inputs, src_mask)
        decoder_outputs = self.decode(encoder_outputs, outputs, src_mask, tgt_mask)
        return self.project(decoder_outputs)