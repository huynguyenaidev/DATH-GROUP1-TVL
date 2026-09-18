import torch 
import torch.nn as nn
import math
print(torch.__version__)
print(torch.cuda.is_available())

class InputEmbedding(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embedding(x)*math.sqrt(self.d_model)

class PositionEncoding(nn.Module):
    def __init__(self, d_model: int, seq_len: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.droupout = nn.Dropout(dropout)

        # Create matrix of shape seq_len x d_model
        pe = torch.zeros(seq_len, d_model)
        # Create a vector of shape (seq_len,1)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1) # return a matrix (seq_len, 1)
        div_term = torch.exp(torch.arange(0, d_model,2).float() * (-math.log(10000.0)/d_model))
        # Apply the sin to even position
        pe[:, 0::2] = torch.sin(position*div_term)
        pe[:, 1::2] = torch.cos(position*div_term)

        pe = pe.unsqueeze(0) # return (1 x seq_len x d_model)

        # save the pe in the buffer of model
        self.register_buffer('position_encod', pe)

    def forward(self, x):
        # Appy to every word inside the sentence 
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False) # Not learn during train processing
        return self.droupout(x)



class LayerNormalization(nn.Module):
    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1)) # Multiply
        self.bias = nn.Parameter(torch.zeros(1)) # Add 

    def forward(self, x):
        mean = x.mean(dim = -1, keepdim=True) 
        std = x.std(dim = -1, keepdim=True)
        norm = self.alpha * (x - mean)/(std + self.eps) + self.bias
        return norm

class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: float, dropout):
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff) # W1, b1
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model) # W2, b2

    def forward(self, x):
        # Batch x seq_len x d_model -> Batch x seq_len x d_ff 
        y_1 = self.linear_1(x)
        z_1 = torch.relu(y_1)
        y2 = self.dropout(z_1)
        # Batch x seq_len x d_ff -> # Batch x seq_len x d_model
        z_2 = self.linear_2(y2)
        return z_2

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.h = h
        assert d_model % h == 0, "The number of heads should be divided by model dimension"
        self.d_k = d_model // h

        self.w_q = nn.Linear(d_model, d_model) # Wq
        self.w_k = nn.Linear(d_model, d_model) # Wk
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.droupout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        d_k = query.shape[-1]
        attention_scores = (query @ key.transpose(-2,-1))/ math.sqrt(d_k) # batch x head x seq_len x d_k - > batch x head x seq_len x seq_len
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)
        attention_scores = attention_scores.softmax(dim=-1)
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        return (attention_scores @ value), attention_scores
    def forward(self, q, k, v, mask):
        # Batch x seq_len x d_model -> batch x seq x d_model
        query = self.w_q(q) 
        key = self.w_k(k)
        value = self.w_v(v)

        # Batch x seq_len x d_model -> batch x h x seq_len x d_k
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)

        x, self.attention_scores = MultiHeadAttention.attention(query, key, value, mask, self.droupout)

        # batch x head x seq_len x d_k -> batch x seq_len x head x d_k -> batch x seq_len x d_model 
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h*self.d_k)

        return self.w_o(x)

class Residual(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()

    def forward(self, x, previous_layer):
        return x + self.dropout(previous_layer(self.norm(x))) # Different in the paper  self.dropout(sefl.norm(next_layer(x)))

class Encoder(nn.Module):
    def __init__(self, self_attention: MultiHeadAttention, feed_forward: FeedForward, dropout: float):
        super().__init__()
        self.self_attention = self_attention
        self.feed_forward = feed_forward
        self.residual = nn.ModuleList([Residual(dropout) for _ in range(2)])

    def forward(self, x, encode_mask):
        x = self.residual[0](x, lambda x: self.self_attention(x, x, x, encode_mask))
        x = self.residual[1](x, self.feed_forward)
        return x # batch x seq_len x d_model

class StackEncoder(nn.Module):
    def __init__(self, stack: nn.ModuleList):
        super().__init__()
        self.stack = stack
        self.norm = LayerNormalization()
    def forward(self, x, mask):
        for st in self.stack:
            x = st(x, mask)
        return self.norm(x)

class Decoder(nn.Module):
    def __init__(self, self_attention: MultiHeadAttention, cross_attention: MultiHeadAttention, feed_forward: FeedForward, dropout: float):
        super().__init__()
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.feed_forward = feed_forward
        self.residual = nn.ModuleList([Residual(dropout) for _ in range(3)])

    def forward(self, x, encode_out, encode_mask, decode_mask):
        x = self.residual[0](x, lambda x: self.self_attention(x, x, x, decode_mask))
        x = self.residual[1](x, lambda x:self.cross_attention(x, encode_out, encode_out, encode_mask))
        x = self.residual[2](x, self.feed_forward)
        return x


class StackDecoder(nn.Module):
    def __init__(self, stack: nn.ModuleList):
        super().__init__()
        self.stack = stack
        self.norm = LayerNormalization()

    def forward(self, x, encode_out, encode_mask, decode_mask):
        for st in self.stack:
            x = st(x, encode_out, encode_mask, decode_mask)
        return self.norm(x)

class Projection(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.projection = nn.Linear(d_model, vocab_size)
    def forward(self, x):
        # batch x seq_len x d_model - > batch x seq_len x vocab_size
        return torch.log_softmax(self.projection(x),dim=-1)
    
class Transformer(nn.Module):
    def __init__(self, encoder: StackEncoder, decoder: StackDecoder, src_embedding: InputEmbedding, targ_embedding: InputEmbedding, src_pos: PositionEncoding, targ_pos: PositionEncoding, proj: Projection):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embedding = src_embedding
        self.targ_embedding = targ_embedding
        self.src_pos = src_pos
        self.targ_pos = targ_pos
        self.proj = proj


    def encode(self, src, encode_mask):
        src = self.src_embedding(src)
        src = self.src_pos(src)
        return self.encoder(src, encode_mask)

    def decode(self, encode_out, encode_mask, targ, decode_mask):
        targ = self.targ_embedding(self.targ_embedding)
        targ = self.targ_pos(targ)
        return self.decoder(targ, encode_out, encode_mask, decode_mask)

    def project(self, x):
        return self.proj(x)


def transformer_building(src_vocab_size: int, targ_vocab_size: int, src_seq_len: int, targ_seq_len: int, d_model: int = 512, N: int = 6, h: int = 8, dropout: float = 0.1, d_ff: int = 2048)-> Transformer:
    # Embedding 
    src_emdedding = InputEmbedding(d_model, src_vocab_size)
    targ_embedding = InputEmbedding(d_model, targ_vocab_size)

    # Position encoding
    src_pos = PositionEncoding(d_model, src_seq_len, dropout)
    targ_pos = PositionEncoding(d_model, targ_seq_len, dropout)

    # Encoder Stack
    encode_stack = []
    for _ in range(N):
        encode_self_attention = MultiHeadAttention(d_model, h, dropout)
        feed_forward = FeedForward(d_model, d_ff, dropout)
        encoder_block = Encoder(encode_self_attention, feed_forward, dropout)
        encode_stack.append(encoder_block)

    # Decoder Stack
    decode_stack = []
    for _ in range(N):
        decode_self_attention = MultiHeadAttention(d_model, h, dropout)
        decode_cross_attention = MultiHeadAttention(d_model, h, dropout)
        feed_forward = FeedForward(d_model, d_ff, dropout)
        decoder_block = Decoder(decode_self_attention, decode_cross_attention, feed_forward, dropout)
        decode_stack.append(decoder_block)

    encoder = StackEncoder(nn.ModuleList(encode_stack))
    decoder = StackDecoder(nn.ModuleList(decode_stack))

    # Projection
    projection = Projection(d_model, targ_vocab_size)

    # Transformer
    transformer = Transformer(encoder, decoder, src_emdedding, targ_embedding, src_pos, targ_pos, projection)

    # Initialize the parameter 
    for p in transformer.parameters():
        # Initial except bias and normalize
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    # for name, p in transformer.named_parameters():
    # print(f"name: {name}, size: {p.size()}")
    return transformer


if __name__ == "__main__":
    transformer_building(10, 10, 4, 4)