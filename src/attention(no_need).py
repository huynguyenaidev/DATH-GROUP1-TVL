import torch
import math
# No belong to transformer
def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask=None) -> torch.Tensor:
    """
    Compute the scaled dot-product attention.
    """
    attn_weights = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(Q.size(-1))
    #TODO: Apply mask if provided
    attention = torch.softmax(attn_weights, dim=-1)
    return torch.matmul(attention, V)

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, num_heads: int, mask = None):
    # WARNING:
    """
    """
