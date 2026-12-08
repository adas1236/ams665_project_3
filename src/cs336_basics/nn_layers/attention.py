import torch
import torch.nn as nn
import torch.nn.functional as F

from jaxtyping import Num, Bool
from torch import Tensor
from einops import rearrange

from cs336_basics.nn_layers.linear import Linear
from cs336_basics.nn_layers.rope import RoPE

def softmax(x: Tensor, i: int) -> Tensor:
    maxes = torch.amax(x, dim = i, keepdim=True)

    expd = torch.exp(x - maxes)
    summed = torch.sum(expd, dim = i, keepdim=True)

    return expd/summed

def scaled_dot_product_attention(
        Q: Num[Tensor, "*batch n d_k"],
        K: Num[Tensor, "*batch m d_k"],
        V: Num[Tensor, "*batch m d_v"],
        mask: Bool[Tensor, "*batch n m"] | None = None) -> Num[Tensor, "*batch n d_v"]:
    
    *B, N, d_k = Q.shape
    M = K.shape[-2]

    if mask is None:
        mask = torch.ones(size = (*B, N, M), dtype=torch.bool, device = Q.device)

    scores = torch.einsum("... n k, ... m k -> ... n m", Q, K)
    soft = softmax(torch.where(mask, scores, -torch.inf) / (d_k ** (1/2)), i = -1)

    return torch.einsum("... n m, ... m d -> ... n d", soft, V)

class CausalMultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int,
                 theta: float | None = None, max_seq_len: float | None = None,
                 device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.device = device
        self.dtype = dtype

        self.w_q = Linear(d_model, d_model, device, dtype)
        self.w_k = Linear(d_model, d_model, device, dtype)
        self.w_v = Linear(d_model, d_model, device, dtype)
        self.w_o = Linear(d_model, d_model, device, dtype)

        self.rope_enabled = theta is not None and max_seq_len is not None

        if self.rope_enabled:
            self.rope = RoPE(theta, d_model // num_heads, max_seq_len, device, dtype)

    def forward(self, x: Num[Tensor, "*batch seq d_model"], token_positions: Num[Tensor, "*batch seq"] | None = None,
                kv_cache: tuple[Tensor, Tensor] | None = None):
        *batch_shape, seq, _ = x.shape

        q = rearrange(self.w_q(x), "... s (h d_q) -> ... h s d_q", h = self.num_heads)
        k_new = rearrange(self.w_k(x), "... s (h d_k) -> ... h s d_k", h = self.num_heads)
        v_new = rearrange(self.w_v(x), "... s (h d_v) -> ... h s d_v", h = self.num_heads)

        
        if token_positions is not None:
            assert self.rope_enabled, "RoPE not enabled on this layer"

            q = self.rope(q, token_positions.unsqueeze(-2))
            k_new = self.rope(k_new, token_positions.unsqueeze(-2))

        if kv_cache is None:
            cache_length = 0
            k = k_new
            v = v_new
        else:
            cache_length = kv_cache[0].shape[-2]
            k = torch.cat([kv_cache[0], k_new], dim=-2)
            v = torch.cat([kv_cache[1], v_new], dim=-2)

        if x.is_cuda and kv_cache is None:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            mask = torch.cat([
                torch.ones(size = (*batch_shape, self.num_heads, seq, cache_length), dtype = torch.bool, device = x.device),
                torch.tril(torch.ones(size = (*batch_shape, self.num_heads, seq, seq), dtype = torch.bool, device = x.device))
            ], dim = -1)
            attn = scaled_dot_product_attention(q, k, v, mask)
        attn = rearrange(attn, "... h s d_v -> ... s (h d_v)")

        return self.w_o(attn), (k, v)



