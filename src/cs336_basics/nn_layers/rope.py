import torch
import torch.nn as nn

from jaxtyping import Num, Int
from torch import Tensor

class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int,
                 device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()

        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        self.dtype = dtype

        i_indices, k_indices = torch.meshgrid(
            torch.arange(max_seq_len), torch.arange(d_k // 2), indexing="ij"
        )

        angles = i_indices / (self.theta ** ((2 * k_indices) / d_k))
        angles = angles.to(device=self.device)

        self.register_buffer("cos_pre", torch.cos(angles).to(dtype=self.dtype), persistent = False)
        self.register_buffer("sin_pre", torch.sin(angles).to(dtype=self.dtype), persistent = False)   

    def forward(self, x: Num[Tensor, "*batch seq_len d_k"], token_positions: Int[Tensor, "*batch seq_len"]) -> Num[Tensor, "*batch seq_len d_k"]:
        cos_values = self.cos_pre[token_positions, :]
        sin_values = self.sin_pre[token_positions, :]

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        rotated_even = cos_values * x_even - sin_values * x_odd
        rotated_odd = sin_values * x_even + cos_values * x_odd

        return torch.stack([rotated_even, rotated_odd], dim = -1).flatten(-2)