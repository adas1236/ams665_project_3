import torch
import torch.nn as nn

from jaxtyping import Num
from torch import Tensor

from cs336_basics.nn_layers.linear import Linear

def silu(x: Tensor):
    return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()

        self.d_model = d_model
        self.d_ff = d_ff
        self.device = device
        self.dtype = dtype

        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)

    def forward(self, x: Num[Tensor, "{self.d_model}"]) -> Num[Tensor, "{self.d_model}"]:
        z1 = self.w1(x)
        silu_ten = z1 * torch.sigmoid(z1)

        z3 = self.w3(x)

        x2 = silu_ten * z3

        return self.w2(x2)



