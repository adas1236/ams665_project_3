import torch
import torch.nn as nn

from jaxtyping import Num
from torch import Tensor

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()

        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype

        self.g = nn.Parameter(
            torch.ones(
                size = [self.d_model],
                device = self.device,
                dtype = self.dtype
            ),
        )

    def forward(self, x: Num[torch.Tensor, "*B S D"]) -> Num[torch.Tensor, "*B S D"]:
        in_dtype = x.dtype
        x = x.to(torch.float32)

        rms = torch.square(x).sum(dim = -1)
        rms = torch.rsqrt((1 / self.d_model) * rms + self.eps)
        rms = rms.unsqueeze(dim = -1)

        unscaled = x * self.g

        res = rms * unscaled

        return res.to(in_dtype)