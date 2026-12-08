import torch
import torch.nn as nn

from jaxtyping import Shaped
from torch import Tensor

class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()

        self.in_features: int = in_features
        self.out_features: int = out_features
        self.device: torch.device | None = device
        self.dtype: torch.dtype | None = dtype

        std = (2 / (self.in_features + self.out_features)) ** (1/2)

        self.weight: Shaped[Tensor, "{self.out_features} {self.in_features}"]= nn.Parameter(
                nn.init.trunc_normal_(
                torch.zeros(
                    size = [self.out_features, self.in_features],
                    dtype = self.dtype,
                    device = self.device
                ),
                mean = 0,
                std = std,
                a = -3 * std,
                b = 3 * std
            )
        )


    def forward(self, x: Shaped[Tensor, "*batch {self.in_features}"]) -> Shaped[Tensor, "*batch {self.out_features}"]:
        """
        Shapes:
            x:      Tensor[*batch, self.in_features]
            return: Tensor[*batch, self.out_features]
        """
        # return torch.einsum('oi, ...i -> ...o', self.weight, x)
        return x @ self.weight.T