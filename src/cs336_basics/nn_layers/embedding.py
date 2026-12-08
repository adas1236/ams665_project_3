import torch
import torch.nn as nn

from jaxtyping import Shaped, Int
from torch import Tensor

class Embedding(nn.Module):
    def __init__(
            self,
            num_embeddings: int,
            embedding_dim: int,
            device: torch.device | None = None,
            dtype: torch.dtype | None = None
    ):
        super().__init__()

        self.num_embeddings: int = num_embeddings
        self.embedding_dim: int = embedding_dim
        self.device: torch.device | None = device
        self.dtype: torch.dtype | None = dtype

        self.embedding: Shaped[Tensor, "{self.num_embeddings} {self.embedding_dim}"] = nn.Parameter(
            torch.nn.init.trunc_normal_(
                torch.zeros(
                    size = [self.num_embeddings, self.embedding_dim],
                    device = self.device,
                    dtype = self.dtype
                ),
                mean = 0,
                std = 1,
                a = -3,
                b = 3
            )
        )

    def forward(self, token_ids: Int[torch.LongTensor, "*batch seq_length"]) -> Shaped[Tensor, "*batch seq_length {self.embedding_dim}"]:
        return self.embedding[token_ids]
