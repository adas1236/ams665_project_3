import torch
import torch.nn as nn

from jaxtyping import Num, Int
from torch import Tensor

from cs336_basics.nn_layers.attention import softmax

def cross_entropy(logits: Num[Tensor, "*batch vocab_size"], targets: Int[Tensor, "*batch"]) -> Tensor:
    shifted = logits - logits.amax(dim=-1, keepdim=True)

    target_logit = torch.gather(shifted, dim = -1, index = targets.unsqueeze(-1)).squeeze(-1)
    log_normalizer = torch.log(torch.exp(shifted).sum(dim = -1))

    return (log_normalizer - target_logit).mean()