import torch
import torch.nn as nn

from typing import Iterable

def gradient_clipping(params: Iterable[nn.Parameter], max_l2_norm: float, eps: float = 1e-6):
    norm = None

    params = [param for param in params]

    for param in params:
        if param.grad is None:
            continue

        if norm is None:
            norm = param.grad.new_zeros(())
        norm += param.grad.square().sum()

    if norm is None:
        return

    norm = norm.sqrt()

    if norm < max_l2_norm:
         return
    
    for param in params:
        if param.grad is not None:
            param.grad.mul_(max_l2_norm / (norm + eps))