from collections.abc import Callable
from typing import Optional, Tuple
import torch
import math


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas: Tuple[float, float] = (0.9, 0.999),
                 weight_decay: float = 0.01, eps: float = 1e-8):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        
        defaults = {"lr": lr, "betas": betas, "weight_decay": weight_decay, "eps": eps}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()

        for group in self.param_groups:

            lr = group["lr"]
            beta_1, beta_2 = group["betas"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]

                m = state.get("m", 0)
                v = state.get("v", 0)
                t = state.get("t", 1)
                b1_exp = state.get("b1_exp", 1)
                b2_exp = state.get("b2_exp", 1)

                adjusted = (lr * math.sqrt(1 - b2_exp * beta_2)) / (1 - b1_exp * beta_1)

                p.data *= 1 - lr * weight_decay

                m = beta_1 * m + (1 - beta_1) * p.grad
                v = beta_2 * v + (1 - beta_2) * torch.square(p.grad)

                p.data -= adjusted * m / (torch.sqrt(v) + eps)

                state["m"] = m
                state["v"] = v
                state["t"] = t + 1
                state["b1_exp"] = b1_exp * beta_1
                state["b2_exp"] = b2_exp * beta_2
        return loss