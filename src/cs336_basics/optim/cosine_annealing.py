import torch
import math

def cosine_anneal_with_warmup(
        t: int,
        alpha_max: float,
        alpha_min: float,
        warmup_steps: int,
        max_steps: int
) -> float:
    if t < warmup_steps:
        return (t / warmup_steps) * alpha_max
    if t > max_steps:
        return alpha_min

    return alpha_min + 0.5 * (1 + math.cos((t - warmup_steps) / (max_steps - warmup_steps) * math.pi)) * (alpha_max - alpha_min)