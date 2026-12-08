import numpy as np
import torch

import numpy.typing as npt


def data_loading(
        dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_starts = np.random.randint(
        low = 0,
        high = len(dataset) - context_length,
        size = batch_size
    )

    offsets = np.arange(context_length)

    sample_indices = batch_starts[:, None] + offsets

    sample = dataset[sample_indices]
    next_tokens = dataset[sample_indices + 1]

    return torch.tensor(sample, dtype = torch.long, device = device), torch.tensor(next_tokens, dtype = torch.long, device = device)

