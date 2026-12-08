import torch
import torch.nn as nn
import torch.optim as optim

import os
from typing import BinaryIO, IO

def save_checkpoint(model: nn.Module, optimizer: optim.Optimizer,
                    iteration: int, out: str | os.PathLike | BinaryIO | IO[bytes]):
    record = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": iteration
    }

    torch.save(record, out)

def load_checkpoint(src: str | os.PathLike | BinaryIO | IO[bytes], model: nn.Module, optimizer: optim.Optimizer) -> int:
    record = torch.load(src)

    model.load_state_dict(record["model_state_dict"])
    optimizer.load_state_dict(record["optimizer_state_dict"])

    return record["iteration"]