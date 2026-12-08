import argparse
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
import pickle
import csv

from cs336_basics.nn_layers.transformer import TransformerLM

from cs336_basics.optim.gradient_clipping import gradient_clipping
from cs336_basics.optim.cosine_annealing import cosine_anneal_with_warmup
from cs336_basics.optim.adamw import AdamW
from cs336_basics.optim.cross_entropy import cross_entropy

from cs336_basics.training.checkpointing import save_checkpoint, load_checkpoint
from cs336_basics.training.data_loading import data_loading

from typing import List

def parse_dtype(value: str) -> torch.dtype:
    dtype = getattr(torch, value, None)

    if not isinstance(dtype, torch.dtype):
        raise argparse.ArgumentTypeError(
            f"Invalid dtype: {value}. "
            f"Examples: float32, float16, bfloat16"
        )

    return dtype

def parse_args(arg_list: List[str] | None = None):
    argparser = argparse.ArgumentParser()

    argparser.add_argument("--training_file_path", required=True, type=str)
    argparser.add_argument("--val_file_path", required=True, type=str, default=None)

    argparser.add_argument("--resume_from_checkpoint", required=False, default=False, action=argparse.BooleanOptionalAction)
    argparser.add_argument("--checkpoint_load_path", required=False, type=str, default=None)
    argparser.add_argument("--checkpoint_config_path", required=False, type=str, default=None)

    argparser.add_argument("--model_save_path", required=False, type=str, default=None)
    argparser.add_argument("--checkpoint_every", required=False, type=int, default=None)
    argparser.add_argument("--checkpoint_prefix", required=False, type=str, default=None,
                            help="checkpoint will be saved to {checkpoint_prefix}_{step}.ckpt")
    argparser.add_argument("--config_save_path", required=False, type=str, default=None)

    argparser.add_argument("--log_path", required=False, type=str, default=None)

    argparser.add_argument("--device", required=False, type=torch.device, default=None)
    argparser.add_argument("--dtype", required=False, type=parse_dtype, default=None)

    argparser.add_argument("--vocab_size", required=False, type=int, default=10000)
    argparser.add_argument("--context_length", required=False, type=int, default=1024)
    argparser.add_argument("--num_layers", required=False, type=int, default=12)
    argparser.add_argument("--d_model", required=False, type=int, default=768)
    argparser.add_argument("--num_heads", required=False, type=int, default=12)
    argparser.add_argument("--d_ff", required=False, type=int, default=None)
    argparser.add_argument("--theta", required=False, type=float, default=10_000.0)

    argparser.add_argument("--training_steps", required=False, type=int, default=100_000)
    argparser.add_argument("--val_steps", required=False, type=int, default=None)
    argparser.add_argument("--val_samples", required=False, type=int, default=30)

    argparser.add_argument("--batch_size", required=False, type=int, default=8)
    argparser.add_argument("--min_lr", required=False, type=float, default=0.0)
    argparser.add_argument("--warmup_steps", required=False, type=int, default=0)
    argparser.add_argument("--annealing_steps", required=False, type=int, default=None)

    argparser.add_argument("--base_lr", required=False, type=float, default=0.001)
    argparser.add_argument("--beta_1", required=False, type=float, default=0.9)
    argparser.add_argument("--beta_2", required=False, type=float, default=0.999)
    argparser.add_argument("--weight_decay", required=False, type=float, default=0.01)
    argparser.add_argument("--eps_adam", required=False, type=float, default=1e-8)

    argparser.add_argument("--max_l2_norm", required=False, type=float, default=50.0)
    argparser.add_argument("--eps_grad_clip", required=False, type=float, default=1e-6)

    flags = argparser.parse_args(arg_list)
    return flags


def main(arg_list: List[str] | None = None):
    flags = parse_args(arg_list)

    if flags.log_path is not None and not flags.resume_from_checkpoint:
      log_path = Path(flags.log_path)
      log_path.parent.mkdir(parents=True, exist_ok=True)

      with open(log_path, "w"):
          pass

    if flags.resume_from_checkpoint:
        assert flags.checkpoint_load_path is not None
        assert flags.checkpoint_config_path is not None

        checkpoint_load_path = flags.checkpoint_load_path
        checkpoint_config_path = flags.checkpoint_config_path

        with open(checkpoint_config_path, "rb") as f:
            flags = pickle.load(f)

        flags.checkpoint_load_path = checkpoint_load_path
        flags.checkpoint_config_path = checkpoint_config_path
        flags.resume_from_checkpoint = True



    assert 0 <= flags.warmup_steps, "Warmup steps cannot be negative"

    if flags.d_ff is None:
        flags.d_ff = round(flags.d_model / 24) * 64

    model = TransformerLM(
        vocab_size = flags.vocab_size,
        context_length = flags.context_length,
        num_layers = flags.num_layers,
        theta = flags.theta,
        d_model = flags.d_model,
        num_heads = flags.num_heads,
        d_ff = flags.d_ff,
        device = flags.device,
        dtype = flags.dtype
    )

    train_ds = np.memmap(flags.training_file_path, dtype=np.uint16, mode="r")
    val_ds = np.memmap(flags.val_file_path, dtype=np.uint16, mode="r")

    optim = AdamW(
        params=model.parameters(),
        lr = flags.base_lr,
        betas = (flags.beta_1, flags.beta_2),
        weight_decay = flags.weight_decay,
        eps = flags.eps_adam
    )

    if flags.annealing_steps is None:
        flags.annealing_steps = max(flags.training_steps - 1, flags.warmup_steps + 1)

    if flags.val_steps is None:
        flags.val_steps = flags.training_steps // 10 if flags.training_steps > 10 else 1

    pending_metrics = []

    start_step = 0

    if flags.resume_from_checkpoint:
        start_step = load_checkpoint(flags.checkpoint_load_path, model, optim)

        if flags.log_path is not None:
            log_path = Path(flags.log_path)

            if log_path.exists():
                with open(log_path, newline="") as f:
                    reader = csv.DictReader(f)
                    retained_rows = [
                        row for row in reader
                        if int(row["step"]) <= start_step
                    ]

                with open(log_path, "w", newline="") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=["step", "learning_rate", "training_loss", "validation_loss"],
                    )
                    writer.writeheader()
                    writer.writerows(retained_rows)

    pbar = tqdm(range(start_step, flags.training_steps))

    if flags.checkpoint_every is not None:
        assert flags.checkpoint_prefix is not None, "Need to set checkpoint prefix to checkpoint"
        assert flags.config_save_path is not None, "Need to save model config"

        checkpoint_prefix = Path(flags.checkpoint_prefix)
        checkpoint_prefix.parent.mkdir(parents=True, exist_ok=True)

        config_save_path = Path(flags.config_save_path)
        config_save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(flags.config_save_path, "wb") as f:
            pickle.dump(flags, f)

    for t in pbar:
        samples, outputs = data_loading(train_ds, flags.batch_size, flags.context_length, flags.device)

        optim.zero_grad()

        model.train()
        logits, _ = model(samples)

        loss = cross_entropy(logits, outputs)        
        loss.backward()

        training_loss = loss.item()

        gradient_clipping(model.parameters(), max_l2_norm=flags.max_l2_norm, eps=flags.eps_grad_clip)

        curr_lr = cosine_anneal_with_warmup(
            t = t,
            alpha_max=flags.base_lr,
            alpha_min=flags.min_lr,
            warmup_steps=flags.warmup_steps,
            max_steps=flags.annealing_steps
        )

        for group in optim.param_groups:
            group["lr"] = curr_lr

        optim.step()

        val_loss = None

        if (t + 1) % flags.val_steps == 0:
            model.eval()

            running_loss = 0

            for _ in range(flags.val_samples):
                samples, outputs = data_loading(val_ds, flags.batch_size, flags.context_length, flags.device)

                with torch.no_grad():
                    logits, _ = model(samples)
                    running_loss += cross_entropy(logits, outputs).item()
            
            val_loss = running_loss / flags.val_samples

        if flags.log_path is not None:
            pending_metrics.append({
                "step": t + 1,
                "learning_rate": curr_lr,
                "training_loss": training_loss,
                "validation_loss": val_loss if val_loss is not None else ""
            })


        if flags.checkpoint_every is not None and (t + 1) % flags.checkpoint_every == 0:
            checkpoint_prefix = Path(flags.checkpoint_prefix)

            for path in checkpoint_prefix.parent.glob(f"{checkpoint_prefix.name}*.ckpt"):
                if path.is_file():
                    path.unlink()

            save_checkpoint(model, optim, t + 1, f"{flags.checkpoint_prefix}_{t + 1}.ckpt")

            if flags.log_path is not None:
                with open(flags.log_path, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=[
                        "step", "learning_rate", "training_loss", "validation_loss"
                    ])

                    if f.tell() == 0:
                        writer.writeheader()

                    writer.writerows(pending_metrics)

                pending_metrics.clear()

        pbar.set_postfix(
            loss=f"{training_loss:.4f}",
            lr=f"{curr_lr:.4f}"
        )

    if flags.model_save_path is not None:
        model_save_path = Path(flags.model_save_path)
        model_save_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(model, flags.model_save_path)

    if flags.log_path is not None:
        with open(flags.log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "step", "learning_rate", "training_loss", "validation_loss"
            ])

            if f.tell() == 0:
                writer.writeheader()

            writer.writerows(pending_metrics)

        pending_metrics.clear()    

if __name__ == '__main__':
    main()