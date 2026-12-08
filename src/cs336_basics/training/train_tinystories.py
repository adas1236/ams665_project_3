import argparse
import csv
import json
import pickle
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from cs336_basics.nn_layers.transformer import TransformerLM
from cs336_basics.optim.cosine_annealing import cosine_anneal_with_warmup
from cs336_basics.tokenization.character_tokenizer import CharacterTokenizer
from cs336_basics.training.checkpointing import save_checkpoint
from cs336_basics.training.data_loading import data_loading


def story_chunks(path, count):
    marker = "<|endoftext|>"
    remainder = ""
    separator = ""
    with path.open(encoding="utf-8") as file:
        while count > 0:
            chunk = file.read(min(count, 1_000_000))
            if not chunk:
                break
            count -= len(chunk)
            complete, boundary, remainder = (remainder + chunk).rpartition(marker)
            if boundary:
                yield separator + complete.replace(marker, "\n\n")
                separator = "\n\n"


def prepare_data(raw, output, train_chars):
    sources = (("train", train_chars), ("valid", 1_000_000))
    characters = set()
    for name, limit in sources:
        for text in story_chunks(raw / f"TinyStoriesV2-GPT4-{name}.txt", limit):
            characters.update(text)
    tokenizer = CharacterTokenizer(characters)
    with (output / "tokenizer.pkl").open("wb") as file:
        pickle.dump(tokenizer, file)

    counts = {}
    for name, limit in sources:
        count = 0
        with (output / f"{name}.bin").open("wb") as file:
            for text in story_chunks(raw / f"TinyStoriesV2-GPT4-{name}.txt", limit):
                ids = np.fromiter(tokenizer.encode_iterable([text]), dtype=np.uint16, count=len(text))
                ids.tofile(file)
                count += len(text)
        counts[name] = count

    return tokenizer, counts


@torch.inference_mode()
def evaluate(model, data, context, batch_size):
    model.eval()
    length = (len(data) - 1) // context * context
    inputs = torch.tensor(data[:length].reshape(-1, context), device="cuda", dtype=torch.long)
    targets = torch.tensor(data[1:length + 1].reshape(-1, context), device="cuda", dtype=torch.long)
    loss = torch.zeros((), device="cuda")
    for x, y in zip(inputs.split(batch_size), targets.split(batch_size)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
        loss += F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="sum")
    return loss.item() / length, length


@torch.inference_mode()
def generate(model, tokenizer, prompt, seed, temperature, count):
    torch.manual_seed(seed)
    ids = tokenizer.encode(prompt)
    for _ in range(count):
        x = torch.tensor([ids[-model.context_length:]], device="cuda", dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
        values, indices = logits[0, -1].float().topk(15)
        sample = torch.multinomial(torch.softmax(values / temperature, dim=-1), 1)
        ids.append(indices[sample].item())
    return tokenizer.decode(ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/problem3_gpu"))
    parser.add_argument("--train_chars", type=int, default=100_000_000)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_every", type=int, default=250)
    parser.add_argument("--context_length", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--peak_lr", type=float, default=0.0015)
    parser.add_argument("--min_lr", type=float, default=0.00015)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--sample_chars", type=int, default=650)
    args = parser.parse_args()

    seed = 0
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)

    args.output.mkdir(parents=True)
    tokenizer, counts = prepare_data(args.raw, args.output, args.train_chars)
    train_ds = np.memmap(args.output / "train.bin", dtype=np.uint16, mode="r")
    valid_ds = np.memmap(args.output / "valid.bin", dtype=np.uint16, mode="r")
    model_args = dict(vocab_size=len(tokenizer.vocab), context_length=args.context_length,
                      num_layers=args.num_layers, theta=10_000.0, d_model=args.d_model,
                      num_heads=args.num_heads, d_ff=args.d_ff)
    model = TransformerLM(**model_args, device=torch.device("cuda"))
    peak_lr = args.peak_lr
    min_lr = args.min_lr
    warmup = min(args.warmup_steps, args.steps // 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, fused=True)
    summary = {
        "model": model_args,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "subset_character_counts": counts,
        "requested_training_characters": args.train_chars,
        "batch_size": args.batch_size,
        "training_steps": args.steps,
        "validation_interval": args.val_every,
        "seed": seed,
        "hardware": torch.cuda.get_device_name(),
        "precision": "bfloat16 autocast, float32 weights",
        "peak_lr": peak_lr,
        "min_lr": min_lr,
        "warmup_steps": warmup,
    }
    print(json.dumps(summary, indent=2), flush=True)
    (args.output / "run.json").write_text(json.dumps(summary, indent=2) + "\n")

    best_loss = float("inf")
    best_step = 0
    interval_loss = torch.zeros((), device="cuda")
    interval_steps = 0
    validation = valid_ds[:256 * model.context_length + 1]
    rows = []
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with (args.output / "losses.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["step", "training_loss", "validation_loss", "seconds"])
        writer.writeheader()
        model.train()
        for step in range(1, args.steps + 1):
            x, y = data_loading(train_ds, args.batch_size, model.context_length, "cuda")
            lr = cosine_anneal_with_warmup(step - 1, peak_lr, min_lr, warmup, args.steps - 1)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(x)
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            interval_loss += loss.detach()
            interval_steps += 1

            if step % args.val_every == 0 or step == args.steps:
                val_loss, _ = evaluate(model, validation, model.context_length, args.batch_size)
                row = dict(step=step, training_loss=interval_loss.item() / interval_steps,
                           validation_loss=val_loss, seconds=perf_counter() - start)
                writer.writerow(row)
                file.flush()
                rows.append(row)
                save_checkpoint(model, optimizer, step, args.output / "latest.ckpt")
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_step = step
                    save_checkpoint(model, optimizer, step, args.output / "best.ckpt")
                print(f"Step {step:5d} | train {row['training_loss']:.4f} | "
                      f"val {val_loss:.4f} | {row['seconds']:.1f} s", flush=True)
                model.train()
                interval_loss.zero_()
                interval_steps = 0

    summary["training_seconds"] = perf_counter() - start
    summary["peak_gpu_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    summary["best_step"] = best_step
    summary["best_sampled_validation_loss"] = best_loss
    best = torch.load(args.output / "best.ckpt", map_location="cuda")
    model.load_state_dict(best["model_state_dict"])
    model.eval()
    full_loss, full_count = evaluate(model, valid_ds, model.context_length, args.batch_size)
    summary["full_validation_loss"] = full_loss
    summary["full_validation_characters"] = full_count
    if model.context_length > 512:
        loss, count = evaluate(model, valid_ds, 512, args.batch_size)
        summary["comparison_512_validation_loss"] = loss
        summary["comparison_512_validation_characters"] = count

    old_validation = "".join(story_chunks(args.raw / "TinyStoriesV2-GPT4-valid.txt", 200_000))
    old_ids = np.array(tokenizer.encode(old_validation), dtype=np.uint16)
    comparison_loss, comparison_count = evaluate(model, old_ids, 128, args.batch_size)
    summary["comparison_validation_loss"] = comparison_loss
    summary["comparison_validation_characters"] = comparison_count
    summary["comparison_context_length"] = 128
    torch.save(model.cpu(), args.output / "model.pt")
    model.cuda()

    prompts = [("Once upon a time, ", 81, 0.75), ("One day, Lily ", 42, 0.65),
               ("Once upon a time, there was a little dog", 13, 0.65)]
    summary["generation"] = [{"prompt": prompt, "seed": seed, "temperature": temperature, "top_k": 15}
                             for prompt, seed, temperature in prompts]
    summary["new_characters_per_sample"] = args.sample_chars
    samples = [generate(model, tokenizer, *prompt, args.sample_chars) for prompt in prompts]
    (args.output / "samples.txt").write_text("\n\n".join(samples) + "\n", encoding="utf-8")
    (args.output / "run.json").write_text(json.dumps(summary, indent=2) + "\n")

    steps = [row["step"] for row in rows]
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    ax.plot(steps, [row["training_loss"] for row in rows], label="Training")
    ax.plot(steps, [row["validation_loss"] for row in rows], label="Validation")
    ax.set(xlabel="Training step", ylabel="Cross-entropy (nats per character)")
    ax.legend()
    fig.savefig(args.output / "losses.pdf")
    print(json.dumps(summary, indent=2))
    print(samples[0])


if __name__ == "__main__":
    main()
